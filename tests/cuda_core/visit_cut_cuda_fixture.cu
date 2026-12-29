// VISIT CUT fixture (sm_120a, no model). Device execution is an operator task: never registered with CTest.
//   identity   attn_core::try_prepared_gqa_window_post_convolution (site conv_window of STRIX_VISIT_CUT: tape store +
//              post convolution + history commit + residual add, ONE launch) against the launches it replaces
//              (tape copy, the post convolution = convolve + commit_prefill, residual_mix::launch_add),
//              byte for byte: tape, history, sum and guard words; rows 2, 3, 4, 8, 64; both add orders, rounded and
//              plain sum, sum in place on the residual, and the convolution-only form (no residual). Inputs carry
//              NaNs of several payloads, infinities and denormals. One PASS / FAIL line per case.
//   cost       the decisive numbers of the persistent visit (STRIX_PERSISTENT_VISIT): microseconds per node of a
//              captured graph of `nodes` empty kernels chained on one stream with the glue grids of a C1 visit, and
//              microseconds per cooperative grid barrier (core::visit_barrier) of a kernel that crosses `barriers`
//              barriers. Prints strix-visit-cost/v1 launch_us=... barrier_us=...; feed those to
//              STRIX_PERSISTENT_VISIT_LAUNCH_US / _BARRIER_US. A launch below 2 us per node closes the persistent part.
//   tails      the tail sites against the launches they replace, byte for byte (attention rows 2, 3, 4, 5, 8 and
//              9, 16, 17, 24, 32 = the NT 2..4 instances; MoE rows the same and 64; persistent rows <= 8; operands
//              with NaNs of several payloads, infinities and denormals):
//              attention_tail  cuda_core::dense_bf16_mma3_rows_gated_tail vs gate (Bf16SigmoidProduct on the FP32
//                              rows and on their BF16 image), the BF16
//                              MMA3 rows projection (enqueue_bf16_dense_rows), Bf16Round, tape copy, post convolution,
//                              residual add: projection rows, tape, history and sum;
//              moe_tail        moe_core::grouped_rows::combine_window vs combine, tape copy, post convolution, add;
//              persistent      dense_bf16_mma3_rows_gated_tail_read_norm (tail, grid barrier, read + norm) vs the tail
//                              launch and try_launch_residual_read_norm: every image of both, eagerly twice and as a
//                              captured graph replayed three times (the barrier words return to zero by themselves).
//                              "not resident" (the device cannot hold the grid) is reported and is not a failure.
//   plan       site moe_plan: moe_core::device_grouped::enqueue_sparse (ONE launch) against the launches it replaces
//              (PackedPlan scratch clear, count, scan, scatter, then materialize): offsets, touched, experts, begins,
//              rows, slots, assignment weights, combine rows, tile count and every live descriptor field, word for
//              word (integers and copied floats), rows 1..8 at 128 experts top-8 and 32 experts top-2, several routes
//              each; and the four failures (repeated expert, expert out of range, non-finite weight, route status):
//              both raise the failure word and publish zero tiles.
//   prologue   site expert_prologue: cuda::core::mma::microscaled::launch_activated_down (the down tile computing its
//              BF16 activation pairs from the gate-up FP32 rows, ONE launch, sums stored apart) against the launches
//              it replaces (expert_activation::launch, then the down projection `launch` on its default schedule),
//              every down row byte for byte: NVFP4 (reference and shift decode) and MXFP8 experts, K = 64 / N = 128
//              and the model's K = 1152 / N = 2304, tiles of 1..8 rows; gate-up rows with NaNs, infinities, denormals.
//   join       site qkv_join: cuda_core::enqueue_bf16_dense_row_groups over every projection group of a window (ONE
//              grouped rows launch) against one enqueue_bf16_dense_rows per group of at most four projections (the
//              split chain): local attention (six projections of one input = groups of 4 + 2) and full attention
//              (query 4, key 2, value 2 over three inputs), plain and rounded stores, rows 2, 5, 8; every output
//              byte. Inputs are BF16-exact rows (the operands of the resident decoder) with NaNs and infinities.
//   controller site controller_site: cuda_core::controller_block_down / _gate over the three controllers of a site
//              (grid z = controller, TWO launches) against enqueue_controller_block per controller (two launches
//              each), rows 2, 5, 8, 16: every controller's output rows, byte for byte.
//   routes     site qkv_join against the packed verify window's route (review P2-2): the joined launch against one
//              rows-planner launch per group in the verify domain (enqueue_bf16_dense_row_groups(.., verify_rows)),
//              the launch serve::ResidentDenseRows::packed_window issues; `join` above is the automatic route.
//   normjoin   site norm_join: the joined launch with the layer-input norm bound (bf16_rows_join.hpp) against
//              rmsnorm_bf16 per input followed by the joined launch: every projection output and the normalized rows,
//              local (one input, six projections) and full (three inputs, eight), with and without a gain, rows with
//              NaNs / infinities / denormals / all-zero rows.
//   readjoin   site read_norm_join (persistent): the joined launch with the site's readout + norm as phase 0 against
//              enqueue_read_norm followed by the joined launch: outputs, raw readout, normalized rows, and the barrier
//              words back at zero, eager x2 and a captured graph x3. `not resident` is a valid result.
//   read       site controller_read: the narrow controller with its readout inside the down launch (banks form)
//              against launch_mix followed by the message form: outputs and the stored readout plane, one controller
//              (two launches each) and the three-controller site launch.
//   gather     site gather_gate_up: launch_gathered_gate_up against grouped_rows::gather followed by the gate-up
//              projection `launch` on its default schedule, every output row byte for byte.
//   stagecost  expert stage timing for exec::visit_cut::form_chosen: microseconds of activation + down against the
//              activated down, and of gather + gate-up against the gathered gate-up, on a C1-like tile mix. Run it
//              with the serving process's environment (the split arms take the default schedule's form).
// Usage: strix-visit-cut-cuda-fixture [identity|tails|plan|prologue|join|routes|normjoin|readjoin|controller|read|
//                                      gather|cost|stagecost] (default: all)
#include "attn_core/prepared_gqa.hpp"
#include "core/residual_mix.hpp"
#include "core/row_transforms.hpp"
#include "cuda/core/dense/bf16_rows.hpp"
#include "cuda/core/dense/bf16_rows_tail.hpp"
#include "cuda/core/dense/bf16_rows_join.hpp"
#include "strix/cuda_core/norms.hpp"
#include "cuda/core/dense/controller_block_cuda.hpp"
#include "cuda/core/mix_cuda_read_norm.cuh"
#include "cuda/core/mma_tile.cuh"
#include "cuda/core/visit_barrier.cuh"
#include "moe_core/device_grouped_plan.hpp"
#include "moe_core/grouped_rows.hpp"

#include <cuda_runtime.h>

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <initializer_list>
#include <limits>
#include <span>
#include <string_view>
#include <utility>
#include <algorithm>
#include <vector>

namespace {

namespace residual = strix::core::residual_mix;
namespace conv = strix::core::causal_conv;
namespace attn = strix::attn_core;
namespace barrier = strix::cuda::core::visit_barrier;

void check(cudaError_t status, const char* operation) {
    if (status == cudaSuccess) return;
    std::fprintf(stderr, "visit-cut %s: %s\n", operation, cudaGetErrorString(status));
    std::exit(EXIT_FAILURE);
}

template <typename T>
class Device {
public:
    explicit Device(std::size_t count) : count_(count) {
        check(cudaMalloc(&ptr_, count_ * sizeof(T)), "cudaMalloc");
        check(cudaMemset(ptr_, 0x5A, count_ * sizeof(T)), "guard fill");
    }
    explicit Device(const std::vector<T>& data, std::size_t guard = 0U) : Device(data.size() + guard) {
        check(cudaMemcpy(ptr_, data.data(), data.size() * sizeof(T), cudaMemcpyHostToDevice), "upload");
    }
    ~Device() {
        if (ptr_) (void)cudaFree(ptr_);
    }
    Device(const Device&) = delete;
    Device& operator=(const Device&) = delete;
    [[nodiscard]] T* data() const { return ptr_; }
    [[nodiscard]] std::vector<T> download() const {
        std::vector<T> out(count_);
        check(cudaMemcpy(out.data(), ptr_, count_ * sizeof(T), cudaMemcpyDeviceToHost), "download");
        return out;
    }

private:
    std::size_t count_;
    T* ptr_ = nullptr;
};

struct Shape {
    static constexpr unsigned kHiddenWidth = 2304U;
    static constexpr unsigned kConvTaps = 4U;
    static constexpr float kLocalConvDivisor = 2.0F;
    static constexpr unsigned kMaxContext = 4096U;
};
constexpr unsigned kGuard = 64U;

std::vector<float> values(std::size_t count, std::uint32_t seed, float scale, bool special) {
    std::vector<float> out(count);
    std::uint32_t state = seed;
    for (std::size_t i = 0; i < count; ++i) {
        state = state * 1664525U + 1013904223U;
        out[i] = static_cast<float>(static_cast<int>(state >> 16) - 32768) * (scale / 32768.0F);
        if (!special) continue;
        const auto pick = state % 257U;
        std::uint32_t bits = 0;
        if (pick == 0U) bits = 0x7FC00000U | (state & 0x3FFFFFU);       // quiet NaN, varying payload
        else if (pick == 1U) bits = 0xFFA00001U | (state & 0x1FFF00U);  // negative NaN, another payload
        else if (pick == 2U) bits = 0x7F800000U;                        // +inf
        else if (pick == 3U) bits = 0xFF800000U;                        // -inf
        else if (pick == 4U) bits = state & 0x007FFFFFU;                // denormal
        else if (pick == 5U) bits = 0x80000000U;                        // -0
        else continue;
        std::memcpy(&out[i], &bits, sizeof(bits));
    }
    return out;
}

struct Images {
    std::vector<float> tape, history, sum;
};

bool same(const std::vector<float>& a, const std::vector<float>& b) {
    return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
}

struct Case {
    unsigned rows;
    bool residual, in_place, convolution_first, round_sum, taped;
};

Images arm(bool fused, const Case& c, cudaStream_t stream) {
    const auto elements = std::size_t{c.rows} * Shape::kHiddenWidth;
    const auto history_elements = std::size_t{Shape::kConvTaps - 1U} * Shape::kHiddenWidth;
    const Device<float> input(values(elements, 11U + c.rows, 3.0F, true));
    const Device<float> weights(values(std::size_t{Shape::kConvTaps} * Shape::kHiddenWidth, 23U, 1.0F, false));
    const Device<float> history(values(history_elements, 31U, 3.0F, true), kGuard);
    const Device<float> carry(values(elements, 47U, 3.0F, true), kGuard);
    const Device<float> tape(elements + kGuard), separate(elements + kGuard), scratch(elements + kGuard);
    float* const sum = c.residual && c.in_place ? carry.data() : separate.data();
    const std::span<const float> in(input.data(), elements);
    const std::span<float> hist(history.data(), history_elements);
    const std::span<float> taped = c.taped ? std::span<float>(tape.data(), elements) : std::span<float>{};
    const std::span<const float> res = c.residual ? std::span<const float>(carry.data(), elements)
                                                  : std::span<const float>{};
    if (fused) {
        const auto status = attn::try_prepared_gqa_window_post_convolution<Shape>(
            true, weights.data(), in, hist, taped, res, std::span<float>(sum, elements), c.convolution_first,
            c.round_sum, stream);
        if (!status) {
            std::fprintf(stderr, "visit-cut window not admitted\n");
            std::exit(EXIT_FAILURE);
        }
        check(*status, "window launch");
    } else {
        if (c.taped)
            check(cudaMemcpyAsync(tape.data(), input.data(), elements * sizeof(float), cudaMemcpyDeviceToDevice, stream),
                  "tape copy");
        float* const convolved = c.residual ? scratch.data() : sum;
        // The body of PreparedGqaRowsDevice::convolve under enqueue_prepared_gqa_post_convolution (rounded store,
        // ordered operations): convolve + commit_prefill at two or more rows.
        check(conv::launch_with_store<attn::kPreparedGqaPostConvolutionRound, false, conv::OrderedOps>(
                  attn::prepared_gqa_post_convolution_plan<Shape>(),
                  {c.rows, input.data(), weights.data(), nullptr, history.data(), convolved}, stream),
              "post convolution");
        if (c.residual)
            check(residual::launch_add(residual::ordered_add(convolved, carry.data(), sum, elements,
                                                             c.convolution_first, c.round_sum), stream), "add");
    }
    check(cudaStreamSynchronize(stream), "synchronize");
    Images out{tape.download(), history.download(), {}};
    out.sum = c.residual && c.in_place ? carry.download() : separate.download();
    return out;
}

int identity(cudaStream_t stream) {
    int failures = 0;
    for (const unsigned rows : {2U, 3U, 4U, 8U, 64U}) {
        for (unsigned form = 0; form < 10U; ++form) {
            Case c{rows, form != 0U && form != 9U, (form & 1U) != 0U && form != 9U, form >= 5U, (form % 3U) == 0U,
                   form != 9U};
            if (form == 9U) c = {rows, false, false, false, false, false};  // convolution only, no tape
            const auto split = arm(false, c, stream), fused = arm(true, c, stream);
            const bool ok = same(split.tape, fused.tape) && same(split.history, fused.history) &&
                            same(split.sum, fused.sum);
            std::printf("visit-cut conv_window rows=%u residual=%d in_place=%d conv_first=%d round=%d taped=%d %s\n",
                        rows, c.residual, c.in_place, c.convolution_first, c.round_sum, c.taped, ok ? "PASS" : "FAIL");
            failures += ok ? 0 : 1;
        }
    }
    return failures;
}

// ---- tail sites -------------------------------------------------------------------------------------------------
constexpr unsigned kIn = 3072U, kOut = Shape::kHiddenWidth, kTopK = 4U;

std::vector<std::uint16_t> bf16_weights(std::size_t count, std::uint32_t seed) {
    std::vector<std::uint16_t> out(count);
    std::uint32_t state = seed;
    for (auto& w : out) {
        state = state * 1664525U + 1013904223U;
        const float value = static_cast<float>(static_cast<int>(state >> 16) - 32768) / 262144.0F;
        w = strix::weight::scalar_float::bf16_encode(value);
    }
    return out;
}

struct TailImages {
    std::vector<float> rows, tape, history, sum, raw, normalized;
};

bool same(const TailImages& a, const TailImages& b) {
    return same(a.rows, b.rows) && same(a.tape, b.tape) && same(a.history, b.history) && same(a.sum, b.sum) &&
           same(a.raw, b.raw) && same(a.normalized, b.normalized);
}

// The split chain of a window tail after its producer stored `produced`: tape copy, post convolution, residual add.
void split_window(const Case& c, const float* produced, const float* weights, float* history, float* tape,
                  float* scratch, const float* carry, float* sum, cudaStream_t stream) {
    const auto elements = std::size_t{c.rows} * kOut;
    if (c.taped)
        check(cudaMemcpyAsync(tape, produced, elements * sizeof(float), cudaMemcpyDeviceToDevice, stream), "tape copy");
    float* const convolved = c.residual ? scratch : sum;
    check(conv::launch_with_store<attn::kPreparedGqaPostConvolutionRound, false, conv::OrderedOps>(
              attn::prepared_gqa_post_convolution_plan<Shape>(), {c.rows, produced, weights, nullptr, history, convolved},
              stream), "post convolution");
    if (c.residual)
        check(residual::launch_add(residual::ordered_add(convolved, carry, sum, elements, c.convolution_first,
                                                         c.round_sum), stream), "add");
}

enum class Arm { split, fused, persistent, persistent_graph };

// attention_tail (and, for the persistent arms, the read + norm of the rows it stores against one previous block).
// `image`: the gate reads the BF16 image of the attended rows (Bf16SigmoidProductFromImage) instead of the FP32 rows.
TailImages attention_arm(Arm arm, const Case& c, cudaStream_t stream, bool with_read, bool* resident = nullptr,
                         bool image = false) {
    namespace rows_core = strix::cuda_core;
    namespace prep = strix::core::row_transforms;
    const auto in_elements = std::size_t{c.rows} * kIn, elements = std::size_t{c.rows} * kOut;
    const auto history_elements = std::size_t{Shape::kConvTaps - 1U} * kOut;
    const Device<std::uint16_t> weight(bf16_weights(std::size_t{kOut} * kIn, 3U));
    const auto attended_host = values(in_elements, 59U + c.rows, 2.0F, true);
    std::vector<std::uint16_t> image_host(in_elements);
    for (std::size_t i = 0; i < in_elements; ++i)
        image_host[i] = strix::weight::scalar_float::bf16_encode(attended_host[i]);
    const Device<float> attended(attended_host);
    const Device<std::uint16_t> attended_image(image_host);
    const Device<float> logits(values(in_elements, 61U, 6.0F, true));
    const Device<float> lag(values(std::size_t{Shape::kConvTaps} * kOut, 23U, 1.0F, false));
    const Device<float> history(values(history_elements, 31U, 3.0F, true), kGuard);
    const Device<float> carry(values(elements, 47U, 3.0F, true), kGuard);
    const Device<float> block(values(elements, 53U, 1.0F, false));
    const Device<float> queries(values(kOut, 67U, 1.0F, false));
    const Device<std::uint16_t> gain(bf16_weights(kOut, 5U));
    const Device<float> gated(in_elements + kGuard), output(elements + kGuard), tape(elements + kGuard),
        separate(elements + kGuard), scratch(elements + kGuard), raw(elements + kGuard), normalized(elements + kGuard);
    const Device<unsigned long long> barrier(std::vector<unsigned long long>(2U, 0ULL));
    // These words own the process's barrier kernels only for this arm (visit_barrier::claim).
    struct BarrierRelease {
        const void* words;
        ~BarrierRelease() { strix::cuda_core::release_persistent_visit(words); }
    } const barrier_release{barrier.data()};
    float* const sum = c.residual && c.in_place ? carry.data() : separate.data();
    const rows_core::Bf16GatedTailRows site{
        weight.data(), kIn, kOut, c.rows, image ? nullptr : attended.data(), logits.data(), output.data(),
        attn::prepared_gqa_post_convolution_plan<Shape>(), lag.data(), history.data(), c.taped ? tape.data() : nullptr,
        sum, c.residual ? carry.data() : nullptr, c.convolution_first, c.round_sum,
        attn::kPreparedGqaPostConvolutionRound, image ? attended_image.data() : nullptr};
    const auto read_norm = [&](rows_core::Bf16TailReadNorm* phase) {
        const std::span<const float> previous[]{{block.data(), elements}};
        const std::span<float> raws[]{{raw.data(), elements}}, norms[]{{normalized.data(), elements}};
        const std::uint16_t* const gains[]{gain.data()};
        if (phase) {
            phase->barrier = barrier.data();
            if (!residual::bind_residual_read_norm(phase->transition, previous, {sum, elements},
                                                   {queries.data(), kOut}, raws, norms, gains, kOut, 1e-6F, 1e-6F,
                                                   c.rows)) {
                std::fprintf(stderr, "visit-cut read + norm does not bind\n");
                std::exit(EXIT_FAILURE);
            }
            return;
        }
        const auto status = residual::try_launch_residual_read_norm(previous, {sum, elements}, {queries.data(), kOut},
                                                                    raws, norms, gains, kOut, 1e-6F, 1e-6F, stream,
                                                                    c.rows);
        if (!status) {
            std::fprintf(stderr, "visit-cut read + norm not admitted\n");
            std::exit(EXIT_FAILURE);
        }
        check(*status, "read + norm");
    };
    if (arm == Arm::split) {
        if (image)
            check(prep::elements(in_elements, prep::Bf16SigmoidProductFromImage{attended_image.data(), logits.data(),
                                                                                gated.data()}, stream), "gate");
        else
            check(prep::elements(in_elements, prep::Bf16SigmoidProduct{attended.data(), logits.data(), gated.data()},
                                 stream), "gate");
        const strix::core::Bf16RowProjection projection[]{{weight.data(), kOut, output.data()}};
        check(rows_core::enqueue_bf16_dense_rows(gated.data(), kIn, c.rows, projection, stream,
                                                 rows_core::DenseArith::mma3, nullptr), "projection");
        check(prep::elements(elements, prep::Bf16Round{output.data()}, stream), "round");
        split_window(c, output.data(), lag.data(), history.data(), tape.data(), scratch.data(), carry.data(), sum, stream);
        if (with_read) read_norm(nullptr);
    } else if (arm == Arm::fused) {
        check(rows_core::dense_bf16_mma3_rows_gated_tail(site, stream), "tail launch");
        if (with_read) read_norm(nullptr);
    } else {
        rows_core::Bf16TailReadNorm phase{};
        read_norm(&phase);
        const auto launch = [&] { return rows_core::dense_bf16_mma3_rows_gated_tail_read_norm(site, phase, stream); };
        if (arm == Arm::persistent) {
            const auto status = launch();
            if (status == cudaErrorNotSupported) {
                if (resident) *resident = false;
                return {};
            }
            check(status, "persistent launch");
        } else {
            // A second identical launch would convolve the committed history: capture one launch and replay it on
            // restored operands instead (the words of the barrier are left as the first replay returned them).
            const Device<float> history0(history.download()), carry0(carry.download());
            cudaGraph_t graph = nullptr;
            cudaGraphExec_t exec = nullptr;
            check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal), "begin capture");
            const auto status = launch();
            check(cudaStreamEndCapture(stream, &graph), "end capture");
            if (status == cudaErrorNotSupported) {
                if (graph) check(cudaGraphDestroy(graph), "destroy graph");
                if (resident) *resident = false;
                return {};
            }
            check(status, "persistent capture");
            check(cudaGraphInstantiate(&exec, graph, 0), "instantiate");
            for (unsigned replay = 0; replay < 3U; ++replay) {
                check(cudaMemcpyAsync(history.data(), history0.data(), (history_elements + kGuard) * sizeof(float),
                                      cudaMemcpyDeviceToDevice, stream), "restore history");
                check(cudaMemcpyAsync(carry.data(), carry0.data(), (elements + kGuard) * sizeof(float),
                                      cudaMemcpyDeviceToDevice, stream), "restore residual");
                check(cudaGraphLaunch(exec, stream), "replay");
            }
            check(cudaStreamSynchronize(stream), "synchronize");
            check(cudaGraphExecDestroy(exec), "destroy exec");
            check(cudaGraphDestroy(graph), "destroy graph");
        }
    }
    check(cudaStreamSynchronize(stream), "synchronize");
    TailImages out{output.download(), tape.download(), history.download(), {}, raw.download(), normalized.download()};
    out.sum = c.residual && c.in_place ? carry.download() : separate.download();
    if (arm != Arm::split && arm != Arm::fused) {
        const auto words = barrier.download();
        if (words[0] != 0ULL || words[1] != 0ULL) {
            std::fprintf(stderr, "visit-cut barrier words not cleared: %llu %llu\n", words[0], words[1]);
            out.sum.clear();  // reported as a mismatch
        }
    }
    return out;
}

TailImages moe_arm(bool fused, const Case& c, cudaStream_t stream) {
    namespace grouped = strix::moe_core::grouped_rows;
    const auto elements = std::size_t{c.rows} * kOut, assignments = std::size_t{c.rows} * kTopK;
    const auto history_elements = std::size_t{Shape::kConvTaps - 1U} * kOut;
    std::vector<std::uint32_t> map(assignments);
    for (std::size_t i = 0; i < assignments; ++i) map[i] = static_cast<std::uint32_t>((i * 7U + 3U) % assignments);
    const Device<float> down(values(assignments * kOut, 71U + c.rows, 2.0F, true));
    const Device<float> route(values(assignments, 73U, 1.0F, true));
    const Device<std::uint32_t> combine_rows(map);
    const Device<float> lag(values(std::size_t{Shape::kConvTaps} * kOut, 23U, 1.0F, false));
    const Device<float> history(values(history_elements, 31U, 3.0F, true), kGuard);
    const Device<float> carry(values(elements, 47U, 3.0F, true), kGuard);
    const Device<float> output(elements + kGuard), tape(elements + kGuard), separate(elements + kGuard),
        scratch(elements + kGuard);
    float* const sum = c.residual && c.in_place ? carry.data() : separate.data();
    const grouped::CombineArgs args{down.data(), kOut, combine_rows.data(), route.data(), c.rows, kTopK, kOut,
                                    output.data(), kOut, nullptr};
    if (fused) {
        const grouped::CombineWindowTail tail{attn::prepared_gqa_post_convolution_plan<Shape>(), lag.data(),
                                              history.data(), c.taped ? tape.data() : nullptr, sum,
                                              c.residual ? carry.data() : nullptr, c.convolution_first, c.round_sum,
                                              attn::kPreparedGqaPostConvolutionRound};
        check(grouped::combine_window(args, tail, stream), "combine window");
    } else {
        check(grouped::combine(args, stream), "combine");
        split_window(c, output.data(), lag.data(), history.data(), tape.data(), scratch.data(), carry.data(), sum, stream);
    }
    check(cudaStreamSynchronize(stream), "synchronize");
    TailImages out{output.download(), tape.download(), history.download(), {}, {}, {}};
    out.sum = c.residual && c.in_place ? carry.download() : separate.download();
    return out;
}

int tails(cudaStream_t stream) {
    int failures = 0;
    // Attention tail: one CTA holds 8 * NT rows (NT = 1..4), 2..32 rows. MoE tail: 2..64 rows.
    for (const unsigned rows : {2U, 3U, 4U, 5U, 8U, 9U, 16U, 17U, 24U, 32U, 64U}) {
        const bool attention_rows = rows <= strix::cuda_core::kBf16TailMaxRows;
        for (unsigned form = 0; form < 10U; ++form) {
            Case c{rows, form != 0U && form != 9U, (form & 1U) != 0U && form != 9U, form >= 5U, (form % 3U) == 0U,
                   form != 9U};
            if (form == 9U) c = {rows, false, false, false, false, false};
            const bool attention = !attention_rows ||
                                   (same(attention_arm(Arm::split, c, stream, false),
                                         attention_arm(Arm::fused, c, stream, false)) &&
                                    same(attention_arm(Arm::split, c, stream, false, nullptr, true),
                                         attention_arm(Arm::fused, c, stream, false, nullptr, true)));
            const bool moe = same(moe_arm(false, c, stream), moe_arm(true, c, stream));
            std::printf("visit-cut tails rows=%u residual=%d in_place=%d conv_first=%d round=%d taped=%d "
                        "attention_tail=%s moe_tail=%s\n", rows, c.residual, c.in_place, c.convolution_first,
                        c.round_sum, c.taped, !attention_rows ? "n/a" : attention ? "PASS" : "FAIL",
                        moe ? "PASS" : "FAIL");
            failures += (attention ? 0 : 1) + (moe ? 0 : 1);
        }
        // The persistent kernel binds the form of an add visit: convolution + residual, unrounded sum.
        for (const bool taped : {false, true}) {
            if (rows > strix::cuda_core::kBf16TailReadNormMaxRows) break;  // the persistent kernel: one-tile CTA
            const Case c{rows, true, false, true, false, taped};
            const auto split = attention_arm(Arm::split, c, stream, true);
            bool resident = true;
            const auto eager = attention_arm(Arm::persistent, c, stream, true, &resident);
            if (!resident) {
                std::printf("visit-cut persistent rows=%u taped=%d not resident (two launches stay)\n", rows, taped);
                continue;
            }
            const bool again = same(split, attention_arm(Arm::persistent, c, stream, true));
            const bool graph = same(split, attention_arm(Arm::persistent_graph, c, stream, true));
            const bool ok = same(split, eager) && again && graph;
            std::printf("visit-cut persistent rows=%u taped=%d eager=%d again=%d graph_x3=%d %s\n", rows, taped,
                        same(split, eager), again, graph, ok ? "PASS" : "FAIL");
            failures += ok ? 0 : 1;
        }
    }
    return failures;
}

__global__ void empty_kernel() {}

__global__ void barrier_kernel(barrier::Words words, unsigned crossings) {
    for (unsigned phase = 0; phase < crossings; ++phase) barrier::cross(words, phase);
}

int cost(cudaStream_t stream) {
    using Clock = std::chrono::steady_clock;
    constexpr unsigned kNodes = 1700U, kReplays = 200U, kBarriers = 1024U;
    // Grids of the glue nodes of a C1 visit: channel blocks x rows of 256 threads (convolution, add, norm, readout).
    const dim3 grids[]{dim3(9U, 4U), dim3(36U, 1U), dim3(1U, 4U), dim3(4U, 1U)};
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal), "begin capture");
    for (unsigned node = 0; node < kNodes; ++node)
        empty_kernel<<<grids[node % 4U], 256U, 0, stream>>>();
    check(cudaStreamEndCapture(stream, &graph), "end capture");
    check(cudaGraphInstantiate(&exec, graph, 0), "instantiate");
    for (unsigned warm = 0; warm < 8U; ++warm) check(cudaGraphLaunch(exec, stream), "warm graph");
    check(cudaStreamSynchronize(stream), "synchronize");
    const auto graph_start = Clock::now();
    for (unsigned replay = 0; replay < kReplays; ++replay) check(cudaGraphLaunch(exec, stream), "graph launch");
    check(cudaStreamSynchronize(stream), "synchronize");
    const double graph_us = std::chrono::duration<double, std::micro>(Clock::now() - graph_start).count();
    check(cudaGraphExecDestroy(exec), "destroy exec");
    check(cudaGraphDestroy(graph), "destroy graph");
    const double launch_us = graph_us / (double{kReplays} * kNodes);

    // One block per row group of the largest glue grid, all resident together (the barrier's precondition).
    constexpr unsigned kBlocks = 36U, kThreads = 256U;
    const Device<unsigned> words(std::vector<unsigned>(barrier::word_count(kBarriers), 0U));
    const barrier::Words bound{words.data(), kBlocks};
    const auto run = [&](unsigned crossings) {
        check(cudaMemsetAsync(words.data(), 0, barrier::word_count(kBarriers) * sizeof(unsigned), stream), "clear");
        check(cudaStreamSynchronize(stream), "synchronize");
        const auto start = Clock::now();
        for (unsigned replay = 0; replay < 8U; ++replay) {
            check(cudaMemsetAsync(words.data(), 0, barrier::word_count(kBarriers) * sizeof(unsigned), stream), "clear");
            check(barrier::launch_cooperative(words.data(), barrier_kernel, dim3(kBlocks), dim3(kThreads),
                                              stream, bound, crossings), "cooperative barrier launch");
        }
        check(cudaGetLastError(), "barrier launch");
        check(cudaStreamSynchronize(stream), "synchronize");
        return std::chrono::duration<double, std::micro>(Clock::now() - start).count() / 8.0;
    };
    (void)run(kBarriers);
    const double with = run(kBarriers), without = run(0U);
    barrier::release(words.data());
    const double barrier_us = (with - without) / kBarriers;
    std::printf("strix-visit-cost/v1 nodes=%u replays=%u launch_us=%.3f barriers=%u blocks=%u barrier_us=%.3f "
                "persistent=%s\n", kNodes, kReplays, launch_us, kBarriers, kBlocks, barrier_us,
                launch_us >= 2.0 && launch_us > barrier_us ? "candidate" : "closed");
    return 0;
}

namespace plan = strix::moe_core::device_grouped;

struct PlanImage {
    std::vector<unsigned> offsets, touched, experts, begins, rows, slots, combine, count, failure;
    std::vector<float> weights;
    std::vector<plan::TileRows> gate_up, down;
};

bool same_tile(const plan::TileRows& a, const plan::TileRows& b) {
    return a.weights.codes == b.weights.codes && a.weights.block_scales == b.weights.block_scales &&
           a.weights.rows == b.weights.rows && a.weights.columns == b.weights.columns &&
           std::memcmp(&a.weights.outer_scale, &b.weights.outer_scale, sizeof(float)) == 0 &&
           a.weights.row_order == b.weights.row_order && a.input == b.input && a.output == b.output &&
           a.input_row == b.input_row && a.output_row == b.output_row && a.rows == b.rows;
}

enum class PlanFault { none, repeated, range, weight, status };

template <unsigned Experts, unsigned TopK>
PlanImage plan_arm(bool sparse, unsigned rows, std::uint32_t seed, PlanFault fault, cudaStream_t stream) {
    constexpr unsigned kHidden = 64U, kIntermediate = 32U, kRowsPerTile = 16U;
    const unsigned assignments = rows * TopK;
    const unsigned tiles = plan::tile_bound(rows, TopK, Experts, kRowsPerTile);
    std::vector<unsigned> ids(assignments), status(rows, 0U);
    std::vector<float> weights(assignments);
    std::uint32_t state = seed;
    const auto next = [&] { return state = state * 1664525U + 1013904223U; };
    for (unsigned r = 0; r < rows; ++r) {
        // Distinct experts per row; clustered on few experts for odd seeds so experts own several rows.
        const unsigned span = (seed & 1U) != 0U && Experts > 2U * TopK ? 2U * TopK : Experts;
        for (unsigned k = 0; k < TopK; ++k) {
            unsigned id;
            bool fresh;
            do {
                id = (next() >> 9U) % span;
                fresh = true;
                for (unsigned q = 0; q < k; ++q) fresh = fresh && ids[r * TopK + q] != id;
            } while (!fresh);
            ids[r * TopK + k] = id;
            weights[r * TopK + k] = static_cast<float>(next() >> 8U) * (1.0F / 16777216.0F);
        }
    }
    const unsigned at = (next() >> 5U) % assignments;
    if (fault == PlanFault::repeated) ids[at / TopK * TopK + (at % TopK + 1U) % TopK] = ids[at];
    if (fault == PlanFault::range) ids[at] = Experts + at;
    if (fault == PlanFault::weight) weights[at] = std::numeric_limits<float>::quiet_NaN();
    if (fault == PlanFault::status) status[at / TopK] = 4U;
    std::vector<plan::ExpertWeights> matrices(Experts);
    for (unsigned e = 0; e < Experts; ++e) {
        auto* base = reinterpret_cast<const std::uint8_t*>(std::uintptr_t{0x10000U} * (e + 1U));
        matrices[e].gate_up = {base, base + 64U, 2U * kIntermediate, kHidden, 1.0F + static_cast<float>(e), {}};
        matrices[e].down = {base + 128U, base + 192U, kHidden, kIntermediate, 2.0F + static_cast<float>(e), {}};
    }
    const Device<unsigned> d_ids(ids), d_status(status);
    const Device<float> d_weights(weights);
    const Device<plan::ExpertWeights> d_matrices(matrices);
    const Device<unsigned> offsets(Experts + 1U), touched(Experts), experts(tiles), begins(tiles + 1U);
    const Device<unsigned> csr_rows(assignments), slots(assignments), combine(assignments), count(1U), failure(1U);
    const Device<float> out_weights(assignments);
    const Device<plan::TileRows> gate_up(tiles), down(tiles);
    const Device<std::uint16_t> bf16(std::size_t{assignments} * kHidden);
    const Device<float> fp32(std::size_t{assignments} * kHidden);
    const plan::Args args{
        d_ids.data(), d_weights.data(), d_status.data(), rows, TopK, Experts, kRowsPerTile, d_matrices.data(),
        {offsets.data(), touched.data(), experts.data(), begins.data(), csr_rows.data(), slots.data()},
        {out_weights.data(), combine.data(), gate_up.data(), down.data(), count.data(), failure.data(), tiles},
        {bf16.data(), fp32.data(), kHidden, kIntermediate},
    };
    if (sparse) {
        check((plan::enqueue_sparse<Experts, TopK>(args, stream)), "enqueue_sparse");
    } else {
        using Planner = plan::Planner<Experts, TopK>;
        const Device<unsigned> scratch(Planner::scratch_bytes(rows) / sizeof(unsigned));
        check((plan::enqueue<Experts, TopK>(args, {scratch.data(), Planner::scratch_bytes(rows) / sizeof(unsigned)}, stream)),
              "enqueue");
        check(cudaStreamSynchronize(stream), "synchronize");
    }
    check(cudaStreamSynchronize(stream), "synchronize");
    return {offsets.download(), touched.download(), experts.download(), begins.download(), csr_rows.download(),
            slots.download(), combine.download(), count.download(), failure.download(), out_weights.download(),
            gate_up.download(), down.download()};
}

template <unsigned Experts, unsigned TopK>
int plan_cases(cudaStream_t stream) {
    int failures = 0;
    for (unsigned rows = 1U; rows <= 8U && rows * TopK <= plan::kSparseAssignments; ++rows) {
        bool pass = true;
        for (std::uint32_t seed = 1U; seed <= 12U && pass; ++seed) {
            const auto ref = plan_arm<Experts, TopK>(false, rows, seed * 2654435761U + rows, PlanFault::none, stream);
            const auto got = plan_arm<Experts, TopK>(true, rows, seed * 2654435761U + rows, PlanFault::none, stream);
            pass = ref.failure[0] == 0U && got.failure[0] == 0U && ref.count == got.count && ref.offsets == got.offsets &&
                   ref.touched == got.touched && ref.experts == got.experts && ref.begins == got.begins &&
                   ref.rows == got.rows && ref.slots == got.slots && ref.combine == got.combine &&
                   std::memcmp(ref.weights.data(), got.weights.data(), ref.weights.size() * sizeof(float)) == 0;
            for (unsigned tile = 0; pass && tile < ref.count[0]; ++tile)
                pass = same_tile(ref.gate_up[tile], got.gate_up[tile]) && same_tile(ref.down[tile], got.down[tile]);
        }
        bool faults = true;
        for (const auto fault : {PlanFault::repeated, PlanFault::range, PlanFault::weight, PlanFault::status}) {
            if (fault == PlanFault::repeated && TopK < 2U) continue;
            const auto ref = plan_arm<Experts, TopK>(false, rows, 77U + rows, fault, stream);
            const auto got = plan_arm<Experts, TopK>(true, rows, 77U + rows, fault, stream);
            faults = faults && ref.failure[0] != 0U && got.failure[0] != 0U && ref.count[0] == 0U && got.count[0] == 0U;
        }
        std::printf("visit-cut plan experts=%u top_k=%u rows=%u tables=%s faults=%s\n", Experts, TopK, rows,
                    pass ? "PASS" : "FAIL", faults ? "PASS" : "FAIL");
        failures += (pass ? 0 : 1) + (faults ? 0 : 1);
    }
    return failures;
}

int plan_identity(cudaStream_t stream) { return plan_cases<128U, 8U>(stream) + plan_cases<32U, 2U>(stream); }

namespace tile = strix::cuda::core::mma::microscaled;
namespace packed_weights = strix::weight::microscaled;

template <packed_weights::MatrixFormat Format>
std::vector<float> prologue_arm(bool fused, unsigned inputs, unsigned outputs, std::uint32_t seed, bool shift,
                                cudaStream_t stream, bool permuted = false) {
    constexpr bool nvfp4 = Format == packed_weights::MatrixFormat::nvfp4;
    constexpr unsigned kTiles = 5U;
    constexpr unsigned kTileRows[kTiles] = {1U, 3U, 8U, 2U, 5U};
    constexpr float kGateCap = 4.0F, kUpCap = 6.0F;
    unsigned assignments = 0U;
    for (const auto n : kTileRows) assignments += n;
    std::uint32_t state = seed;
    const auto next = [&] { return state = state * 1664525U + 1013904223U; };
    // Code and scale planes larger than either format reads; finite codes and scales near one.
    std::vector<std::uint8_t> codes(std::size_t{kTiles} * outputs * inputs + 64U), scales(std::size_t{kTiles} * outputs * inputs / 8U + 64U);
    for (auto& c : codes) {
        const auto v = next() >> 13U;
        c = nvfp4 ? static_cast<std::uint8_t>(v) : static_cast<std::uint8_t>((v & 0x80U) | (0x20U + v % 0x30U));
    }
    for (auto& c : scales) c = nvfp4 ? static_cast<std::uint8_t>(0x30U + (next() >> 11U) % 0x18U)
                                     : static_cast<std::uint8_t>(124U + (next() >> 11U) % 6U);
    const Device<std::uint8_t> d_codes(codes), d_scales(scales);
    const Device<float> gate_up(values(std::size_t{assignments} * outputs, seed ^ 0x9E3779B9U, 5.0F, true), kGuard);
    const Device<std::uint16_t> activation(std::size_t{assignments} * inputs + kGuard);
    const Device<float> apart(std::size_t{assignments} * outputs + kGuard);
    const Device<unsigned> failure(std::vector<unsigned>{0U}), count(std::vector<unsigned>{kTiles});
    std::vector<tile::view::TileRows> rows(kTiles);
    unsigned base = 0U, widest = 0U;
    for (unsigned t = 0; t < kTiles; ++t) {
        const auto code_stride = std::size_t{outputs} * inputs, scale_stride = code_stride / 8U;
        rows[t] = {{d_codes.data() + t * code_stride, d_scales.data() + t * scale_stride, outputs, inputs,
                    1.0F + 0.25F * static_cast<float>(t), {}},
                   activation.data() + std::size_t{base} * inputs,
                   // permuted: the tiles' output blocks in reverse order, so no output row is its own input's row
                   gate_up.data() + std::size_t{permuted ? assignments - base - kTileRows[t] : base} * outputs,
                   inputs, outputs, kTileRows[t]};
        base += kTileRows[t];
        widest = std::max(widest, kTileRows[t]);
    }
    const Device<tile::view::TileRows> d_rows(rows);
    tile::view::Args args{d_rows.data(), kTiles, inputs, outputs, count.data(), failure.data(), widest};
    args.decode = shift ? tile::view::Decode::shift : tile::view::Decode::reference;
    args.mean_tile_rows = (assignments + kTiles - 1U) / kTiles;
    if (fused) {
        check(tile::launch_activated_down<Format>(
                  args, {gate_up.data(), apart.data(), kGateCap, kUpCap, activation.data(), outputs}, stream),
              "launch_activated_down");
        check(cudaStreamSynchronize(stream), "synchronize");
        return apart.download();
    }
    check(strix::moe_core::expert_activation::launch(
              {gate_up.data(), activation.data(), assignments, inputs, outputs, inputs, failure.data()}, kGateCap,
              kUpCap, stream), "activation");
    check(tile::launch<Format>(args, stream), "down projection");
    check(cudaStreamSynchronize(stream), "synchronize");
    return gate_up.download();
}

// Expert stage forms on one tile mix. Stage::gate_up: K = hidden token rows through the assignment map, forms
// {gather + gate-up launch, gathered gate-up}. Stage::down: [gate | up] rows, forms {activation + down launch,
// activated down}. run() returns the stage's output rows; time() the microseconds of one stage (enqueue + completion,
// replays averaged, after a warm launch).
enum class Stage { gate_up, down };
template <packed_weights::MatrixFormat Format>
struct ExpertStageCase {
    static constexpr bool nvfp4 = Format == packed_weights::MatrixFormat::nvfp4;
    static constexpr float kGateCap = 4.0F, kUpCap = 6.0F;
    Stage stage;
    unsigned inputs, outputs, tiles, assignments = 0U, widest = 0U, tokens;
    std::deque<Device<std::uint8_t>> planes;
    std::deque<Device<float>> fp32;
    std::deque<Device<std::uint16_t>> bf16;
    std::deque<Device<std::uint32_t>> maps;
    std::deque<Device<unsigned>> words;
    std::deque<Device<tile::view::TileRows>> descriptors;
    tile::view::Args args{};

    ExpertStageCase(Stage which, unsigned k, unsigned n, std::span<const unsigned> tile_rows, std::uint32_t seed,
                    bool shift)
        : stage(which), inputs(k), outputs(n), tiles(static_cast<unsigned>(tile_rows.size())) {
        for (const auto rows : tile_rows) {
            assignments += rows;
            widest = std::max(widest, rows);
        }
        tokens = std::max(1U, widest);
        std::uint32_t state = seed;
        const auto next = [&] { return state = state * 1664525U + 1013904223U; };
        const auto code_stride = std::size_t{outputs} * inputs, scale_stride = code_stride / 8U;
        std::vector<std::uint8_t> codes(std::size_t{tiles} * code_stride + 64U), scales(std::size_t{tiles} * scale_stride + 64U);
        for (auto& c : codes) {
            const auto v = next() >> 13U;
            c = nvfp4 ? static_cast<std::uint8_t>(v) : static_cast<std::uint8_t>((v & 0x80U) | (0x20U + v % 0x30U));
        }
        for (auto& c : scales) c = nvfp4 ? static_cast<std::uint8_t>(0x30U + (next() >> 11U) % 0x18U)
                                         : static_cast<std::uint8_t>(124U + (next() >> 11U) % 6U);
        planes.emplace_back(codes);
        planes.emplace_back(scales);
        // fp32[0]: the stage's FP32 operand (token rows, or [gate | up] rows); fp32[1]: its output rows; fp32[2]:
        // the activated down's separate output rows.
        const auto operand_row = stage == Stage::gate_up ? std::size_t{inputs} : std::size_t{2U} * inputs;
        const auto operand_rows = stage == Stage::gate_up ? tokens : assignments;
        fp32.emplace_back(values(operand_rows * operand_row, seed ^ 0x9E3779B9U, 5.0F, true), kGuard);
        fp32.emplace_back(std::size_t{assignments} * outputs + kGuard);
        fp32.emplace_back(std::size_t{assignments} * outputs + kGuard);
        bf16.emplace_back(std::size_t{assignments} * inputs + kGuard);  // gathered copy / activation image
        std::vector<std::uint32_t> map(assignments);
        for (auto& token : map) token = (next() >> 9U) % tokens;
        maps.emplace_back(map);
        words.emplace_back(std::vector<unsigned>{0U});
        words.emplace_back(std::vector<unsigned>{tiles});
        std::vector<tile::view::TileRows> rows(tiles);
        unsigned base = 0U;
        for (unsigned t = 0; t < tiles; ++t) {
            // down: the descriptors' outputs alias the [gate | up] rows (outputs == 2 x inputs), as in the dispatch.
            float* const out = stage == Stage::down ? fp32[0].data() : fp32[1].data();
            rows[t] = {{planes[0].data() + t * code_stride, planes[1].data() + t * scale_stride, outputs, inputs,
                        1.0F + 0.25F * static_cast<float>(t % 5U), {}},
                       bf16[0].data() + std::size_t{base} * inputs, out + std::size_t{base} * outputs, inputs, outputs,
                       tile_rows[t]};
            base += tile_rows[t];
        }
        descriptors.emplace_back(rows);
        args = {descriptors[0].data(), tiles, inputs, outputs, words[1].data(), words[0].data(), widest};
        args.decode = shift ? tile::view::Decode::shift : tile::view::Decode::reference;
        args.mean_tile_rows = (assignments + tiles - 1U) / tiles;
    }

    void enqueue(bool fused, cudaStream_t stream) const {
        if (stage == Stage::gate_up) {
            if (fused) {
                check(tile::launch_gathered_gate_up<Format>(
                          args, {fp32[0].data(), inputs, maps[0].data(), bf16[0].data()}, stream), "gathered gate-up");
                return;
            }
            check(strix::moe_core::grouped_rows::gather(
                      {fp32[0].data(), inputs, maps[0].data(), assignments, inputs, bf16[0].data(), inputs,
                       words[0].data()}, stream), "gather");
            check(tile::launch<Format>(args, stream), "gate-up projection");
            return;
        }
        if (fused) {
            check(tile::launch_activated_down<Format>(
                      args, {fp32[0].data(), fp32[2].data(), kGateCap, kUpCap, bf16[0].data(), outputs}, stream),
                  "activated down");
            return;
        }
        check(strix::moe_core::expert_activation::launch(
                  {fp32[0].data(), bf16[0].data(), assignments, inputs, outputs, inputs, words[0].data()}, kGateCap,
                  kUpCap, stream), "activation");
        check(tile::launch<Format>(args, stream), "down projection");
    }

    [[nodiscard]] std::vector<float> run(bool fused, cudaStream_t stream) const {
        enqueue(fused, stream);
        check(cudaStreamSynchronize(stream), "synchronize");
        auto rows = (stage == Stage::down ? (fused ? fp32[2] : fp32[0]) : fp32[1]).download();
        rows.resize(std::size_t{assignments} * outputs);
        return rows;
    }

    // The down's split arm overwrites its [gate | up] rows: timing reads whatever they hold, the work is the same.
    [[nodiscard]] double time(bool fused, unsigned replays, cudaStream_t stream) const {
        enqueue(fused, stream);
        check(cudaStreamSynchronize(stream), "synchronize");
        const auto start = std::chrono::steady_clock::now();
        for (unsigned i = 0; i < replays; ++i) {
            enqueue(fused, stream);
            check(cudaStreamSynchronize(stream), "synchronize");
        }
        const std::chrono::duration<double, std::micro> elapsed = std::chrono::steady_clock::now() - start;
        return elapsed.count() / replays;
    }
};

int gather_identity(cudaStream_t stream) {
    using Format = packed_weights::MatrixFormat;
    constexpr unsigned kTileRows[] = {1U, 3U, 8U, 2U, 5U, 16U, 1U};
    int failures = 0;
    for (const auto& [inputs, outputs] : {std::pair{64U, 128U}, std::pair{2304U, 2304U}}) {
        for (unsigned form = 0; form < 3U; ++form) {
            bool pass = true;
            for (std::uint32_t seed = 1U; seed <= 4U && pass; ++seed) {
                const auto compare = [&]<Format F>() {
                    // Two cases: the split arm's gathered copy must not exist for the fused one.
                    const ExpertStageCase<F> split(Stage::gate_up, inputs, outputs, kTileRows, seed * 131U, form == 1U);
                    const ExpertStageCase<F> fused(Stage::gate_up, inputs, outputs, kTileRows, seed * 131U, form == 1U);
                    const auto ref = split.run(false, stream), got = fused.run(true, stream);
                    return ref.size() == got.size() && std::memcmp(ref.data(), got.data(), ref.size() * sizeof(float)) == 0;
                };
                pass = form == 2U ? compare.template operator()<Format::mxfp8>() : compare.template operator()<Format::nvfp4>();
            }
            std::printf("visit-cut gather K=%u N=%u experts=%s gate_up=%s\n", inputs, outputs,
                        form == 2U ? "mxfp8" : form == 1U ? "nvfp4-shift" : "nvfp4", pass ? "PASS" : "FAIL");
            failures += pass ? 0 : 1;
        }
    }
    return failures;
}

// The costs exec::visit_cut::form_chosen compares (STRIX_EXPERT_PROLOGUE_{SPLIT,FUSED}_US and
// STRIX_EXPERT_GATHER_{SPLIT,FUSED}_US): a C1 verify window's mix, 4 rows x top-8 over 24 experts.
int stage_cost(cudaStream_t stream) {
    using Format = packed_weights::MatrixFormat;
    constexpr unsigned kTileRows[] = {1U, 1U, 2U, 1U, 1U, 1U, 3U, 1U, 1U, 2U, 1U, 1U,
                                      1U, 2U, 1U, 1U, 1U, 1U, 2U, 1U, 1U, 1U, 2U, 1U};
    constexpr unsigned kReplays = 200U;
    for (const bool shift : {false, true}) {
        const ExpertStageCase<Format::nvfp4> gate_up(Stage::gate_up, 2304U, 2304U, kTileRows, 17U, shift);
        const ExpertStageCase<Format::nvfp4> down(Stage::down, 1152U, 2304U, kTileRows, 19U, shift);
        // Both orders, the lower of the two per arm.
        double cost[2][2][2];
        for (unsigned order = 0; order < 2U; ++order)
            for (unsigned arm = 0; arm < 2U; ++arm) {
                const bool fused = (arm == 1U) != (order == 1U);
                cost[0][fused ? 1 : 0][order] = gate_up.time(fused, kReplays, stream);
                cost[1][fused ? 1 : 0][order] = down.time(fused, kReplays, stream);
            }
        const auto best = [&](unsigned stage, unsigned fused) { return std::min(cost[stage][fused][0], cost[stage][fused][1]); };
        std::printf("strix-expert-stage-cost/v1 form=gather decode=%s tiles=24 assignments=32 replays=%u split_us=%.3f "
                    "fused_us=%.3f\n", shift ? "shift" : "reference", kReplays, best(0U, 0U), best(0U, 1U));
        std::printf("strix-expert-stage-cost/v1 form=prologue decode=%s tiles=24 assignments=32 replays=%u split_us=%.3f "
                    "fused_us=%.3f\n", shift ? "shift" : "reference", kReplays, best(1U, 0U), best(1U, 1U));
    }
    return 0;
}

int prologue_identity(cudaStream_t stream) {
    using Format = packed_weights::MatrixFormat;
    int failures = 0;
    for (const auto& [inputs, outputs] : {std::pair{64U, 128U}, std::pair{1152U, 2304U}}) {
        for (unsigned form = 0; form < 3U; ++form) {
            bool pass = true;
            for (std::uint32_t seed = 1U; seed <= 4U && pass; ++seed) {
                // permuted: down outputs at other assignments' rows than their inputs (review P2-3): the prologue
                // activates the row the descriptor's input addresses.
                for (const bool permuted : {false, true}) {
                    const auto arm = [&](bool fused) {
                        return form == 2U
                            ? prologue_arm<Format::mxfp8>(fused, inputs, outputs, seed * 97U, false, stream, permuted)
                            : prologue_arm<Format::nvfp4>(fused, inputs, outputs, seed * 97U, form == 1U, stream, permuted);
                    };
                    const auto ref = arm(false), got = arm(true);
                    // Rows only: the reference image ends in gate-up's guard words, the fused one in its own.
                    const auto live = ref.size() - kGuard;
                    pass = pass && got.size() == ref.size() &&
                           std::memcmp(ref.data(), got.data(), live * sizeof(float)) == 0;
                }
            }
            std::printf("visit-cut prologue K=%u N=%u experts=%s down=%s\n", inputs, outputs,
                        form == 2U ? "mxfp8" : form == 1U ? "nvfp4-shift" : "nvfp4", pass ? "PASS" : "FAIL");
            failures += pass ? 0 : 1;
        }
    }
    return failures;
}

// window_route (reference arm only): the packed verify window's launches instead of the automatic route's.
std::vector<std::vector<float>> join_arm(bool joined, bool full, bool round, unsigned rows, cudaStream_t stream,
                                         bool window_route = false) {
    namespace rows_core = strix::cuda_core;
    constexpr unsigned kWidth = Shape::kHiddenWidth;
    constexpr unsigned kOutputs[8] = {kWidth, 256U, 16U, 3072U, 768U, 768U, 64U, 64U};  // q, relative, sink, gate, k, v, taps
    constexpr unsigned kInput[8] = {0U, 0U, 0U, 0U, 1U, 2U, 1U, 2U};
    const unsigned count = full ? 8U : 6U;
    std::deque<Device<float>> inputs;
    for (unsigned i = 0; i < 3U; ++i) {
        auto host = values(std::size_t{rows} * kWidth, 101U + i, 2.0F, true);
        for (auto& v : host) v = strix::weight::scalar_float::bf16_round(v);
        inputs.emplace_back(host);
    }
    std::deque<Device<std::uint16_t>> weights;
    std::deque<Device<float>> outputs;
    std::vector<strix::core::Bf16RowProjection> projections(count);
    for (unsigned j = 0; j < count; ++j) {
        weights.emplace_back(bf16_weights(std::size_t{kOutputs[j]} * kWidth, 7U + j));
        outputs.emplace_back(std::size_t{rows} * kOutputs[j] + kGuard);
        projections[j] = {weights[j].data(), kOutputs[j], outputs[j].data(), round};
    }
    const auto input_of = [&](unsigned j) { return inputs[full ? kInput[j] : 0U].data(); };
    // The groups of attn_core::enqueue_prepared_gqa: local = one linear of six (cut 4 + 2); full = query, key, value.
    std::vector<std::vector<strix::core::Bf16RowProjection>> members;
    std::vector<const float*> member_input;
    const auto group = [&](std::initializer_list<unsigned> ids) {
        members.emplace_back();
        for (const auto j : ids) members.back().push_back(projections[j]);
        member_input.push_back(input_of(*ids.begin()));
    };
    if (full) {
        group({0U, 1U, 2U, 3U});
        group({4U, 6U});
        group({5U, 7U});
    } else {
        group({0U, 1U, 2U, 3U});
        group({4U, 5U});
    }
    int device = 0, units = 0;
    check(cudaGetDevice(&device), "device");
    check(cudaDeviceGetAttribute(&units, cudaDevAttrMultiProcessorCount, device), "units");
    strix::device::Profile profile{};
    profile.units = static_cast<unsigned>(units);
    if (joined) {
        std::vector<rows_core::Bf16DenseRowGroup> groups;
        for (std::size_t g = 0; g < members.size(); ++g) groups.push_back({member_input[g], kWidth, members[g]});
        check(rows_core::enqueue_bf16_dense_row_groups(groups, rows, profile, stream), "joined rows");
    } else if (window_route) {
        for (std::size_t g = 0; g < members.size(); ++g)
            check(rows_core::enqueue_bf16_dense_rows(member_input[g], kWidth, rows, members[g], stream,
                                                     rows_core::DenseArith::mma3, nullptr, &profile,
                                                     strix::core::Bf16Operand::fp32, nullptr,
                                                     strix::serve::ResidentDenseRows::packed_window), "window rows");
    } else {
        for (std::size_t g = 0; g < members.size(); ++g)
            check(rows_core::enqueue_bf16_dense_rows(member_input[g], kWidth, rows, members[g], stream,
                                                     rows_core::DenseArith::mma3, nullptr), "group rows");
    }
    check(cudaStreamSynchronize(stream), "synchronize");
    std::vector<std::vector<float>> images;
    for (const auto& output : outputs) images.push_back(output.download());
    return images;
}

int join_identity(cudaStream_t stream) {
    int failures = 0;
    for (const unsigned rows : {2U, 5U, 8U}) {
        for (const bool full : {false, true}) {
            for (const bool round : {false, true}) {
                const auto ref = join_arm(false, full, round, rows, stream);
                const auto got = join_arm(true, full, round, rows, stream);
                bool pass = ref.size() == got.size();
                for (std::size_t j = 0; pass && j < ref.size(); ++j) pass = same(ref[j], got[j]);
                std::printf("visit-cut join rows=%u attention=%s round=%d %s\n", rows, full ? "full" : "local", round,
                            pass ? "PASS" : "FAIL");
                failures += pass ? 0 : 1;
            }
        }
    }
    return failures;
}

// Review P2-2: one cell per dense route cuda_dense_rows() can resolve for a window of 2..8 rows whose launches the
// join replaces. `join` is the automatic route; this is the packed verify window (the rows planner, verify domain).
int join_routes(cudaStream_t stream) {
    int failures = 0;
    for (const unsigned rows : {2U, 3U, 4U, 5U, 8U}) {
        for (const bool full : {false, true}) {
            for (const bool round : {false, true}) {
                const auto ref = join_arm(false, full, round, rows, stream, true);
                const auto got = join_arm(true, full, round, rows, stream);
                bool pass = ref.size() == got.size();
                for (std::size_t j = 0; pass && j < ref.size(); ++j) pass = same(ref[j], got[j]);
                std::printf("visit-cut routes route=packed_window rows=%u attention=%s round=%d %s\n", rows,
                            full ? "full" : "local", round, pass ? "PASS" : "FAIL");
                failures += pass ? 0 : 1;
            }
        }
    }
    return failures;
}

// Sites norm_join and read_norm_join. form 0: the producer's own launches, then the joined launch; 1: the producer
// bound into the joined launch. `declined` (form 1): the launch answered cudaErrorNotSupported (nothing enqueued).
struct JoinInputImages {
    std::vector<std::vector<float>> outputs, normalized, raw;
    bool cleared = true;
};
bool same(const JoinInputImages& a, const JoinInputImages& b) {
    if (a.outputs.size() != b.outputs.size() || a.normalized.size() != b.normalized.size() || a.raw.size() != b.raw.size())
        return false;
    for (std::size_t i = 0; i < a.outputs.size(); ++i)
        if (!same(a.outputs[i], b.outputs[i])) return false;
    for (std::size_t i = 0; i < a.normalized.size(); ++i)
        if (!same(a.normalized[i], b.normalized[i])) return false;
    for (std::size_t i = 0; i < a.raw.size(); ++i)
        if (!same(a.raw[i], b.raw[i])) return false;
    return a.cleared && b.cleared;
}

// replays: 0 eager launches twice; n > 0: the launches captured once and the graph launched n times.
JoinInputImages join_input_arm(bool bound, bool read_norm, bool full, bool gained, unsigned rows, std::uint32_t seed,
                               unsigned replays, cudaStream_t stream, bool* declined) {
    namespace rows_core = strix::cuda_core;
    constexpr unsigned kWidth = Shape::kHiddenWidth;
    constexpr unsigned kOutputs[8] = {kWidth, 256U, 16U, 3072U, 768U, 768U, 64U, 64U};
    constexpr unsigned kInput[8] = {0U, 0U, 0U, 0U, 1U, 2U, 1U, 2U};
    const unsigned count = full ? 8U : 6U, inputs = full ? 3U : 1U;
    const auto elements = std::size_t{rows} * kWidth;
    if (declined) *declined = false;
    std::deque<Device<float>> raw, normalized, outputs;
    std::deque<Device<std::uint16_t>> weights, gains;
    for (unsigned i = 0; i < inputs; ++i) {
        auto host = values(elements, seed + i, 3.0F, seed % 2U == 0U);
        // An all-zero row (the epsilon alone under the root) and a huge row.
        if (rows > 1U && seed % 3U == 0U) std::fill(host.begin() + kWidth, host.begin() + 2U * kWidth, 0.0F);
        if (seed % 5U == 0U) for (unsigned k = 0; k < kWidth; ++k) host[k] *= 1.0e18F;
        raw.emplace_back(host, kGuard);
        normalized.emplace_back(elements + kGuard);
        gains.emplace_back(bf16_weights(kWidth, seed * 3U + i));
    }
    std::vector<strix::core::Bf16RowProjection> projections(count);
    for (unsigned j = 0; j < count; ++j) {
        weights.emplace_back(bf16_weights(std::size_t{kOutputs[j]} * kWidth, 7U + j));
        outputs.emplace_back(std::size_t{rows} * kOutputs[j] + kGuard);
        projections[j] = {weights[j].data(), kOutputs[j], outputs[j].data(), j % 2U == 0U};
    }
    const auto input_of = [&](unsigned j) { return normalized[full ? kInput[j] : 0U].data(); };
    std::vector<std::vector<strix::core::Bf16RowProjection>> members;
    std::vector<const float*> member_input;
    const auto group = [&](std::initializer_list<unsigned> ids) {
        members.emplace_back();
        for (const auto j : ids) members.back().push_back(projections[j]);
        member_input.push_back(input_of(*ids.begin()));
    };
    if (full) {
        group({0U, 1U, 2U, 3U});
        group({4U, 6U});
        group({5U, 7U});
    } else {
        group({0U, 1U, 2U, 3U});
        group({4U, 5U});
    }
    std::vector<rows_core::Bf16DenseRowGroup> groups;
    for (std::size_t g = 0; g < members.size(); ++g) groups.push_back({member_input[g], kWidth, members[g]});
    int device = 0, units = 0;
    check(cudaGetDevice(&device), "device");
    check(cudaDeviceGetAttribute(&units, cudaDevAttrMultiProcessorCount, device), "units");
    strix::device::Profile profile{};
    profile.units = static_cast<unsigned>(units);

    // read_norm: the readout of `current` against one previous block, one query per input.
    const Device<float> block(values(elements, seed ^ 0x55U, 1.0F, false)), current(values(elements, seed ^ 0x77U, 1.0F, false));
    const Device<float> queries(values(std::size_t{inputs} * kWidth, seed ^ 0x99U, 1.0F, false));
    const Device<unsigned long long> words(std::vector<unsigned long long>(2U, 0ULL));
    struct BarrierRelease {
        const void* owned;
        ~BarrierRelease() { strix::cuda_core::release_persistent_visit(owned); }
    } const barrier_release{words.data()};
    residual::TransitionArgs transition{};
    rows_core::Bf16JoinSite site{};
    if (read_norm) {
        const std::span<const float> previous[]{{block.data(), elements}};
        std::vector<std::span<float>> raws, norms;
        std::vector<const std::uint16_t*> gain_rows;
        for (unsigned i = 0; i < inputs; ++i) {
            raws.emplace_back(raw[i].data(), elements);
            norms.emplace_back(normalized[i].data(), elements);
            gain_rows.push_back(gained ? gains[i].data() : nullptr);
        }
        if (!residual::bind_residual_read_norm(transition, previous, {current.data(), elements},
                                               {queries.data(), std::size_t{inputs} * kWidth}, raws, norms, gain_rows,
                                               kWidth, 1e-6F, 1e-6F, rows)) {
            std::fprintf(stderr, "visit-cut read + norm does not bind\n");
            std::exit(EXIT_FAILURE);
        }
        site.read_norm = &transition;
        site.barrier = words.data();
    } else {
        site.count = inputs;
        site.epsilon = 1e-6F;
        for (unsigned i = 0; i < inputs; ++i)
            site.norms[i] = {raw[i].data(), normalized[i].data(), gained ? gains[i].data() : nullptr};
    }
    bool refused = false;
    const auto launches = [&] {
        if (bound) {
            const auto status = rows_core::enqueue_bf16_dense_row_groups(
                groups, rows, profile, stream, false, {}, nullptr, rows_core::Bf16KChainPolicy::automatic, &site);
            if (status == cudaErrorNotSupported) {
                refused = true;
                return;
            }
            check(status, "bound join");
            return;
        }
        if (read_norm) {
            check(strix::cuda::mix::enqueue_read_norm(transition, stream), "read + norm");
        } else {
            for (unsigned i = 0; i < inputs; ++i) {
                const rows_core::GroupedView layout{rows, 1U, kWidth};
                check(rows_core::rmsnorm_bf16(raw[i].data(), layout, gained ? gains[i].data() : nullptr,
                                              normalized[i].data(), layout, 1e-6F, stream), "norm");
            }
        }
        check(rows_core::enqueue_bf16_dense_row_groups(groups, rows, profile, stream), "joined rows");
    };
    if (replays == 0U) {
        launches();
        if (!refused) launches();  // a second launch on the same words and buffers
    } else {
        // A refusal enqueues nothing: probe it before the capture.
        if (bound) {
            launches();
            if (!refused) check(cudaStreamSynchronize(stream), "synchronize");
        }
        if (!refused) {
            cudaGraph_t graph = nullptr;
            cudaGraphExec_t exec = nullptr;
            check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal), "begin capture");
            launches();
            check(cudaStreamEndCapture(stream, &graph), "end capture");
            check(cudaGraphInstantiate(&exec, graph, 0), "instantiate");
            for (unsigned i = 0; i < replays; ++i) check(cudaGraphLaunch(exec, stream), "graph launch");
            check(cudaStreamSynchronize(stream), "synchronize");
            check(cudaGraphExecDestroy(exec), "exec destroy");
            check(cudaGraphDestroy(graph), "graph destroy");
        }
    }
    check(cudaStreamSynchronize(stream), "synchronize");
    if (refused) {
        if (declined) *declined = true;
        return {};
    }
    JoinInputImages out;
    for (const auto& o : outputs) out.outputs.push_back(o.download());
    for (const auto& n : normalized) out.normalized.push_back(n.download());
    if (read_norm) for (const auto& r : raw) out.raw.push_back(r.download());
    const auto barrier_words = words.download();
    out.cleared = barrier_words[0] == 0ULL && barrier_words[1] == 0ULL;
    return out;
}

int norm_join_identity(cudaStream_t stream) {
    int failures = 0;
    for (const unsigned rows : {1U, 2U, 3U, 4U, 5U, 8U}) {
        for (const bool full : {false, true}) {
            for (const bool gained : {true, false}) {
                bool pass = true, declined = false;
                for (std::uint32_t seed = 301U; seed <= 306U && pass; ++seed) {
                    const auto ref = join_input_arm(false, false, full, gained, rows, seed, 0U, stream, nullptr);
                    const auto got = join_input_arm(true, false, full, gained, rows, seed, 0U, stream, &declined);
                    pass = !declined && same(ref, got);
                }
                std::printf("visit-cut normjoin rows=%u attention=%s gain=%d %s\n", rows, full ? "full" : "local",
                            gained ? 1 : 0, pass ? "PASS" : declined ? "FAIL (declined)" : "FAIL");
                failures += pass ? 0 : 1;
            }
        }
    }
    return failures;
}

int read_norm_join_identity(cudaStream_t stream) {
    int failures = 0;
    for (const unsigned rows : {2U, 3U, 4U, 5U, 8U}) {
        for (const bool full : {false, true}) {
            for (const unsigned replays : {0U, 3U}) {
                bool pass = true, declined = false;
                for (std::uint32_t seed = 401U; seed <= 403U && pass && !declined; ++seed) {
                    const auto ref = join_input_arm(false, true, full, true, rows, seed, replays, stream, nullptr);
                    const auto got = join_input_arm(true, true, full, true, rows, seed, replays, stream, &declined);
                    if (!declined) pass = same(ref, got);
                }
                std::printf("visit-cut readjoin rows=%u attention=%s %s %s\n", rows, full ? "full" : "local",
                            replays == 0U ? "eager x2" : "graph x3", declined ? "not resident" : pass ? "PASS" : "FAIL");
                failures += pass ? 0 : 1;
            }
        }
    }
    return failures;
}

std::vector<std::vector<float>> controller_arm(bool site_launch, unsigned rows, cudaStream_t stream) {
    namespace block = strix::core::controller_block;
    namespace rows_core = strix::cuda_core;
    constexpr unsigned kWidth = rows_core::kControllerWidth, kRank = block::kRank;
    const auto elements = std::size_t{rows} * kWidth;
    const auto scratch_elements = (block::scratch_elements_for(rows, kWidth) + 3U) / 4U * 4U;
    std::deque<Device<float>> raw, message, output, scratch;
    std::deque<Device<std::uint16_t>> down, forget, gain, scale;
    block::Streams site{};
    site.count = block::kMaxStreams;
    for (unsigned i = 0; i < block::kMaxStreams; ++i) {
        raw.emplace_back(values(elements, 201U + i, 2.0F, true));
        message.emplace_back(values(elements, 211U + i, 2.0F, true));
        output.emplace_back(elements + kGuard);
        scratch.emplace_back(scratch_elements + kGuard);
        down.emplace_back(bf16_weights(std::size_t{kRank} * 2U * kWidth, 221U + i));
        forget.emplace_back(bf16_weights(std::size_t{kWidth} * kRank, 231U + i));
        gain.emplace_back(bf16_weights(std::size_t{kWidth} * kRank, 241U + i));
        scale.emplace_back(bf16_weights(kWidth, 251U + i));
        block::Args args{};
        args.raw = raw[i].data();
        args.message = message[i].data();
        args.down = down[i].data();
        args.forget = forget[i].data();
        args.gain = gain[i].data();
        args.scale = scale[i].data();
        args.output = output[i].data();
        args.rows = rows;
        args.width = kWidth;
        args.rank = kRank;
        args.operand_epsilon = args.norm_epsilon = 1e-6F;
        args.round_operands = args.round_latent = true;
        args.scratch = scratch[i].data();
        args.scratch_elements = scratch_elements;
        site.args[i] = args;
    }
    if (site_launch) {
        if (!rows_core::controller_block_site_admits(site)) {
            std::fprintf(stderr, "visit-cut controller site not admitted\n");
            std::exit(EXIT_FAILURE);
        }
        check(rows_core::controller_block_down(site, stream), "site down");
        check(rows_core::controller_block_gate(site, stream), "site gate");
    } else {
        for (unsigned i = 0; i < site.count; ++i)
            check(rows_core::enqueue_controller_block(site.args[i], stream), "controller");
    }
    check(cudaStreamSynchronize(stream), "synchronize");
    std::vector<std::vector<float>> images;
    for (const auto& rows_out : output) images.push_back(rows_out.download());
    return images;
}

// Site controller_read. form 0: launch_mix (the readout) then the message form's two launches per controller; 1: the
// banks form's two launches per controller; 2: the banks form as one site launch per leaf (grid z = controller).
// Returns each controller's output rows followed by its readout rows (the message the gate launch read).
std::vector<std::vector<float>> controller_read_arm(unsigned form, unsigned rows, cudaStream_t stream) {
    namespace block = strix::core::controller_block;
    namespace rows_core = strix::cuda_core;
    constexpr unsigned kWidth = rows_core::kControllerWidth, kRank = block::kRank;
    const auto elements = std::size_t{rows} * kWidth;
    const auto scratch_elements = (block::scratch_elements_for(rows, kWidth) + 3U) / 4U * 4U;
    // The banks of a pass 1-2 visit are shared by its controllers; each has its own query.
    const Device<float> bank0(values(elements, 261U, 1.5F, true)), bank1(values(elements, 263U, 1.5F, true));
    std::deque<Device<float>> raw, query, message, output, scratch;
    std::deque<Device<std::uint16_t>> down, forget, gain, scale;
    block::Streams site{};
    site.count = block::kMaxStreams;
    for (unsigned i = 0; i < block::kMaxStreams; ++i) {
        raw.emplace_back(values(elements, 201U + i, 2.0F, true));
        query.emplace_back(values(kWidth, 271U + i, 1.0F, false));
        message.emplace_back(elements + kGuard);
        output.emplace_back(elements + kGuard);
        scratch.emplace_back(scratch_elements + kGuard);
        down.emplace_back(bf16_weights(std::size_t{kRank} * 2U * kWidth, 221U + i));
        forget.emplace_back(bf16_weights(std::size_t{kWidth} * kRank, 231U + i));
        gain.emplace_back(bf16_weights(std::size_t{kWidth} * kRank, 241U + i));
        scale.emplace_back(bf16_weights(kWidth, 251U + i));
        block::Args args{};
        args.raw = raw[i].data();
        if (form == 0U) {
            args.message = message[i].data();
        } else {
            args.bank0 = bank0.data();
            args.bank1 = bank1.data();
            args.query = query[i].data();
        }
        args.down = down[i].data();
        args.forget = forget[i].data();
        args.gain = gain[i].data();
        args.scale = scale[i].data();
        args.output = output[i].data();
        args.rows = rows;
        args.width = kWidth;
        args.rank = kRank;
        args.operand_epsilon = args.norm_epsilon = 1e-6F;
        args.round_operands = args.round_latent = true;
        args.scratch = scratch[i].data();
        args.scratch_elements = scratch_elements;
        site.args[i] = args;
    }
    if (form == 0U) {
        for (unsigned i = 0; i < site.count; ++i) {
            residual::MixArgs mix{};
            mix.banks[0] = bank0.data();
            mix.banks[1] = bank1.data();
            mix.bank_count = 2U;
            mix.queries = query[i].data();
            mix.output[0] = message[i].data();
            mix.rows = rows;
            mix.width = kWidth;
            mix.query_count = 1U;
            mix.epsilon = 1e-6F;
            mix.normalized = true;
            check(residual::launch_mix(mix, stream), "readout");
            check(rows_core::enqueue_controller_block(site.args[i], stream), "controller");
        }
    } else if (form == 1U) {
        for (unsigned i = 0; i < site.count; ++i) {
            if (!rows_core::controller_block_banks_admits(site.args[i])) {
                std::fprintf(stderr, "visit-cut controller banks form not admitted\n");
                std::exit(EXIT_FAILURE);
            }
            check(rows_core::enqueue_controller_block(site.args[i], stream), "banks controller");
        }
    } else {
        if (!rows_core::controller_block_site_banks_admits(site)) {
            std::fprintf(stderr, "visit-cut controller banks site not admitted\n");
            std::exit(EXIT_FAILURE);
        }
        check(rows_core::controller_block_down(site, stream), "banks site down");
        check(rows_core::controller_block_gate(site, stream), "banks site gate");
    }
    check(cudaStreamSynchronize(stream), "synchronize");
    std::vector<std::vector<float>> images;
    for (unsigned i = 0; i < site.count; ++i) {
        images.push_back(output[i].download());
        // The readout rows: the readout launch's output, or the scratch's readout plane ([rows][width] at rows x width).
        auto readout = form == 0U ? message[i].download() : scratch[i].download();
        const auto first = form == 0U ? std::size_t{0} : elements;
        images.emplace_back(readout.begin() + static_cast<std::ptrdiff_t>(first),
                            readout.begin() + static_cast<std::ptrdiff_t>(first + elements));
    }
    return images;
}

int controller_read_identity(cudaStream_t stream) {
    int failures = 0;
    for (const unsigned rows : {1U, 2U, 3U, 4U, 5U, 8U, 16U}) {
        const auto ref = controller_read_arm(0U, rows, stream);
        for (const unsigned form : {1U, 2U}) {
            const auto got = controller_read_arm(form, rows, stream);
            bool pass = ref.size() == got.size();
            for (std::size_t i = 0; pass && i < ref.size(); ++i) pass = same(ref[i], got[i]);
            std::printf("visit-cut read rows=%u launches=%s %s\n", rows, form == 1U ? "per-controller" : "site",
                        pass ? "PASS" : "FAIL");
            failures += pass ? 0 : 1;
        }
    }
    return failures;
}

int controller_identity(cudaStream_t stream) {
    int failures = 0;
    for (const unsigned rows : {2U, 5U, 8U, 16U}) {
        const auto ref = controller_arm(false, rows, stream), got = controller_arm(true, rows, stream);
        bool pass = ref.size() == got.size();
        for (std::size_t i = 0; pass && i < ref.size(); ++i) pass = same(ref[i], got[i]);
        std::printf("visit-cut controller rows=%u streams=3 %s\n", rows, pass ? "PASS" : "FAIL");
        failures += pass ? 0 : 1;
    }
    return failures;
}

}  // namespace

int main(int argc, char** argv) {
    const std::string_view mode = argc > 1 ? argv[1] : "all";
    cudaStream_t stream = nullptr;
    check(cudaStreamCreate(&stream), "stream");
    int failures = 0;
    if (mode == "all" || mode == "identity") failures += identity(stream);
    if (mode == "all" || mode == "tails") failures += tails(stream);
    if (mode == "all" || mode == "plan") failures += plan_identity(stream);
    if (mode == "all" || mode == "prologue") failures += prologue_identity(stream);
    if (mode == "all" || mode == "join") failures += join_identity(stream);
    if (mode == "all" || mode == "routes") failures += join_routes(stream);
    if (mode == "all" || mode == "normjoin") failures += norm_join_identity(stream);
    if (mode == "all" || mode == "readjoin") failures += read_norm_join_identity(stream);
    if (mode == "all" || mode == "controller") failures += controller_identity(stream);
    if (mode == "all" || mode == "read") failures += controller_read_identity(stream);
    if (mode == "all" || mode == "gather") failures += gather_identity(stream);
    if (mode == "all" || mode == "cost") failures += cost(stream);
    if (mode == "all" || mode == "stagecost") failures += stage_cost(stream);
    check(cudaStreamDestroy(stream), "stream destroy");
    std::printf("visit-cut fixture: %s\n", failures == 0 ? "PASS" : "FAIL");
    return failures == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
}
