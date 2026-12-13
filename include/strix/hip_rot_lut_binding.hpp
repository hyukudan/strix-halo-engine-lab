#pragma once
// Residency and dispatch of a bound rot-lut pack (strix/weight/rot_lut_binding.hpp) on the HIP backend: the matrices a
// binding plan lists are uploaded once, registered under the device address of the tensor they replace, and the
// existing shared families (vocabulary head, routed experts, dense rows) ask this registry before they launch their
// incumbent kernel. The evaluations are the compiled launches of strix/hip_rot_lut_launcher.hpp (rows_valu for 1 .. 4
// input rows, tile_iu8 above), fed by an A8 input stage that reads the caller's rows where they are.
//
// Nothing here runs unless a Residency is alive: bound_count() is zero, every find_bound() is one relaxed load, and
// each family keeps its incumbent launch (same kernels, same arguments). With a Residency, a matrix that is not in
// the registry still keeps its incumbent launch, so a pack may hold any subset of a model.
//
// Suspension. find_bound() returns nothing while q6p::iu4 dispatch is suspended on the calling thread
// (q6p::iu4::SuspendScope: the exact golden replay, the reference scope of a prompt walk) or a calibration tap is
// open: both read the reference weights. The one exception is the pack prompt binding (STRIX_ROT_LUT_PREFILL,
// strix/moe_rot_lut_prompt_plan.hpp): find_bound_prompt() also answers at the suspension depth a prompt walk declared
// with PromptWalkScope, so the walk's routed full-T steps reach the pack while every other site keeps find_bound().
//
// Workspace. The input stage and the batched outputs need device scratch (A8 codes and scales, the contiguous result
// of a tensor-schedule launch). It is owned here, one arena per stream, allocated on the first launch of a stream and
// kept until the Residency is destroyed; no caller's temporary buffer grows.
// Home: shared (HIP backend binding).
#include "strix/hip_rot_lut_launcher.hpp"
#include "strix/moe_rot_lut_prompt_plan.hpp"
#include "strix/weight/rot_lut_binding.hpp"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace strix::hip_rot_lut {

inline constexpr unsigned kMaxBoundRows = 64U;   // input rows of one bound launch (a decode window or cohort piece)
inline constexpr unsigned kMaxRoutedSlots = 16U; // routed experts of one token
inline constexpr unsigned kTableWords = 8U;      // level table words of one expert (four used at 4 bits)
inline constexpr unsigned kMaxBoundSegments = 5U; // projections combined by a dense-row site

// A registered matrix. A bank is one matrix of experts x expert_rows rows; `tables` holds kTableWords words per
// expert on the device (every expert of a bank carries its own level table).
struct BoundMatrix {
    MatrixView view{};  // table = the table of expert 0
    std::uint32_t experts = 1, expert_rows = 0;
    const std::uint32_t* tables = nullptr;
    weight::rot_lut::Site site = weight::rot_lut::Site::dense;
};

namespace detail {
inline std::atomic<std::uint64_t> bound_matrices{0};
}
// Registered matrices (lock-free; a launcher skips the lookup when zero).
[[nodiscard]] inline std::uint64_t bound_count() noexcept { return detail::bound_matrices.load(std::memory_order_relaxed); }
// The matrix registered for the tensor at `original` when its shape is exactly experts x rows x columns.
[[nodiscard]] std::shared_ptr<const BoundMatrix> find_bound(const void* original, std::uint32_t rows, std::uint32_t columns,
                                                            std::uint32_t experts = 1U) noexcept;

// The pack prompt binding's lookup (the routed full-T prompt step only): find_bound's answer whenever
// moe_rot_lut_prompt::lookup_open(prompt_scope()) holds. A prompt walk opens a PromptWalkScope inside its reference
// scope (after its q6p::iu4::SuspendScope) to declare the suspension depth its rows run at; scopes nest and restore.
struct PromptWalkScope {
    PromptWalkScope() noexcept;
    ~PromptWalkScope();
    PromptWalkScope(const PromptWalkScope&) = delete;
    PromptWalkScope& operator=(const PromptWalkScope&) = delete;

private:
    int previous_;
};
[[nodiscard]] moe_rot_lut_prompt::Scope prompt_scope() noexcept;
[[nodiscard]] std::shared_ptr<const BoundMatrix> find_bound_prompt(const void* original, std::uint32_t rows,
                                                                   std::uint32_t columns, std::uint32_t experts = 1U) noexcept;

// True when a matrix is registered for the tensor at `original`, whatever its shape and whether or not dispatch is
// suspended: what a site that cannot run the pack evaluation asks before it records that it keeps its incumbent.
[[nodiscard]] bool registered(const void* original) noexcept;
// The lever a bound pack answers to in decline records and receipts (the engines' governed switch names it).
inline constexpr std::string_view kLever = "rot_lut_pack";
// One strix-decline/v1 row (process log and startup stream, once per distinct text): a site of a bound matrix keeps
// its incumbent weights. `site` names the family and form, `reason` what the pack evaluation lacks there.
void record_site_decline(std::string_view site, std::string_view reason);

// Launch counters (printed by the Residency at exit and quoted in receipts).
inline std::atomic<std::uint64_t> head_launches{0}, routed_launches{0}, rows_launches{0};
// Full-T prompt steps a layer of the pack ran on the envelope's FP16 tile (strix/moe_rot_lut_prompt_plan.hpp).
inline std::atomic<std::uint64_t> prompt_launches{0};

// Device scratch of one launch on `stream`: A8 codes (32-bit words), A8 scales and FP32 results. Valid until the
// Residency is destroyed; a later, larger request on the same stream never frees a block a queued kernel may read.
struct Workspace {
    std::uint32_t* codes = nullptr;
    float* scales = nullptr;
    float* out = nullptr;
};
[[nodiscard]] Workspace workspace(hipStream_t stream, std::size_t code_words, std::size_t scale_count, std::size_t out_floats);

// Monotonic registry epoch, including unbinds. Zero means exhausted: a graph must refuse it.
// Trusted graph owners exclude concurrent rebinding and retain the actual Residency until graph destruction.
[[nodiscard]] std::uint64_t binding_generation() noexcept;
// Before capture, reserve this stream's worst-case bound dense/routed workspace inside the caller's
// remaining workspace budget. Returns its native allocation extent (zero with no bindings).
// No kernels, synchronization or device-to-host copies. workspace() refuses growth during capture.
[[nodiscard]] std::uint64_t prepare_graph_workspace(hipStream_t stream, unsigned rows,
    unsigned routed_slots, std::uint64_t byte_budget);

// Rows where the caller keeps them. bf16 = true: 16-bit rows holding the high half of the FP32 pattern (the engines'
// activation storage); false: FP32 rows.
struct RowPointers {
    const void* row[kMaxBoundRows];
};
struct OutPointers {
    float* row[kMaxBoundRows];
};
// A8 input stage of `rows` rows of `width` values into codes / scales (the layout of pack_a8).
[[nodiscard]] hipError_t stage_rows(const RowPointers& input, bool bf16, unsigned rows, unsigned width, std::uint32_t* codes,
                                    float* scales, hipStream_t stream);
// rows_valu for 1 .. 4 rows, tile_iu8 for 5 .. 64 where the device has the tensor schedule, otherwise rows_valu in
// groups of four: the same bits in every case. out[input * view.rows + output].
[[nodiscard]] hipError_t integer_rows(const MatrixView& matrix, const std::uint32_t* codes, const float* scales, unsigned inputs,
                                      float* out, hipStream_t stream);
// The complete projection of 1 .. kMaxBoundRows rows: stage, evaluate, and write row r's outputs to output.row[r]
// (directly when the rows are consecutive in memory, through one copy launch otherwise).
[[nodiscard]] hipError_t project_rows(const BoundMatrix& matrix, const RowPointers& input, bool bf16, const OutPointers& output,
                                      unsigned rows, hipStream_t stream);
// Pieces of a projection of any row count: piece `index` holds rows [first, first + count) (count == 0: no such
// piece). Every piece but the last is a full launch of kMaxBoundRows rows.
struct RowPiece {
    std::size_t first = 0;
    unsigned count = 0;
};
[[nodiscard]] constexpr std::size_t row_pieces(std::size_t rows) noexcept { return rows / kMaxBoundRows + (rows % kMaxBoundRows != 0U ? 1U : 0U); }
[[nodiscard]] constexpr RowPiece row_piece(std::size_t rows, std::size_t index) noexcept {
    if (index >= row_pieces(rows)) return {};
    const std::size_t first = index * kMaxBoundRows, left = rows - first;
    return {first, static_cast<unsigned>(left < kMaxBoundRows ? left : kMaxBoundRows)};
}
// project_rows for any row count (a wide cohort, a prompt chunk): the rows in pieces of kMaxBoundRows through the same
// launches, in row order on `stream`. Each row's outputs are the bits of its one-row launch, so the pieces change no
// value; no kernel, scratch class or identity is added (the stream's workspace is that of one full piece). Input is a
// BF16 (16-bit) or FP32 row type. rows == 0 launches nothing.
template <class Input>
[[nodiscard]] hipError_t project_rows_any(const BoundMatrix& matrix, const Input* const* input, float* const* output,
                                          std::size_t rows, hipStream_t stream) {
    static_assert(sizeof(Input) == 2U || sizeof(Input) == 4U);
    for (std::size_t p = 0; p < row_pieces(rows); ++p) {
        const auto piece = row_piece(rows, p);
        RowPointers in{};
        OutPointers out{};
        for (unsigned r = 0; r < piece.count; ++r) {
            in.row[r] = input[piece.first + r];
            out.row[r] = output[piece.first + r];
        }
        if (const auto e = project_rows(matrix, in, sizeof(Input) == 2U, out, piece.count, stream); e != hipSuccess) return e;
    }
    return hipSuccess;
}
static_assert(row_pieces(0U) == 0U && row_pieces(1U) == 1U && row_pieces(64U) == 1U && row_pieces(65U) == 2U &&
              row_pieces(4096U) == 64U && row_piece(65U, 0U).count == 64U && row_piece(65U, 1U).first == 64U &&
              row_piece(65U, 1U).count == 1U && row_piece(65U, 2U).count == 0U && row_piece(128U, 1U).count == 64U);

// Routed experts of one token. routes[slot] selects the expert of each of `slots` slots on the device; an index
// outside the bank reads expert 0 (the family's own route check reports it; nothing is read out of bounds).
//   routed_gate_up: gate and up of every slot from one hidden row; slot s writes gate to slot_base[s * slot_stride ..]
//                   and up to slot_base[s * slot_stride + expert_rows ..] (the [gate | up] slots of the family).
//   routed_down:    down of every slot from its activation row slot_base[s * slot_stride ..], then
//                   accumulation[h] += down[s][h] * route_weights[s] in ascending slot order.
[[nodiscard]] hipError_t routed_gate_up(const BoundMatrix& gate, const BoundMatrix& up, const void* hidden, bool bf16,
                                        const std::uint32_t* routes, unsigned slots, float* slot_base, std::size_t slot_stride,
                                        hipStream_t stream);
//   routed_gate_up_activation: routed_gate_up and the family's activation (g / (1 + expf(-g))) * u in one launch after
//                   the input stage: slot s holds the activation where routed_gate_up writes the gate and the up value
//                   after it, the bytes routed_gate_up followed by the family's activation kernel leave. `status` is the
//                   step's route status (null: always valid); while it is non-zero the gate stays as routed_gate_up
//                   wrote it, as the separate activation leaves it.
[[nodiscard]] hipError_t routed_gate_up_activation(const BoundMatrix& gate, const BoundMatrix& up, const void* hidden, bool bf16,
                                                   const std::uint32_t* routes, unsigned slots, float* slot_base,
                                                   std::size_t slot_stride, const std::uint32_t* status, hipStream_t stream);
[[nodiscard]] hipError_t routed_down(const BoundMatrix& down, const float* slot_base, std::size_t slot_stride,
                                     const std::uint32_t* routes, const float* route_weights, unsigned slots,
                                     float* accumulation, hipStream_t stream);

// What a Residency uploads for one plan entry: the device address of the tensor it replaces and the checked pack
// matrices of its experts in expert order (one for a plain matrix).
struct BindTarget {
    const void* original = nullptr;
    weight::rot_lut::Site site = weight::rot_lut::Site::dense;
    std::vector<weight::rot_lut::PackMatrix> experts;
};

// The resident copies of a pack and their registrations. Destroying it waits for the device, unregisters every
// matrix and frees the copies and the workspaces.
class Residency {
public:
    struct Copy {
        const void* original = nullptr;
        void* device = nullptr;
        std::uint64_t bytes = 0;
    };
    Residency() = default;
    Residency(const Residency&) = delete;
    Residency& operator=(const Residency&) = delete;
    ~Residency();

    // Uploads and registers every target. Throws std::invalid_argument for a target the launch contract does not
    // admit (mixed widths or shapes inside a bank, an address registered twice) and std::runtime_error on a HIP failure.
    [[nodiscard]] static std::shared_ptr<const Residency> load(std::span<const BindTarget> targets, std::string tag);
    // The two halves of load, for an owner that makes the pack resident before the tensors it replaces have their
    // device addresses (strix/hip_rot_lut_manifest_binding.hpp: the pack before the model's registration).
    //   upload: the device copies of every target (BindTarget::original is not read); nothing is registered, no
    //           launcher sees them, copies()[i].original is null.
    //   bind:   registers copy i under originals[i], in target order. Throws std::invalid_argument when the count
    //           differs, an address is null or already bound, or the object was bound before.
    [[nodiscard]] static std::shared_ptr<Residency> upload(std::span<const BindTarget> targets, std::string tag);
    //   upload, one target at a time: target(i) is asked for once copy i - 1 is on the device and done(i) runs once
    //           copy i is (the host bytes of target i are not read after it; `done` may be empty). An owner that
    //           reads its pack from a file maps, copies and releases one matrix at a time this way, so the host
    //           never holds the pages of the whole pack beside its device copies. Same copies in the same order.
    [[nodiscard]] static std::shared_ptr<Residency> upload(std::size_t count, const std::function<BindTarget(std::size_t)>& target,
                                                           const std::function<void(std::size_t)>& done, std::string tag);
    void bind(std::span<const void* const> originals);

    [[nodiscard]] const std::vector<Copy>& copies() const noexcept { return copies_; }
    [[nodiscard]] std::uint64_t device_bytes() const noexcept { return bytes_; }
    [[nodiscard]] const std::string& tag() const noexcept { return tag_; }
    // "head":N,"routed":N,"rows":N,"prompt":N launches so far (JSON members, no braces).
    [[nodiscard]] static std::string launch_counts_json();

private:
    void append(const BindTarget& target);  // the device copy of one target (upload)
    std::vector<Copy> copies_;
    std::vector<std::shared_ptr<const BoundMatrix>> uploaded_;  // copy i between upload and bind
    std::uint64_t bytes_ = 0;
    std::string tag_;
};

}  // namespace strix::hip_rot_lut
