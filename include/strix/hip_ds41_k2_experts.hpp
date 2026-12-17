#pragma once

// HIP side of the deepseek41 trellis routed experts (ds41_k2_experts.hpp: K2, K1 and per-(expert, matrix) K2+K1
// mixes): device copy of a layer and the decode of (row, slot) entries on the shared trellis MoE family
// (src/moe_core/split_trellis_kernels.hpp over exl3_trellis.hpp expert_split_rows). A uniform layer runs the Bits = K
// instantiation (K2: the incumbent kernels); a mixed layer the descriptor form (kMixedBits).
//
// One entry = one (row, slot): expert ids[row * top_k + slot] (global id) with weight weights[...]. Steps, all on `stream`:
//   gate/up  per entry, matrix and gate split: the split's 128-blocks of x transformed with the matrix's suh into LDS,
//            one wave per 16-column tile column -> gu_part (one partial per split);
//   finish   per entry and 128-block of the rank's I range: ((0 + p_0) + p_1) + ... in ascending split order, H32, x svh,
//            ds41::swiglu_clamped(gate, up, limit), x down suh, RN32 then RN16, H32 -> h (F16, the down input);
//   down     per entry and down split of the rank (SplitPlan): the split's h channels into LDS -> down_part;
//   combine  (enqueue_k2_down_finish) per row and 128-block of H: per slot ((0 + p_0) + ...) over ALL down splits (a TP
//            caller first places the peer rank's partials in the same array), H32, x svh, then
//            y = ((w_0 y_0 + w_1 y_1) + ...) in slot order (FP32, no contraction).
// Bit-changing (lever decode_k2_experts, identities ds41-expert-k2-v1 / -k1-v1 / -k21-v1); never on the default path.

#include "strix/ds41_k2_experts.hpp"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace strix::ds41::k2 {

struct DeviceLayer {
    std::uint32_t layer = 0, expert_first = 0, expert_count = 0;
    std::uint32_t hidden = 0, inter = 0, local = 0;  // H, the expert's I, the rank's I range
    std::uint32_t bits = 0;        // K of every matrix (1 or 2), 0: mixed (desc)
    SplitPlan plan{};
    std::uint64_t tile_bytes = 0;  // per expert and matrix of a uniform layer (0 when mixed)
    void* memory = nullptr;        // one allocation: gate | up | down | gate_suh | up_suh | down_suh | gate_svh | up_svh | down_svh | desc
    std::uint64_t bytes = 0;       // of `memory`
    const std::uint32_t *gate = nullptr, *up = nullptr, *down = nullptr;
    const std::uint16_t *gate_suh = nullptr, *up_suh = nullptr, *down_suh = nullptr;
    const std::uint16_t *gate_svh = nullptr, *up_svh = nullptr, *down_svh = nullptr;
    const std::uint64_t* desc = nullptr;  // [expert_count * 3] make_desc words (every layer; read by the mixed form only)
};

// Uploads the image (one hipMalloc, one copy per part straight from the image's vectors); free_layer releases it.
[[nodiscard]] DeviceLayer upload_layer(const LayerImage& image);
// Plans the layer from the pack headers, allocates its device image and streams every (expert, matrix) tensor into it
// (one tensor's bytes in host memory at a time; no layer-sized host copy).
[[nodiscard]] DeviceLayer upload_layer(Pack& pack, std::uint32_t layer, const RankSlice& s, std::uint32_t first = 0,
                                       std::uint32_t count = 0);
void free_layer(DeviceLayer& layer) noexcept;

struct DecodeView {
    const DeviceLayer* layer = nullptr;
    std::uint32_t rows = 0, top_k = 0;
    float swiglu_limit = 10.0F;
    const float* x = nullptr;             // [rows][H], original basis
    const std::int32_t* ids = nullptr;    // [rows][top_k], global expert ids inside [expert_first, expert_first + count)
    const float* weights = nullptr;       // [rows][top_k]
    float* gu_part = nullptr;             // scratch [entries][2][gate_splits][local]
    _Float16* h = nullptr;                // scratch [entries][local]
    float* down_part = nullptr;           // [entries][down_splits][H]; this rank writes splits [down_first, down_end)
    float* y = nullptr;                   // [rows][H] (enqueue_k2_down_finish)
};

// Scratch elements of a view (floats / halves).
[[nodiscard]] std::size_t gu_part_floats(const DeviceLayer& layer, std::uint32_t entries) noexcept;
[[nodiscard]] std::size_t down_part_floats(const DeviceLayer& layer, std::uint32_t entries) noexcept;

// gate/up + finish + this rank's down splits.
void enqueue_k2_experts(const DecodeView& view, void* stream);
// Sum of all down splits, output transform and the weighted combine into y.
void enqueue_k2_down_finish(const DecodeView& view, void* stream);

// Rows per chunk of one expert's entries in the routed (engine) form.
inline constexpr std::uint32_t kRowChunk = 8;

// Routed form for the engines: raw[row * top_k + slot][H] = the unweighted output of expert ids[row * top_k + slot] on
// x[row] (the same per-entry bits as enqueue_k2_experts + the down finish, before the router weight); the entries of one
// expert share the weight stream in chunks of up to kRowChunk rows. Scratch: routed_workspace_bytes(layer, entries).
struct RoutedView {
    const DeviceLayer* layer = nullptr;
    std::uint32_t rows = 0, top_k = 0;
    float swiglu_limit = 10.0F;
    const float* x = nullptr;              // [rows][H] F32, the layer's normed MoE input
    const std::uint32_t* ids = nullptr;    // [rows][top_k], global ids of this rank's experts
    float* raw = nullptr;                  // [rows * top_k][H]
    void* workspace = nullptr;
    std::size_t workspace_bytes = 0;
    // An expert-parallel rank: `ids` are global over every rank's experts; only this layer's experts
    // [expert_first, expert_first + expert_count) are run and their raw slots written (the others stay untouched).
    bool shard = false;
};
[[nodiscard]] std::size_t routed_workspace_bytes(const DeviceLayer& layer, std::uint32_t entries, bool shard = false) noexcept;
void enqueue_routed(const RoutedView& view, void* stream);

// The routed-expert bank of an engine (BatchForward, DevicePrefill): one DeviceLayer per bound layer, streamed from a
// pack at load, and its routed workspace. One node (ranks 1: every expert) or one rank of two expert-parallel ranks
// (ranks 2: whole experts [expert_first, expert_end), the engine's uniform rank range; the router's global ids are
// filtered on the device and the engine's half-sum exchange adds the two ranks' slots). Each expert's raw output has the
// bits of one node. The expert-TP rank slice (intermediate split) is not bound here.
class Experts {
public:
    struct Options {
        std::filesystem::path pack;          // STRIX_DS41_K2_PACK
        std::uint32_t first_layer = 0, layers = 0;  // bind [first_layer, layers)
        Geometry geometry{5120, 2304, 384, 0};      // bits 0: K1, K2 or a per-matrix mix
        std::uint32_t top_k = 6;
        std::uint32_t max_rows = 64;               // rows per routed pass (the workspace; more rows run in passes)
        bool verbose = true;
        std::uint32_t ranks = 1;                    // 1: one node, 2: expert-parallel rank
        std::uint32_t expert_first = 0, expert_end = 0;  // this rank's experts; expert_end 0 = to the last expert
    };
    Experts() = default;
    ~Experts();
    Experts(Experts&&) noexcept;
    Experts& operator=(Experts&&) noexcept;
    Experts(const Experts&) = delete;
    Experts& operator=(const Experts&) = delete;

    void load(const Options& options);
    // The same device layers with a workspace of its own (a second engine of the process: DevicePrefill next to
    // BatchForward); `max_rows` rows per pass.
    [[nodiscard]] Experts share(std::uint32_t max_rows) const;
    // The prefill share: `rows` rows per pass, halved (to at least 64) while the workspace plus `slot_bytes_per_row` per
    // row exceeds `budget`; 64 rows are taken even over the budget (with a warning on stderr). `wmma` (single-node gfx11
    // only, FAST k21-wmma-f16-v2): passes of at least 16 rows run the FP16 WMMA prompt form of the shared trellis family
    // (split_trellis_kernels.hpp wmma_prefill: full-K sums, no split partials), shorter passes the scalar routed form.
    [[nodiscard]] Experts share_prefill(std::uint32_t rows, std::uint64_t budget, std::uint64_t slot_bytes_per_row, bool wmma = false) const;
    // Bytes share_prefill(rows, ..., slot_bytes_per_row, wmma) needs at `rows` rows per pass (admission accounting).
    [[nodiscard]] std::uint64_t prefill_share_bytes(std::uint32_t rows, std::uint64_t slot_bytes_per_row, bool wmma = false) const;
    void release() noexcept;

    [[nodiscard]] bool active() const noexcept { return banks_ != nullptr; }
    [[nodiscard]] bool replaces(std::uint32_t layer) const noexcept;
    [[nodiscard]] bool covers_layers(std::uint32_t first, std::uint32_t end) const noexcept;
    [[nodiscard]] std::uint64_t device_bytes() const noexcept;     // the layers' images
    [[nodiscard]] bool shard() const noexcept;                     // an expert-parallel rank's bank (Options::ranks 2)
    [[nodiscard]] std::uint64_t workspace_bytes() const noexcept { return workspace_bytes_; }
    [[nodiscard]] std::uint32_t max_rows() const noexcept { return max_rows_; }
    [[nodiscard]] std::uint32_t layer_bits(std::uint32_t layer) const noexcept;  // K, 0 mixed (replaces(layer) only)
    // ":k2" / ":k1" / ":k21" over the bound layers' forms, empty when inactive; identity(): the step identity.
    [[nodiscard]] std::string identity_suffix() const;
    [[nodiscard]] std::string identity() const;
    // raw[row * top_k + slot][H] for `rows` rows (any count: passes of max_rows), on `stream`.
    void enqueue(std::uint32_t layer, const float* x, const std::uint32_t* ids, float* raw, std::uint32_t rows, float swiglu_limit,
                 void* stream) const;

private:
    bool wmma_ = false;
    struct Banks;
    std::shared_ptr<Banks> banks_;
    void* workspace_ = nullptr;
    std::size_t workspace_bytes_ = 0;
    std::uint32_t max_rows_ = 0, top_k_ = 0;
};

// The checked expert range [first, end) of Experts::Options (throws on a range that is not every expert at ranks 1, or
// is every expert / empty / past the pack at ranks 2).
[[nodiscard]] std::pair<std::uint32_t, std::uint32_t> expert_range(const Experts::Options& options);

}  // namespace strix::ds41::k2
