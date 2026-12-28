#pragma once
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include "strix/onfly_i4.hpp"

// Q6P32 dense weights (6.5 bits per weight) that stand in for Q8_0 tensors.
//
// A Q6P32 tensor of R rows (outputs) and K columns (inputs, K % 32 == 0) stores
// blocks of 32 weights w = d * q with q in [-32, 31] and d an f16. Rows are
// K/32 * 26 bytes, row-major. Inside a row, chunk c (weights 256c.., n =
// min(256, K - 256c) of them) starts at byte 208c and holds, with c_e = q_e + 32:
//   qs  n/2 bytes   block b at 16b:  byte 4k+i = lo4(c[8k+i]) | lo4(c[8k+4+i]) << 4
//   qh  n/4 bytes   block b at 8b:   byte 4j+i = sum_f hi2(c[16j+4f+i]) << 2f
//   d   n/16 bytes  block b at 2b:   the f16 scale
// (e indexes the weights of the block). A wave reading 256 weights of a row
// touches one contiguous 208-byte range.
//
// Every Q6P32 block is also an exact Q8_0 block (same d, codes q), so a model
// whose Q8_0 tensors hold Q6P32 values (the "emulated" checkpoint) is computed
// bit-identically by the Q8_0 kernels and by the Q6P32 kernels.
//
// The registry maps the device address of such a Q8_0 tensor to its Q6P32 copy
// (or of an F32 tensor to its BF16 copy). Launchers that have a Q6P32 kernel look
// their Q8_0 weights up here and fall back to the Q8_0 kernel when the address is
// not registered or STRIX_Q6P=0.

#include <atomic>
#include <cstdint>

namespace strix::q6p {

enum class Kind : std::uint8_t { q6p32, bf16, q6p32_tiled };

struct Tensor {
    const unsigned char* base = nullptr;  // device address of the image named by kind
    std::uint32_t rows = 0, cols = 0;
    Kind kind = Kind::q6p32;
    // Load-time requantised copy (FAST decode, core/q6p_onfly.hpp) whose values differ from the Q8_0 original: hidden
    // from find()/registered() inside an iu4::SuspendScope (the exact MTP golden replay), like the onfly INT4 copies.
    bool lossy = false;
    // Opt in to using this image in all decode windows of at most eight rows, including VOPD.
    bool replace_decode_windows = false;
};

constexpr std::uint64_t q6p32_bytes(std::uint64_t rows, std::uint64_t cols) noexcept { return rows * (cols / 32U) * 26U; }

struct BlockOffsets {
    std::uint64_t qs, qh, d;
};

#if defined(__HIPCC__) || defined(__CUDACC__)
#define STRIX_Q6P_HD __host__ __device__
#else
#define STRIX_Q6P_HD
#endif

// Byte offsets inside a row, including the shorter final chunk.
STRIX_Q6P_HD constexpr BlockOffsets block_offsets(std::uint64_t cols, std::uint64_t block) noexcept {
    const auto chunk = block / 8U, in = block % 8U;
    const auto remaining = cols - 256U * chunk;
    const auto n = remaining < 256U ? remaining : 256U;
    const auto base = 208U * chunk;
    return {base + 16U * in, base + n / 2U + 8U * in, base + n / 2U + n / 4U + 2U * in};
}

// One K16 fragment has two little-endian low-nibble words and one high-bit word.
STRIX_Q6P_HD constexpr int tile_code(std::uint32_t low, std::uint32_t high, unsigned element) noexcept {
    const auto lo = (low >> (8U * (element % 4U) + 4U * ((element / 4U) % 2U))) & 15U;
    const auto hi = (high >> (8U * (element % 4U) + 2U * (element / 4U))) & 3U;
    return static_cast<int>(lo | (hi << 4U)) - 32;
}

#undef STRIX_Q6P_HD

// Registers or replaces one copy; its addresses must stay valid until clear().
void register_tensor(const void* original_address, const Tensor& tensor);
// Retire only this owner's copy, preserving later replacements/other owners.
void unregister_tensor(const void* original_address, const unsigned char* copy_address) noexcept;
void clear() noexcept;
// Registered copy of the tensor that starts at this device address, or nullptr
// (always nullptr when STRIX_Q6P=0).
const Tensor* find(const void* original_address) noexcept;
// Registered Q6P32 copy matching either a full tensor or a row-aligned contiguous row slice
// [row0, row0 + rows) inside a registered Q8_0 -> Q6P32 tensor (for tensor-parallel row shares).
std::optional<Tensor> find_q6p32_slice(const void* address, std::uint32_t rows, std::uint32_t cols,
                                       bool count_hit = true) noexcept;
// Whether find() would return a copy, without counting a hit (launch eligibility checks).
bool registered(const void* original_address) noexcept;
// Whether every tensor has an admitted lossy decode-window replacement, without counting a hit.
bool decode_window_copies(const void* const* original_addresses, unsigned count) noexcept;
// STRIX_Q6P=0 keeps every launcher on its original kernel (A/B on one checkpoint).
bool kernels_enabled() noexcept;
std::uint64_t registered_count() noexcept;
// Registered copies of Q8_0 tensors (Q6P32 kinds), the ones a Q8 row form reads instead of its original. BF16 copies
// replace F32 originals (the router) and are never looked up by a Q8 form.
std::uint64_t q8_copy_count() noexcept;
// Successful find() calls since start (diagnostics and fixtures).
std::uint64_t hits() noexcept;

// Content identity (32 bytes) of an emulated checkpoint whose dense Q6P32 pack was built
// from the admitted original: checks that admit the original also admit it.
void admit_derived_content(const unsigned char (&identity)[32]) noexcept;
bool derived_content_admitted(const unsigned char* identity) noexcept;

// Host conversions between a Q8_0 tensor (rows x cols, 34-byte blocks) and its Q6P32
// form (q6p32_bytes(rows, cols) bytes). to_q6p32 fails when a code lies outside [-32, 31].
bool to_q6p32(const unsigned char* q8, std::uint64_t rows, std::uint64_t cols, unsigned char* out);
void to_q8_0(const unsigned char* q6, std::uint64_t rows, std::uint64_t cols, unsigned char* out);

// Lossy 6-bit copy of a full-range Q8_0 tensor (FAST / TURBO decode copies; gated per model): writes the Q6P32 form
// (q6p32_bytes(rows, cols) bytes) of a Q8_0 tensor whose codes lie in [-32, 31]. A block whose codes already fit keeps
// its scale and codes (exact); any other block takes, among the FP16 scales d * amax / k for k in requant_steps, the one
// with the least squared error over the block's values d * q (codes round-half-away of d * q / d', clamped to [-32, 31];
// first candidate wins ties). Same bytes on every host and thread count. threads = 0: hardware concurrency, at most 16.
inline constexpr double requant_steps[] = {32.0, 31.5, 31.0, 30.0, 29.0};
struct RequantStats {
    std::uint64_t blocks = 0, exact_blocks = 0;
    double error = 0.0, energy = 0.0;  // sum of (d q - d' q')^2 and of (d q)^2 over every weight
};
RequantStats requantize_q8_0_q6p32(const unsigned char* q8, std::uint64_t rows, std::uint64_t cols, unsigned char* out,
                                   unsigned threads = 0U);

// Direct BF16 conversion for proposal weights. Shares the Q8_0 requantizer's
// per-block scale search. Returns false for invalid geometry or nonfinite weights.
[[nodiscard]] bool quantize_bf16_q6p32(std::span<const std::uint16_t> bf16, std::size_t rows, std::size_t cols,
                                       std::span<unsigned char> out, unsigned threads = 0U);

// Calibrated form of the same copy: the shared calibrated row coder (strix/weight/host_lowbit_gptq.hpp
// encode_rows_with) on the Q6P32 grid. The source values d * q are coded in ascending column order with GPTQ error
// feedback through factor (U with H^-1 = U^T U, from lowbit::gptq::inverse_factor of the second moments of the matrix's
// INPUT rows, cols x cols), so the copy minimises the output error over the calibration rows instead of the weight
// error. A 32-block's FP16 scale is chosen when its first column is reached, from the error-updated values, among
// amax / k for k in requant_steps, by the squared error weighted by importance (the H diagonal, cols entries; null =
// unweighted); codes round-half-away, clamped to [-32, 31]. No block is kept exact. dead (cols flags from
// inverse_factor) columns code as zero. stats are over the source values. Same bytes for every thread count.
// Damping for the factor (lowbit::gptq::inverse_factor damp, times the mean diagonal): 0.01 when the moments hold at least
// 2 rows per input column, else 0.3 (rank-deficient H). Evidence (hy4_strata 12-01, CPU proxy on Hy4 attention, 2048 fit
// rows for width 3072, 768 held-out rows): damp 0.01 left the layer-39 copies of attn_gate / attn_q_a / attn_kv_a_mqa
// WORSE than the uncalibrated rule (+8 / +20 / +22 % output error); 0.3 gave attn_gate -45 % (L39) and -54 % (L30).
[[nodiscard]] constexpr double calibrated_damp(std::uint64_t rows, std::uint64_t width) noexcept {
    return rows >= 2U * width ? 0.01 : 0.3;
}
struct Q6P32Calibration {
    const float* factor = nullptr;       // required: cols x cols U
    const std::uint8_t* dead = nullptr;  // optional: cols flags
    const float* importance = nullptr;   // optional: cols weights
};
RequantStats requantize_q8_0_q6p32(const unsigned char* q8, std::uint64_t rows, std::uint64_t cols, unsigned char* out,
                                   const Q6P32Calibration& calibration, unsigned threads = 0U);

// TURBO+ onfly INT4 g64 copies (core/iu4_onfly.hpp) of Q8_0 dense tensors, kept beside the Q6P32 map so a tensor can
// hold both (a Q6P32 copy still serves the sites that are not INT4-eligible). base = packed nibbles
// (packed_bytes(padded rows, cols)), FP16 scales follow at base + packed_bytes; rows = real outputs.
namespace iu4 {
// tiled_h256: the tiled layout of W R^T (contract iu4r-h256-v1, core/iu4r.hpp): only a rows launch that rotates its input
// reads it (find_rows); every other consumer asks for tiled / q4_g64 and never sees a rotated copy.
enum class Layout : std::uint8_t { tiled, q4_g64, tiled_h256, q4_g64_h256 };
// Layouts the W4A16 rows kernel reads (tiled_count counts both).
constexpr bool rows_layout(Layout layout) noexcept { return layout == Layout::tiled || layout == Layout::tiled_h256; }
struct Tensor {
    const unsigned char* base = nullptr;
    std::uint32_t rows = 0, cols = 0;
    // Must own base; its final deleter must wait for submitted GPU work before freeing.
    std::shared_ptr<const void> backing;
    Layout layout = Layout::tiled;
    bool count_decode_dispatch = false;
    // Also serve the one-row plain decode step (q6p::single_row_copy), not only the decode windows.
    bool single_row = false;
    std::uint32_t experts = 1U;
};
void register_tensor(const void* original_address, const Tensor& tensor);
void unregister_tensor(const void* original_address, const unsigned char* copy_address) noexcept;
// Immutable metadata and backing lease, valid across retirement/replacement.
std::shared_ptr<const Tensor> find(const void* original_address, Layout layout = Layout::tiled) noexcept;
// Row-major copies serve the compatible decode reductions. Suspended and calibration runs read their reference.
std::shared_ptr<const Tensor> find_q4_g64(const void* original_address, std::uint32_t rows, std::uint32_t cols) noexcept;
std::shared_ptr<const Tensor> find_q4_g64_h256(const void* original_address, std::uint32_t rows, std::uint32_t cols,
    std::uint32_t experts = 1U) noexcept;
// The copy the rows kernel reads (tiled or tiled_h256); the caller rotates its input when the layout is tiled_h256.
std::shared_ptr<const Tensor> find_rows(const void* original_address) noexcept;
// A captured rows copy (tiled or tiled_h256) is still the one registered for its original: graph replays that baked a
// rows launch (GDN islands) check this before each replay, so a rotated copy replays like a plain one.
bool rows_copy_current(const void* original_address, const unsigned char* copy_base) noexcept;
// Registered copies (lock-free; launchers skip the lookup when zero) and successful find() calls.
std::uint64_t count() noexcept;
std::uint64_t tiled_count() noexcept;
std::uint64_t hits() noexcept;
// Calibration tap (diagnostic; the loader opens it from STRIX_IU4_TAP_DIR before any launch): every registered copy
// gets a name and an id; while the tap is open the IU4 row sites do not dispatch INT4 (the run computes with the
// reference Q8_0 weights) and append the FP32 input rows of every launch whose segments all have copies to
// DIR/in-<first segment id>.f32. DIR/index.tsv: "id name outputs inputs"; DIR/sites.tsv: "first_id segment_ids..."
// once per input. The rows feed the shared calibration statistics (strix/weight/calib_moments.hpp).
inline constexpr std::uint32_t kNoTap = 0xFFFFFFFFU;
void tap_open(const std::string& dir);
[[nodiscard]] bool tap_active() noexcept;
std::uint32_t tap_name(const void* original_address, std::string_view name, std::uint32_t outputs, std::uint32_t inputs);
[[nodiscard]] std::uint32_t tap_id(const void* original_address) noexcept;
void tap_append(std::span<const std::uint32_t> segment_ids, std::uint32_t width, const float* rows, std::uint32_t count);
// Tap ids of one launch of `count` segments, in segment order: only segments with a named copy and Q8_0 rows
// (types[m] == 0). A Q8_0 segment without a copy that shares the launch input (the GDN beta / alpha rows beside the
// copied qkv / z rows) is left out, so the copied tensors still receive their input rows. Returns how many ids were
// written (0 = nothing to record).
unsigned tap_site_ids(const unsigned char* const* weights, const std::uint32_t* types, unsigned count,
                      std::uint32_t* ids) noexcept;
// The independent MTP golden replay validates the EXACT arithmetic: onfly INT4 dispatch is suspended on the calling thread
// while it runs (the INT4 copies are lossy by design and are never compared with the exact golden).
inline std::atomic<std::uint64_t> launches{0};  // INT4 kernel launches issued (printed at exit by the owner)
inline std::atomic<std::uint64_t> decode_dense_launches{0}, decode_head_launches{0}, decode_hc_launches{0};
inline std::atomic<std::uint64_t> h256_a8_head_launches{0}, h256_a8_expert_launches{0};
inline thread_local int suspend_depth = 0;
[[nodiscard]] inline bool suspended() noexcept { return suspend_depth != 0; }
struct SuspendScope {
    SuspendScope() noexcept { ++suspend_depth; }
    ~SuspendScope() { --suspend_depth; }
    SuspendScope(const SuspendScope&) = delete;
    SuspendScope& operator=(const SuspendScope&) = delete;
};
}  // namespace iu4

// One-row copy detour of the plain decode step (GDN, QSA and shared-expert one-row projections): true when the
// launcher must run the one-row q8_rows Site instead of its incumbent Q8_0 wave kernel because a registered copy
// replaces these weights: a Q6P32 copy of exactly outputs x width, or an IU4 copy registered with single_row whose
// shape and K / 64 plan the W4A16 row launch takes (not suspended, no calibration tap). With the canonical reduction
// the one-row bits equal the window bits. Without such a copy the incumbent kernel runs unchanged.
bool single_row_copy(const void* original_address, std::uint32_t width, std::uint32_t outputs) noexcept;
// A second owner of single-row replacements (a bound rot-lut pack, strix/hip_rot_lut_binding.hpp) answers through this
// predicate: single_row_copy is also true when it is. Unset (the default) leaves single_row_copy as it was.
using SingleRowBinding = bool (*)(const void* original_address, std::uint32_t width, std::uint32_t outputs) noexcept;
void set_single_row_binding(SingleRowBinding binding) noexcept;
// The IU4 half of single_row_copy: a registered single-row IU4 copy only (never a Q6P32 copy). Graph emitters that name
// every captured kernel (GDN islands) take only this detour, through the q8_rows INT4 launch observer.
bool iu4_single_row_copy(const void* original_address, std::uint32_t width, std::uint32_t outputs) noexcept;

}  // namespace strix::q6p
