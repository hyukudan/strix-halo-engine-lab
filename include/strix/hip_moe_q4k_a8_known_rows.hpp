#pragma once
#include "strix/hip_moe_q4k_a8_probe.hpp"
#include "strix/q51_known_rows.hpp"
#include "strix/moe_route_prune.hpp"
#include "strix/moe_prompt_pass_plan.hpp"
#include "strix/moe_routed_merge.hpp"
#include <array>
#include <functional>
#include <span>
#include <stdexcept>

namespace strix::moe_core::grouped_iu4_g64 { struct LayerImage; }
namespace strix::moe_q4k_a8::known_rows {
// Rows of one window union: verify windows of 2/4/8 rows, cohort unions of several sessions' windows
// (16 or 32 rows; down batches of at most 8 assignments, or opt-in 16 at R16). The kernels take these
// per-row tables by value.
inline constexpr unsigned max_union_rows = 32U, max_assignments = max_union_rows * max_top_k;
// Wide cohort unions (33..128 rows): the same kernels and batches (the expert weights still stream once
// for every row of the union), the per-row tables as pointer columns in the union workspace
// (q51_known_rows::ScratchLayout::tables, `rows` entries per column).
inline constexpr unsigned max_cohort_union_rows = q51_known_rows::decode_max_rows,
    max_cohort_assignments = max_cohort_union_rows * max_top_k;
// Workspace table columns: the window prologue and gate/up/down rows [0, 16), the routed rows launcher [16, 32).
enum RowTableColumn : unsigned {
    column_input = 0U, column_routes, column_route_weights, column_codes, column_deltas, column_sums, column_status,
    column_clear, column_output, column_down_codes, column_down_deltas, column_down_sums, column_rawdots,
    column_launcher = 16U,
};
static_assert(column_rawdots < column_launcher && column_launcher < q51_known_rows::row_table_columns);
// Copies a host row table into the union workspace's table region on the stream through retained pinned staging
// (stream ordered; a staging slot is reused only after its copy completed). Eager streams only.
void upload_row_table(std::uintptr_t device, const void* host, std::size_t bytes, hipStream_t);
// Sorted sweeps over nonempty ranges (the row views of a 128-row union): whether any range of a overlaps any range
// of b, and whether any two ranges of a overlap.
[[nodiscard]] bool ranges_overlap(std::span<const DeviceBytes> a, std::span<const DeviceBytes> b);
[[nodiscard]] bool ranges_alias(std::span<const DeviceBytes> a);
inline constexpr std::string_view organization_identity =
    "a8-csr-gate-up-v1:shared-packed-weights:independent-row-pair4";
// Source-declared staging arrays only; compiled LDS/register/private usage
// remains a compiler qualification result. Geometry is bounded before products.
[[nodiscard]] inline std::uint64_t staged_activation_bytes(std::uint32_t rows) {
    if(rows<2U||rows>max_union_rows)throw std::invalid_argument("A8 CSR staging requires 2..32 rows");
    return static_cast<std::uint64_t>(rows)*(max_hidden+2ULL*(max_hidden/32U)*sizeof(std::uint32_t));
}
// Per-row Bindings retain the exact R1 views and numerical contract. Quantize
// each row once before this entry. CSR must be the complete stable (row,slot)
// grouping in q51_known_rows::Workspace; repeated row/expert slots are distinct.
// Validates metadata only, never reads host payloads or changes device bytes.
void preflight(const Request&, std::span<const Bindings>,
    const q51_known_rows::Workspace&, hipStream_t);
// One bounded device CSR admission, then packed gate/up loads shared across
// each assignment tile (at most eight rows). Both output chains retain the incumbent FP order.
// No quantization, clear, allocation, synchronization, SiLU or publication.
// Every owner/descriptor and the explicit eager stream remain retained and
// exclusively leased until quiescence, including after any enqueue exception.
void enqueue(const Request&, std::span<const Bindings>,
    const q51_known_rows::Workspace&, hipStream_t);
// Device tables of the window prologue (probe TU, shares the quantizer body).
struct CsrRows { unsigned *summary{}, *offsets{}, *touched{}, *rows{}, *slots{}, *experts{}, *begins{}; };
struct PrologueRows {
    const void* input[max_union_rows]{}; const unsigned* routes[max_union_rows]{}; const float* route_weights[max_union_rows]{};
    signed char* codes[max_union_rows]{}; float* deltas[max_union_rows]{}; int* sums[max_union_rows]{}; unsigned* status[max_union_rows]{}; float* clear[max_union_rows]{};
    CsrRows csr;
};
// The same views of a wide cohort union (33..max_cohort_union_rows rows): device columns of row pointers.
struct PrologueRowsTable {
    const void* const* input{}; const unsigned* const* routes{}; const float* const* route_weights{};
    signed char* const* codes{}; float* const* deltas{}; int* const* sums{}; unsigned* const* status{}; float* const* clear{};
    CsrRows csr;
};
// One CTA per row zeroes clear[r][0..clear_words) and status, validates routes
// and weights and quantizes (the bytes of the per-row clear/validate/quantize
// sequence). A concurrent CTA builds the stable CSR from the routes alone; on
// an invalid route it writes the fail-closed summary instead. Quantizer
// failures are only in row status: consumers must check status as well.
// active (0 = rows): only the first active rows enter the expert union (CSR); the rest are still cleared,
// route-checked and quantized.
void enqueue_prologue(const Request&, const PrologueRows&, unsigned rows, unsigned clear_words, hipStream_t,
    unsigned active = 0, unsigned batch_cap = 8, bool packed_batches = false);
// The same prologue over a wide cohort union's device tables (rows up to max_cohort_union_rows).
void enqueue_prologue(const Request&, const PrologueRowsTable&, unsigned rows, unsigned clear_words, hipStream_t, unsigned active = 0, unsigned batch_cap = 8);
// Window-owned rows: route weights and the per-row FP32 region zeroed by the
// prologue. down_type 7/8 selects the A8 profile (Q5_1/Q8_0 A8G32 down) and
// then needs each row's serial down image (codes/deltas/sums) and raw slot dots.
struct WindowRows {
    std::array<DeviceBytes, max_cohort_union_rows> route_weights{}, clear{};
    std::uint32_t down_type = 0;
    DeviceBytes down_weights{};
    std::array<DeviceBytes, max_cohort_union_rows> down_codes{}, down_deltas{}, down_sums{}, rawdots{};
    // Optional ordered view of a subset of the just-built union. The caller
    // owns both the alternative table and the matching down and merge steps.
    std::function<CsrRows(const CsrRows&)> local_batches;
    bool single_read = false; // Narrow Q4_K gate/up with the float Q5_1 down consumer.
    bool singleton_direct = false; // single_read only: one-assignment batches read their row directly (same bits).
};
// Complete window producer: one prologue launch (rows plus the device CSR
// build into the workspace: complete stable (row,slot) grouping, so no
// separate admission), then shared gate/up with the finite scans and SiLU
// fused per element. Leaves each row's slot workspace exactly as quantize/
// project/scan/SiLU/scan would on success; any failure sets the same local
// status bits. After an early (route/quantizer) failure the caller restores
// the fail-closed summary (touched, batches, histograms zero). A8 profile
// (down_type 7/8, Q4_K or Q5_K gate/up): projection plus the serial down
// activation quantizer, then the shared integer down writes each row's raw
// slot dots exactly as down_activation_quantize/down_rawdots would; the
// caller merges and commits.
// active (0 = every row): the expert union covers the first active rows only.
void enqueue_window(const Request&, std::span<const Bindings>,
    const q51_known_rows::Workspace&, const WindowRows&, hipStream_t, unsigned active = 0);

// Known-prompt prefill over T rows (multiple of 8, A8 profile only). Every per-row
// view is row 0 plus r times its own byte stride (the prefill arena stripes rows).
template <class T> struct StridedRows { T* base{}; std::uint64_t stride{}; };
struct PrefillRows {
    StridedRows<const void> input; StridedRows<const unsigned> routes; StridedRows<const float> route_weights;
    StridedRows<signed char> codes; StridedRows<float> deltas; StridedRows<int> sums; StridedRows<unsigned> status;
    StridedRows<float> output, clear;
    StridedRows<signed char> down_codes; StridedRows<float> down_deltas; StridedRows<int> down_sums;
    StridedRows<float> rawdots;
    CsrRows csr; // q51_known_rows::scratch_layout(T, experts, top_k, true) in an exclusive allocation
    bool route_bf16 = false; // Compact BF16 slot image: DA16 or K-quant writer and its matching ordered combine.
    unsigned* unsafe = nullptr; // Private admission sidecar, stream-owned; null selects base producers.
    bool route_i8 = false; // Env-only draft, requires route_bf16 and its reserved FP32 row.
    // K-quant envelope only (other forms refuse it): each raw slot dot is stored once-rounded to BF16
    // (ops::glu::epilogue<Round::bf16>, the stored output of a BF16 Linear) by the down kernel itself. Same bits as the
    // FP32 store followed by a separate bf16 epilogue pass over rawdots (the rounding is idempotent); saves that pass.
    bool rawdots_bf16 = false;
    bool code_activation_bf16 = false;  // The K-quant BF16 code down reads [slot][intermediate] BF16 from output.
    // With route_bf16, on the K-quant prompt envelope's Q5_1 down triplet only: the mi DA16 down stores the packed BF16
    // slot image without the certificate sidecar (strix/moe_q51_prompt_plan.hpp route_bf16_refusal); the envelope's
    // ordered merge reads it. Every other caller leaves it false and keeps the certificate requirement.
    bool route_bf16_plain = false;
};
// T CTAs: each row's clear, route checks and quantizer exactly as the window prologue.
void enqueue_prefill_prologue(const Request&, const PrefillRows&, unsigned rows, unsigned clear_words, hipStream_t,
                              bool kquant_gate_a8 = false);
// Prologue, GPU CSR over the T*top_k assignments (stable: rows then slots ascending per
// expert, batches of consecutive assignments of one expert; row statuses folded into the
// summary word), gate/up with the serial down activation quantizer and the integer down.
// Each (row, slot) runs the window kernels' per-lane arithmetic; the caller merges and
// commits. Summary histograms count n>=8 in their last bucket. form 1 runs gate/up and down
// as iu8 WMMA kernels over batches of <= 16 assignments (CSR from a parallel builder), form 0
// the dot4 kernels, -1 picks by STRIX_PREFILL_MOE_WMMA (default WMMA); form 2 (tests) is form 1
// with the serial CSR builder. Every output byte is identical across forms. A non-finite gate/up
// value of a (row, slot) sets status bit 8 in its row and in the summary: gate/up still runs every
// batch (the bytes it writes do not depend on CTA order), the down is skipped.
// Form 3 is the separate FP16 prefill contract. Forms 4..34 (tunes 1..31) and 35..66 (tunes
// 64..95) are its schedule candidates: bit 0 one register-prefetch stage, bit 1 batch-major
// 128-assignment batches, bit 2 compact 128-column tile, bit 3 unpadded XOR-permuted LDS rows,
// bit 4 prologue FP16 image of the prompt rows, bit 6 short exact dequantization.
// Form 3 selects the same schedules with STRIX_INTPREFILL_MOE_TUNE (default 0).
// kquant_gate_a8_form selects Q4_K x A8 gate/up, Q4_K x A8 down or the FP16 Q6_K down trait.
// A K-quant down (Q4_K / Q5_K / Q6_K) selects the K-quant envelope of form 3: FP16 WMMA gate/up (Q4_K or Q5_K) and down,
// admitted by kquant_f16_weights_supported / kquant_f16_geometry_supported (moe_q4k_a8_contract.hpp).
struct DirectBOperands { const unsigned char* gate=nullptr; const unsigned char* up=nullptr; };
// w4a4 (non-null): the caller selected the integer W4A4 g64 expert body for this layer (shared expert GEMM table,
// Body::grouped_iu4a4; FAST / TURBO class) and passes the layer's resident image (moe_core/grouped_iu4_g64.hpp): the
// stored gate / up / down tensors and `form` are then not read. Requires prefill_w4a4_supported and a workspace reserved
// by reserve_prefill_w4a4; route BF16 / I8 and route prune are refused. Raw slot dots as every other form.
void enqueue_prefill(const Request&, const PrefillRows&, unsigned rows, unsigned clear_words,
    const unsigned char* gate, const unsigned char* up, unsigned down_type, const unsigned char* down_weights, hipStream_t,
    int form = -1, DirectBOperands direct = {}, const ::strix::moe_core::grouped_iu4_g64::LayerImage* w4a4 = nullptr);
// Format-agnostic WeightOperand overload (required for non-GGML native formats such as WeightOperand::int4_g128).
void enqueue_prefill(const Request&, const PrefillRows&, unsigned rows, unsigned clear_words,
    const unsigned char* gate, const unsigned char* up, WeightOperand down_operand, const unsigned char* down_weights, hipStream_t,
    int form = -1, DirectBOperands direct = {}, const ::strix::moe_core::grouped_iu4_g64::LayerImage* w4a4 = nullptr);
[[nodiscard]] bool prefill_w4a4_supported(const Request&, unsigned rows) noexcept;
// Whether enqueue_prefill takes a W4A4 image for this call: a full image (down_a4) wherever the class is supported; a
// gate / up only image only where the call runs the K-quant envelope (form 3 with a K-quant down, top_k > 10, wide
// experts or a SwiGLU clamp, on weights and a geometry that envelope admits), whose down then reads the FP32 h.
[[nodiscard]] bool prefill_w4a4_route(const Request&, unsigned rows, unsigned down_type, int form, bool down_a4) noexcept;
// Setup (eager): the W4A4 body's workspace for calls of up to `rows` rows of this geometry.
void reserve_prefill_w4a4(unsigned rows, unsigned hidden, unsigned intermediate, unsigned experts, unsigned top_k);
// Diagnostic: MoE tune bit 6 (short exact FP16 dequantization) against the base conversion on random scales and every
// code. Returns tested/admitted/mismatched counts for K-quant sub-blocks and Q5_1 blocks, then the same for the rejected
// Q8_0 offset form (informational: it differs in the sign of zero) (synchronizes).
// The kernels enqueue_prefill runs for this request, down type and form (receipts count GSQ rows per form).
enum class PrefillKernelForm : unsigned { dot4, iu8_wmma, f16_wmma, iu8_gate_f16_down };
PrefillKernelForm prefill_kernel_form(const Request&, unsigned down_type, int form);
PrefillKernelForm prefill_kernel_form(const Request&, WeightOperand down_operand, int form);
// The MoE tune of a FP16 prefill call (STRIX_INTPREFILL_MOE_TUNE or the form, bit 1 cleared below 96 assignments per
// expert); the GSQ FP16 kernels run it masked with gsq_f16_tune_mask (batch-major bit 1, A16 image bit 4, diagnostics).
unsigned prefill_effective_tune(const Request&, unsigned count, unsigned down_type, int form);
inline constexpr unsigned gsq_f16_tune_mask = 2U | 16U | 256U | 512U | 1024U;
// H32 IQ4_NL (type 201) grouped FP16 kernels: the batch-major bit and the A16 image (bit 4, value 16) holding the rows in
// the pack basis (f16_prefill_prologue<true>). Per-assignment results do not depend on the batch composition and the image
// holds the halves the kernel would stage, so tunes 0, 2, 16 and 18 give the same bits.
inline constexpr unsigned h32_f16_tune_mask = 2U | 16U;
std::array<unsigned long long,9> fast_dequant_selftest(unsigned long long seed,unsigned blocks);
// GSQ Q2_0 decoders of the prefill kernels (FP16 TPC 1/2, iu8 operands) against the reference values on rows of 64
// blocks covering every FP16 scale pattern and every code byte per position: {FP16 words, differing, NaN references,
// code bytes, differing}.
std::array<unsigned long long,5> gsq_q20_decode_selftest(unsigned seed,unsigned rows);
// GSQ IQ decoders of the FP16 prefill kernels (IQ2_S, IQ3_XXS, IQ3_S, IQ4_XS, IQ4_NL) against round_f16 of the format's
// element values on `blocks` random blocks (scale bits (b + seed) & 65535): {FP16 words, differing, NaN references,
// distinct grid indices (IQ4: nibble values) seen, distinct sign patterns seen (IQ3_XXS: 7-bit; IQ4: 0)}.
std::array<unsigned long long,5> gsq_iq_decode_selftest(std::uint32_t type,unsigned seed,unsigned blocks);
// qpf2k core2 test hook: overrides STRIX_QPF2K_MOE for the routed prefill (-1 = use the environment).
void set_prefill_core2(int core);
// qpf2k/moe-mi test hook: overrides STRIX_QPF2K_MOE_ROUTE (bit 1 CSR v2, bit 2 prologue v2; -1 = use the environment).
void set_prefill_route(int bits);
// qpf2k/moe-mi test hook: overrides STRIX_QPF2K_MOE_DA16 (1 = FP16 down operand image written by the last gate/up tile, K-quant and GSQ FP16 prefill; -1 = environment).
void set_prefill_da16(int on);
// Test hook: overrides STRIX_QPF2K_MOE_DA16_ISSUE (1 = uniform DA16 activation issue, 0 = masked issue; -1 = environment, automatic when unset).
void set_prefill_da16_issue(int on);
// MoE header reuse test hook: overrides STRIX_QPF2K_MOE_HDR (1 = gate/up header reuse kernel; -1 = environment).
void set_prefill_hdr(int on);
// Test hook for a same-header comparison. Suppression cannot enable the option.
void suppress_prefill_scale_reuse(bool suppress);
bool prefill_scale_reuse_ran(); // Last prefill on this host thread used the Q4_K DA16 scale cache.
// Test hooks: STRIX_QPF2K_MOE_TIERS / STRIX_QPF2K_MOE_DOWN_LDS_EPI, default OFF;
// -1 restores the environment. Enable tiers before reserve_prefill_pools so setup
// reserves the lists; execution never allocates. Tune 82 splits; 80/88 are already narrow.
// Tiers 1 = padded narrow LDS, 2 = compact XOR narrow LDS; both keep the full tier.
void set_prefill_tiers(int on);
bool prefill_tiers_ran();
int prefill_tiers_mode_ran(); // 0 = unsplit, otherwise the admitted mode (1/2).
void set_prefill_down_lds(int on);
bool prefill_down_lds_ran();
// Optional caller-owned timing events, recorded on the enqueue stream at DA16
// gate/up begin/end and down end. Null disables recording; no device work here.
// The caller retains all three events until stream completion and clears the hook.
void prefill_test_da16_events(const std::array<hipEvent_t,3>* events);
// Borrowed scratch, valid on the pool's owning device until its next setup growth.
const void* prefill_test_da16_data();
const unsigned* prefill_test_da16_arrivals();
// TILE64 test override (-1 = environment, 0 = today's tile, 1 = TILE64 gate/up and down, 2 = gate/up only, 3 = down only);
// default OFF until node timing.
void set_prefill_tile64(int on);
// TILE64 test hooks: whether the last enqueue_prefill of this thread took the TILE64 organization (either kernel); the
// device address of the DA16 FP16 image (the gate/up product the down stages), for a digest.
bool prefill_tile64_ran();
const void* prefill_test_da16_image();
// Test hook: three events recorded on the DA16 path (before gate/up, after gate/up, after down); nullptr = none.
void set_prefill_test_events(hipEvent_t* events);
void set_prefill_direct_b(int on);
bool prefill_direct_b_ran();
const char* prefill_direct_b_reason();
struct DirectBFragmentResult {
    unsigned long long mismatched_elements=0,pass_lanes=0,fallback_lanes=0;
    // First mismatch in coordinate order. Unit = 2*pair + matrix (gate 0/up 1),
    // lane = output column 0..15, replica = hardware lane / 16, plane = K / 16.
    // Expected/actual are FP16 bits; coordinates are valid only on mismatch.
    unsigned unit=0,lane=0,replica=0,plane=0,element=0,expected=0,actual=0;
};
DirectBFragmentResult direct_b_fragment_test(const unsigned char* raw_units,const unsigned char* packed_units,unsigned pairs,bool paired_planes=false);
// DA16 gate/up plus completion fixture/timing entry. CSR, exponents and A16
// must be ready; caller clears maxima and arrival counters before every launch.
// The reference is the production header-reuse specialization at this tune.
void prefill_project_test(const PrefillRows&, unsigned hidden, unsigned outputs,
    const unsigned char* gate,const unsigned char* up,unsigned batches,unsigned tune,
    bool direct,hipStream_t,DirectBOperands,unsigned* arrive,uint4* image,bool reuse_decoded_scales=false);
// MoE XOR rows test hook: overrides STRIX_QPF2K_MOE_XOR64 (1 = 64-assignment DA16 tune with XOR LDS rows from 3072 rows; -1 = environment).
void set_prefill_xor64(int on);
// Test hook: the FP16 tune of the last enqueue_prefill of this thread.
unsigned prefill_last_tune();
// qpf2k/moe-mi test hooks: whether the last enqueue_prefill of this thread took the DA16 path; fill the DA16 image with 0xa5.
bool prefill_da16_ran();
// True when the last enqueue_prefill of this thread left the accumulation view unzeroed (STRIX_QPF2K_MOE_ROUTE bit 8): the
// caller must then run the merge variant that writes zeros on its skip paths (known_moe_prefill_merge_kernel_z).
bool prefill_clear_skipped();
// True only after all three certificate producer specializations were enqueued for this call.
bool prefill_certificate_produced();
// RoutePrune of this thread's next enqueue_prefill calls (off by default): the route weights of pruned assignments become 0
// and the CSR plans the kept ones only; the caller's merge must skip zero-weight slots.
void set_prefill_route_prune(moe_core::RoutePrune prune);
// Reserve once before any prefill submission; largest compiled T first, on its device.
void reserve_prefill_pools(unsigned rows);
// Same, declaring the widest routed expert (intermediate width) the caller runs: the shared DA16 FP16 h image is sized
// for it (K-quant envelope, e.g. I 1536), so its down stages A as a copy of the image instead of converting FP32 h per tile.
void reserve_prefill_pools(unsigned rows, unsigned image_width);
// Prompt rows of a routed-expert step on the K-quant envelope (FAST, lossy vs the serial row loop: FP16 operands): the
// caller's row views (row r = base + r * stride bytes) in, BF16 routed sum per row out (sum over slots ascending of route
// weight x slot dot, FP32, then BF16). Compact BF16 mode rounds each slot before the merge. Weights per layer:
// kquant_f16_weights_supported, geometry:
// kquant_f16_geometry_supported. The adapter owns its scratch (CSR, h, raw slot dots) and runs the rows in passes of
// kquant_prompt_pass_rows() rows (each a multiple of 8, >= 16; plan in strix/moe_prompt_pass_plan.hpp). rows: >= 16,
// multiple of 8.
// Rows per pass, read once (STRIX_MOE_PROMPT_PASS_ROWS = 2048 | 4096 | 8192 | 16384 | 32768; unset: 16384). Reserve and enqueue use it.
unsigned kquant_prompt_pass_rows();
// Bf16ActivationDa16: packed BF16 SwiGLU rows converted once into the DA16 FP16 image, FP16 product down (a call without
// the DA16 schedule runs F16Product).
enum class KQuantPromptOperand { F16Product, Bf16CodeScale, Bf16Activation, Bf16ActivationDa16 };
// The three routed banks of a layer in a bound rot-lut pack (strix/hip_rot_lut_binding.hpp BoundMatrix; device
// pointers): tiles of experts x outputs rows, one FP32 scale per row, eight level-table words per expert.
struct RotLutPromptBank {
    const unsigned char* tiles = nullptr;
    const float* row_scale = nullptr;
    const std::uint32_t* tables = nullptr;
    unsigned bits = 0;
};
struct RotLutPromptBanks {
    RotLutPromptBank gate, up, down;
};

struct KQuantPromptRows {
    unsigned rows = 0, hidden = 0, intermediate = 0, experts = 0, top_k = 0;
    unsigned gate_type = 0, up_type = 0, down_type = 0;
    const unsigned char *gate = nullptr, *up = nullptr, *down = nullptr;
    StridedRows<const void> input;  // BF16 [hidden]
    StridedRows<const unsigned> routes;
    StridedRows<const float> route_weights;
    StridedRows<void> output;       // BF16 [hidden]
    unsigned* status_or = nullptr;  // optional: OR of the rows' envelope status words (caller clears it; nonzero = failed)
    KQuantPromptOperand operand = KQuantPromptOperand::F16Product;
    bool compact_rawdots = false;  // BF16 rounding of each slot dot before the FP32 weighted sum.
    // Non-null: the routed experts run the integer W4A4 g64 body on this resident image (see enqueue_prefill).
    const ::strix::moe_core::grouped_iu4_g64::LayerImage* w4a4 = nullptr;
    // PF-2 (STRIX_QPF2K_MOE_FUSED_INJECT=1, strix/moe_routed_merge.hpp): the owner armed this step, so a one-pass call
    // may leave its merge to the folded HC inject + norm step (kquant_prompt_deferred_merge). Ignored otherwise.
    bool defer_merge = false;
    // Non-null: the routed experts are evaluated from these pack banks (moe-rotlut-f16-prompt-v1,
    // strix/moe_rot_lut_prompt_plan.hpp) on the envelope's FP16 tile; no stored weight is read and gate / up / down and
    // their types are not consulted. F16Product operand only, no W4A4 image.
    const RotLutPromptBanks* rot_lut = nullptr;
};
[[nodiscard]] bool kquant_prompt_supported(const KQuantPromptRows&) noexcept;
// The compact BF16 slot image (compact_rawdots) on the Q5_1 down triplet: nullptr when the mi DA16 down of this call
// writes it (strix/moe_q51_prompt_plan.hpp route_bf16_refusal on the call's schedule, plus a one-time resource check of
// the BF16 down against the FP32 one), else the reason. A caller that gets a reason clears compact_rawdots (FP32 slots).
// Always nullptr for other triplets (their own writers decide).
[[nodiscard]] const char* kquant_prompt_q51_route_bf16_refusal(const KQuantPromptRows&) noexcept;
// Supported and reserved for its geometry and row count (what enqueue_kquant_prompt requires).
[[nodiscard]] bool kquant_prompt_ready(const KQuantPromptRows&) noexcept;
// Before the first enqueue (setup, eager): pools and scratch for up to `rows` rows of this geometry.
void reserve_kquant_prompt(unsigned rows, unsigned hidden, unsigned intermediate, unsigned experts, unsigned top_k,
    bool compact_bf16 = false, bool compact_activation = false);
void enqueue_kquant_prompt(const KQuantPromptRows&, hipStream_t);
// PF-2: STRIX_QPF2K_MOE_FUSED_INJECT (governed flag, default on, =0 off, read once).
[[nodiscard]] bool kquant_prompt_fused_inject_enabled();
// The merge the last enqueue_kquant_prompt left unlaunched (null: none). Its operands stay valid until the next
// enqueue_kquant_prompt; exactly one of the three calls below ends it (each returns whether one was pending).
[[nodiscard]] const ::strix::moe_merge::DeferredMerge* kquant_prompt_deferred_merge() noexcept;
bool kquant_prompt_deferred_merge_fused() noexcept;    // the fused HC prologue ran it
bool kquant_prompt_flush_deferred_merge();             // launches the standalone merge on the pass's stream
bool kquant_prompt_drop_deferred_merge() noexcept;     // the run failed: its rows are abandoned
// The combine takes the pending merge: one launch of routed top-k merge + shared add on the pass's stream writes the
// combined BF16 rows (the bits of the standalone merge followed by the combine kernel) and ends the pending merge; the
// routed rows are neither written nor read. `routed` is the combine's routed read view, which must be the view the
// merge was deferred for; the combined rows may be the shared rows themselves. Returns nullptr when launched, else
// the reason (static text; nothing enqueued, the merge stays pending).
[[nodiscard]] const char* kquant_prompt_combine_deferred_merge(const void* shared, std::uint64_t shared_stride,
    const void* routed, std::uint64_t routed_stride, void* combined, std::uint64_t combined_stride, unsigned rows);
std::array<std::uint64_t, 2> prefill_test_image_generations();
void prefill_test_poison_da16(hipStream_t stream, unsigned rows);
// qpf2k/moe-mi test hooks: STRIX_QPF2K_MOE_SMALL override (batches with <= rows assignments take the depth-3 body; 0 = off,
// -1 = environment) and whether the last enqueue_prefill of this thread took that path.
void set_prefill_small(int rows);
bool prefill_small_ran();
// qpf2k/moe-mi test hook: fills the FP16 prefill A image (MoE tune bit 4) with 0xa5 bytes, so a gate sees missing writes.
void prefill_test_poison_a16(hipStream_t stream, unsigned rows);
// True when the last enqueue_prefill of this thread fused the ordered merge into the down (STRIX_QPF2K_MOE bit 9): the caller
// then launches enqueue_prefill_merge_check instead of its merge kernel (same accumulation, status and header bits).
bool prefill_fused_merge();
// qpf2k P1 test hook (STRIX_QPF2K_MOE=257 with STRIX_QPF2K_MOE_P1STATS=1), last call (synchronizes the device): [0] down items
// that waited, [1] polls, [2] down items that ran, [3] down items that skipped, [4..5] total wait (u64 wall-clock ticks).
std::array<unsigned,8> prefill_p1_stats();
void enqueue_prefill_merge_check(const PrefillRows& rows,unsigned count,unsigned hidden,unsigned experts,unsigned top_k,hipStream_t stream);
// STRIX_QPF2K_SCHED bit 64 (the tiled prefill owner's side stream): a one-shot host callback of this thread, run right after
// the next enqueue_prefill enqueued `stage` on its stream (1 = CSR, 2 = gate/up; 3 = after enqueue_prefill returned, before
// the caller's merge). A path without the stage runs it at 3 (prefill_stage_reached(3)). It only enqueues other-stream work.
using PrefillStageHook = void (*)(void* user, hipStream_t stream);
void set_prefill_stage_hook(PrefillStageHook hook, void* user, unsigned stage);
void prefill_stage_reached(unsigned stage, hipStream_t stream);
bool prefill_stage_hook_armed();
} // namespace strix::moe_q4k_a8::known_rows
