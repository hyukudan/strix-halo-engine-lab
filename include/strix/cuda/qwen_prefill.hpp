// Exactness comments below describe the default FP32 route target. The explicit
// BF16 route-storage candidate is a separate, unqualified numerical target.
// CUDA prefill of Qwen3.8-Flash-Next, bit-identical to the HIP tiled prefill under the single A8 profile
// (hc-splitk-f32+q51-q80-a8-down+q5k-a8-gateup+dense-a8-v1) of a Strix Halo node, for hand-off to that node.
//
// The prefill computes prompt rows [0, p) and leaves the node's decode state for position p: per row component
// (12 attention KV slices, 12 raw index slices, MTP KV and raw index with shift 1) and the fixed blob (GDN recurrent
// matrices, GDN conv histories, PLE conv history, n-gram history, position word, held wide row h_{p-1}). Each piece is
// handed to the caller (`Sink`) on the host as soon as it is final, so it can be streamed while later rows compute.
// The node then runs row p itself (first token, MTP adoption). Under this profile the bits do not depend on the row
// blocking (verified on the node: T = 1024 and T = 256 give identical state), so the blocks here are free.
#pragma once
#include "strix/weight/admission.hpp"

#include "strix/residency/expert_residency.hpp"
#include "strix/qwen_prefill_trace.hpp"
#include "strix/qwen_prefill_schedule.hpp"
#include "strix/cuda/qwen_route_bf16.hpp"
#include "strix/cuda/qwen_mtp_diagnostic.hpp"
#include "strix/qwen_weight_packs.hpp"
#include "strix/recurrent_state_type.hpp"
#include "strix/lever.hpp"
#include "strix/cuda/image_rows.hpp"
#include "strix/serve/prefill_group.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string_view>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace strix::weight { class PrefillAllocation; }

namespace strix::cuda::qwen_prefill {

inline constexpr std::uint32_t kFixedPrefillGroupRows = 16U;

struct Config {
    std::string model_gguf;            // production UD-Q4_K_XL merged GGUF
    std::string mtp_sidecar_gguf;      // MTP sidecar (distillG/D Q8_0); empty = no MTP rows (non-MTP node route)
    std::string tables_dir;            // gfx1151 math tables (amd_math_tables.hpp)
    std::string rope_table;            // cs[position][32] float2 from the node (rope_cs_262144.bin)
    std::uint32_t max_positions = 32768;   // context cap: the largest session; rope/QSA workspaces are sized to it
    // Positions of session 0 and of create_session() without an argument (0: max_positions). A server sets it small
    // and sizes each request's session with reserve_session() (strix/serve/session_reservation.hpp).
    std::uint32_t session_positions = 0;
    std::vector<std::uint32_t> block_schedule{1024, 2048, 4096, 8192};  // rows per block; the last entry repeats
    bool tail_large = true;           // rotate final remainder to front; same count and capacity (--block-schedule default = off)
    std::uint32_t final_block_rows = 0; // optional tail reservation within loaded max block
    // Fit the block capacity to the VRAM left after weights, decode buffers and session 0 (strix/rows_fit.hpp): the block
    // workspace is allocated last and steps down by 1024 rows until it fits with block_fit_reserve_mib free; the schedule is
    // clamped to the fitted capacity. Bitwise (block rows never change the per-row arithmetic). Off: allocate the schedule
    // maximum before the decode buffers and refuse when anything later does not fit (the pre-fit behaviour).
    bool block_fit = false;
    std::uint32_t block_fit_reserve_mib = 512;
    // Routed-MoE rows of a 9..15-row decode window (lever qwen_cuda_moe_real_rows, resolved by qwen_options): true = route
    // and run the routed experts on the window's real rows only; false = the padded 16-row block (the old form). Read once
    // when the engine is built (a change needs a new engine / process). Prefill blocks and tiered engines keep the padded
    // rows either way (moe_rows_policy below); the engine reports what it applied in moe_rows_receipt_json().
    bool moe_real_rows = true;
    int device = 0;
    bool ple_host_pinned = true;       // per_layer_token_embd (28.8 GB) in pinned host memory, gathered on the host
    // Release per layer: every block's KV/index rows of layer l, and in the last block each GDN layer's recurrent/conv
    // slice (final once that layer ran over the last rows), are copied on a second stream and handed to the sink while
    // the next layers compute, from a host thread (the sink must then be thread-safe; pieces of one component still
    // arrive in ascending order). Same bytes; only when each piece is released changes. false: after each block.
    // Default ON (gate 2026-10-24 05:33: all state bit-identical; net3: faster at every length 1K-32K).
    bool release_by_layer = true;
    // Decode: also upload the LM head (output.weight, 675 MB) and the final hyper mix, and enable step().
    bool decode = false;
    // Decode with a sidecar: the MTP draft head covers these token ids (little-endian uint32 file, e.g.
    // data/draft-vocab/core64k.bin); empty = the whole vocabulary. Drafts never change committed tokens.
    std::string draft_vocab;
    // Diagnostic: append every block's router selections (all rows, all layers) to this EXTR01 file
    // (scripts/bench/residency/residency_sim.py). Forces eager windows (no graphs); empty = off, no change.
    std::string expert_trace;
    // Expert residency (docs/engine/memory/expert-residency.md): automatic = fully resident when the model fits the card
    // budget (today's route, nothing new happens), else tiered (hot experts on the card, the rest computed on the host,
    // bitwise equal). The caller applies strix::residency::with_environment before constructing the engine.
    strix::residency::Options residency;
    // false: run() keeps the state on the device only (no D2H staging, no pieces): a decode session that never hands off.
    bool export_state = true;
    bool qsa_kv_fp16 = false;  // resident target K/V; raw index rows and draft K/V retain their encoding
    // prefill_chunk (decode sessions): the MTP predictor rows of the block that completes the prompt are not computed
    // before the chunk returns but later, as the identical single call on the engine stream (see mtp_deferred()), so
    // the first verify window does not wait for draft-only work. Same bits in every row; off = computed in the chunk.
    bool defer_prompt_mtp = false;
    // Tensor-core GSQ experts (gsq_bf16_mma) in steps of <= 16 rows run the decode tile form (bitwise the tile form);
    // false = the tile form at every row count (lever row expert_decode_tile).
    bool expert_decode_tile = true;
    // Tensor-core GSQ experts: launches averaging >= native_mma::kWideMinAvgRows rows per expert run the wide 128-row tile
    // form (bitwise the tile form; lever row expert_wide_tile, opt-in until its timing receipt).
    bool expert_wide_tile = false;
    // Its planner parameter: minimum average rows per expert of a launch for the wide form (0 = native_mma::kWideMinAvgRows);
    // the lever value `--expert-wide-tile N`, measured per device by the no-model tile bench (TILEWIDE line).
    std::uint32_t expert_wide_min_rows = 0;
    // Explicit unqualified CUDA A8 route-storage candidate. Omitted: environment;
    // false: individual OFF. Baseline/defaults/exact masters always suppress it.
    std::optional<bool> moe_route_bf16;
    // Frozen by the common resolver; direct API callers resolve once at construction.
    std::optional<qwen_route::Policy> route_policy;
    // Explicit source diagnostic only: does not admit ordinary product MTP.
    bool diagnostic_bf16_mtp = false;
    // TURBO onfly weights (--profile turbo --turbo-weights onfly, resolved by strix/cuda/qwen_turbo.hpp): convert the
    // dense Q8_0 roles to NVFP4 once at load (onfly-nvfp4-rtn-g16, nvfp4-a8-v1) and read them in decode windows.
    // false (default, exact, FAST): nothing converted, every route and byte unchanged.
    bool turbo_onfly_nvfp4 = false;
    // TURBO converted (--turbo-weights converted --turbo-weights-pack PATH): the same images read from an nvfp4-a8 pack
    // (strix/weight/formats/nvfp4_a8_pack.hpp) instead of converted at load; refused when the pack's source identity does
    // not match this model. Empty: convert at load.
    std::string turbo_pack;
    // Writes the images this load built (onfly or prefill low-bit) to an nvfp4-a8 pack at this path after the load
    // (strix-cuda-qwen-logits --turbo-save-pack PATH). Empty: nothing written.
    std::string turbo_save_pack;
    std::shared_ptr<const weight::PrefillAllocation> prefill_allocation;  // explicit FAST/TURBO measurement
    // TURBO cache namespace (strix::profile::turbo::cache_namespace); empty outside turbo. Part of the prefix identity.
    std::string turbo_namespace;
    // Prefill arithmetic forms of the FAST profile (CUDA numerical identities, include/strix/profiles/qwen_cuda.hpp).
    // All false = the exact CUDA path. Set only by the profile resolver (or its named overrides), never by getenv here.
    struct Forms {
        bool hc_mma = false;   // hyper-connection projection / output on FP16 tensor cores, FP32 accumulation
        bool mtp_mma = false;  // MTP fused projection on FP16 tensor cores, FP32 accumulation
        bool qsa_mma = false;  // QSA prefill attention (scores and output) on FP16 tensor cores, FP32 accumulation
        bool moe_mma = false;  // routed-MoE prefill project/down: int8 IMMA block dots, ONE FP32 FMA chain per output (not the HIP four)
        bool ple_a8 = false;   // PLE key/value projections on the shared dense A8 projection (qwen_dense, int8 tensor cores)
    } forms;
    bool decode_f32_residual = false;  // FAST/TURBO opt-in for resident target decode and verify windows
    qwen_packs::ExpertArithmetic expert_arithmetic=qwen_packs::ExpertArithmetic::incumbent;
    // Per-regime experts (TURBO, profile rows expert_turbo + expert_turbo_rows): when set, expert_arithmetic runs only on
    // prefill blocks of at least expert_regime_min_rows rows; every other MoE call (step/verify windows, smaller blocks)
    // runs *expert_narrow. Unset: expert_arithmetic everywhere. See expert_arithmetic_for.
    std::optional<qwen_packs::ExpertArithmetic> expert_narrow;
    std::uint32_t expert_regime_min_rows = 0;
    // GDN recurrent matrix storage and rounding cadence (strix/recurrent_state_policy.hpp).
    // Default (EXACT / direct API): f32 + row. Resolved per tier by qwen_options::resolve().
    RecurrentStateType recurrent_state = RecurrentStateType::f32;
    RecurrentStateCadence recurrent_state_cadence = RecurrentStateCadence::row;
    bool recurrent_state_resolved = false;
};

// The expert arithmetic of one routed-MoE call. `window`: a step/verify window (decode regime); `rows`: the block's rows.
// A prefill block is one session (run_block(&seg, 1, ...)), so the choice depends only on that session's own prompt and
// block schedule, never on its cohort.
inline qwen_packs::ExpertArithmetic expert_arithmetic_for(const Config& c, bool window, std::uint32_t rows) {
    if (!c.expert_narrow || (!window && rows >= c.expert_regime_min_rows)) return c.expert_arithmetic;
    return *c.expert_narrow;
}

// Diagnostic snapshot, not the node wire or a portable session/cache format.
// Same engine instance and target only. Default snapshots invalidate derived pools;
// the armed MTP diagnostic preserves and checks their actual retained prefixes.
struct CanonicalState {
    std::uint64_t target = 0, engine_binding = 0, length = 0;
    std::vector<std::uint8_t> rows, fixed, held;
    qwen_mtp_diagnostic::Binding mtp_binding;
    std::vector<std::uint8_t> mtp_rows; // committed pairs [0,length-1), never provisional tail
    std::vector<std::vector<float>> pools; // actual retained prefixes, before any repair
    std::vector<std::uint32_t> pool_valid;
};

// One finished piece of the node state (host memory owned by the prefill until the next run() starts).
struct Piece {
    bool fixed = false;
    std::string component;             // node component name: kv.L3, index.L3, mtp.kv, mtp.index | recurrent_matrix, ...
    std::uint64_t first = 0;           // first row (row component) or byte offset inside the component (fixed)
    std::uint64_t count = 0;           // rows (row component), 0 for fixed
    const std::uint8_t* data = nullptr;
    std::uint64_t bytes = 0;
    std::uint64_t trace_id = 0;
};
struct RunOptions {
    // Omitted fields inherit configured defaults; overrides do not resize workspaces.
    std::optional<bool> tail_large;
    std::optional<std::uint32_t> final_block_rows;
    qwen_prefill_trace::Trace* trace = nullptr;
};
using Sink = std::function<void(const Piece&)>;

struct Timing {
    double total_s = 0, first_block_s = 0;
    std::vector<double> block_s;       // per block, device time
    std::uint64_t rows = 0;
    // Forms dispatched by this run, reported only after successful device synchronization.
    Config::Forms executed_forms;
    bool executed_moe_route_bf16 = false;
};

// One decode/verify step: rows consecutive tokens at positions [position, position + rows) continuing the session
// state left by run() (prompt rows [0, position)) or by earlier steps. Every row's bits are those of the node A8 decode
// of that row: the families never depend on the row count, so a window of T rows equals T single-row steps.
struct Draft {
    std::vector<std::uint32_t> tokens;
    std::vector<float> probability;
};
struct StepResult {
    std::vector<std::uint32_t> argmax;  // per row: first maximum of the FP32 logits (lowest index wins)
    std::vector<float> logits;          // [rows][248320] when requested
    // verify_cohort: false = this entry's rows cannot be trusted (a non-finite row, or a routed-MoE failure word in the
    // window, which affects every entry of it); commit it with keep 0 (undo) or drop the session. verify() throws.
    bool ok = true;
    std::string error;
    std::uint32_t moe_status = 0;       // MoE row status bits of this entry's rows (diagnostics)
};
using SessionId = std::uint32_t;

struct PrefillMember {
    SessionId session;
    std::span<const std::uint32_t> tokens;
    std::uint64_t end;  // exclusive prompt boundary (decode holds back the next token)
    std::uint64_t from;
    std::uint32_t rows;
};

struct PrefillChunk {
    std::uint64_t length = 0;           // the session length after the chunk
    double gpu_ms = 0;                  // the chunk's time on its stream (events)
};

// A resident [rows][width] checkpoint table lent in place to a block drafter (Q8_0, F32, ...).
struct ResidentTable {
    const std::uint8_t* data = nullptr;
    std::uint32_t rows = 0;
    std::uint32_t width = 0;
    std::uint32_t ggml_type = 0;
};

// Host observer of a session's target hidden rows for an external block drafter (e.g., DFlash-2 PostMixDrafter).
// Every call runs on the host thread that enqueues the engine's launches; capture() receives strictly live rows
// (seg[i].rows, never padding rows) on `producer_stream`. Read-only on target state: never changes committed tokens.
class TapObserver {
public:
    virtual ~TapObserver() = default;
    // true: tap the collapsed block input [rows][hidden] of layer t + 1 (after attn hc_mix);
    // false: tap the post-mix residual [rows][streams * hidden] of layer t (after mlp inject).
    [[nodiscard]] virtual bool tap_block_input() const noexcept = 0;
    // Whether target layer `layer` (0-based, e.g., 19, 23, 27, 31, 35) is tapped.
    [[nodiscard]] virtual bool taps(std::uint32_t layer) const noexcept = 0;
    // Enqueue a copy of `rows` contiguous live rows for `layer` starting at `first_position` from `data` on
    // `producer_stream`. element_bytes: 2 = BF16, 4 = FP32. is_window: true inside verify/decode windows.
    virtual void capture(std::uint32_t layer, const void* data, std::uint64_t first_position, std::uint32_t rows,
                         unsigned element_bytes, bool block_input, bool is_window, void* producer_stream) = 0;
    // Fresh sequence (prefill from 0, prefix restore, session reset/poison): `prompt_rows` is the prompt length if known.
    virtual void begin_sequence(std::uint64_t prompt_rows) noexcept = 0;
    // The session committed every position below `end`; drop any captured rows at or past `end`.
    virtual void commit_through(std::uint64_t end) = 0;
    // A verify window was undone (keep == 0) at frontier `end`; discard any uncommitted rows from that window.
    virtual void rollback(std::uint64_t end) noexcept = 0;
};
struct GraphCounters {
    std::size_t cached = 0, cap = 0;
    std::uint64_t captures = 0, replays = 0, evictions = 0, eager_windows = 0;
};

// Routed-MoE rows of a 9..15-row decode window (moe_rows_policy below). ON: the window routes and runs the routed experts on
// its real rows instead of the padded 16-row block, so the padding rows (token 0 over stale core rows, never read back) no
// longer stream their experts' bytes nor raise the window-wide CSR failure word. Organizational: real-row bits unchanged
// (native window gate T=2..16 + partial-accept rollback, bit-identical), so no new numerical identity. Every entry
// (CLI = serve); only decode windows change; prefill blocks and tiered engines keep the padded rows. ON by default; STRIX_QRTX_MOE_REAL_ROWS=0 restores the padded form.
// Read once when the engine is built: an A/B needs two processes.
inline constexpr ::strix::lever::Decl moe_real_rows_lever{
    .name = "qwen_cuda_moe_real_rows", .env = "STRIX_QRTX_MOE_REAL_ROWS", .exactness = ::strix::lever::Exactness::bitwise,
    .default_on = true, .source = "native window/rollback and poisoned-padding gates; paired T9/T12 window timing with T8/T16 controls"};

// Routed-MoE rows of a decode window: requested (Config::moe_real_rows) -> effective for this engine, with the reason.
// One rule for the engine and the host tests. Organizational only: each row's routed chain does not depend on the other
// rows, so real-row bits and the numerical identity are unchanged; only the expert bytes streamed for padding rows change.
struct MoeRowsPolicy {
    bool requested = false;
    bool effective = false;
    const char* reason = "";
};
[[nodiscard]] inline MoeRowsPolicy moe_rows_policy(bool requested, bool tiered) {
    if (!requested) return {false, false, "padded: 9..15-row windows route all 16 block rows (explicit off)"};
    if (tiered) return {true, false, "padded: tiered expert residency keeps the 16-row block (slot publish/gather unchanged)"};
    return {true, true, "real rows: 9..15-row windows route their real rows; prefill blocks stay padded"};
}
// Rows that reach route_logits/route_select, the routed experts and the sticky status scan of one run_block.
[[nodiscard]] inline std::uint32_t moe_block_rows(const MoeRowsPolicy& p, bool window, std::uint32_t rows, std::uint32_t pad) {
    return window && p.effective ? rows : pad;
}

// Multi-session decode. A session is the per-request state: QSA KV / raw index / pooled keys per layer, the GDN recurrent
// double buffer and conv histories, PLE conv + n-gram word, the MTP predictor cache and held row, the length and the
// window bookkeeping. Weights and the activation scratch are shared. Session 0 is the implicit session of the
// single-session API (run/step/verify/commit/draft without an id), created with the engine.
struct RowSegment {
    std::uint64_t first = 0, count = 0;
    const void* data = nullptr;
};
// One session's draft chain request (draft_cohort).
struct DraftRequest {
    SessionId session = 0;
    std::uint32_t pending = 0;
    std::uint32_t depth = 0;
    float min_probability = 0.7F;
};
// One session's rows of a cohort window: `rows` consecutive tokens at positions [position, position + rows).
struct CohortRows {
    SessionId session = 0;
    const std::uint32_t* tokens = nullptr;
    std::uint32_t rows = 0;
    std::uint64_t position = 0;
};

// The residency decision of a configuration, resolved from the GGUF headers and the live card/host numbers without
// loading the model (the same function the engine calls before its upload).
struct ResidencyPlan {
    strix::residency::ModelBytes model;
    strix::residency::CardBytes card;
    strix::residency::SessionBytes session;
    strix::residency::HostBytes host;
    strix::residency::Decision decision;
    strix::residency::Options options; // what the decision used: config.residency + the bound device profile's cap
    std::uint32_t block_rows = 0;    // rows per prefill block in the decided mode (tiered: the exchange's rows)
    std::string json;                 // decision_json + the numbers it used
};
[[nodiscard]] ResidencyPlan plan_residency(const Config& config);

class Prefill {
public:
    explicit Prefill(const Config& config);
    ~Prefill();
    const weight::WeightMap& weight_map() const noexcept;
    const std::vector<weight::LegacyConversion>& weight_conversions() const noexcept;
    Prefill(const Prefill&) = delete;
    Prefill& operator=(const Prefill&) = delete;

    // Computes rows [0, position) of `tokens` (position <= tokens.size()). Pieces go to `sink` in block order; the
    // fixed pieces come last. Returns after every piece was handed over.
    Timing run(const std::vector<std::uint32_t>& tokens, std::uint64_t position, const Sink& sink, const RunOptions& options = {});

    // Image prompts, bound to the shared CUDA hooks (strix/cuda/image_rows.hpp) from a vision::ImagePromptPlan, per
    // session (the forms without a SessionId bind session 0, the engine's own session):
    // set_rotary_rows: the QSA rotary sites (and the pooled index keys, rotated at each group's first row) of every block
    // of the session with a row below `until` (vision::ImagePromptPlan::override_until) read the per-row positions
    // (gather_rotary_rows on the native table); such blocks and decode windows run eager. Later rows are native bit for
    // bit and keep the native table and graphs. An empty span restores the native table. set_image_rows: positions
    // inside the spans take the provided rows (host BF16 [total_rows][hidden]) in place of the token embedding; each must
    // carry `token`. No spans clears them. A prefill block or verify window with rows of a session below its
    // image_boundary() holds no other session: prefill_group and multi-session verify_cohort refuse such members (the
    // scheduler runs them alone). Text sessions are unchanged. Not while the session has an open window or a chunk in
    // flight; destroy_session drops them.
    void set_rotary_rows(std::span<const std::array<std::int64_t, 3>> positions, const std::array<std::uint8_t, 32>& axis,
                         std::uint64_t until);
    void set_image_rows(const std::uint16_t* rows, std::uint64_t total_rows, std::uint32_t width,
                        std::span<const cuda_core::ImageRowSplice::Span> spans, std::uint32_t token);
    void set_rotary_rows(SessionId session, std::span<const std::array<std::int64_t, 3>> positions,
                         const std::array<std::uint8_t, 32>& axis, std::uint64_t until);
    void set_image_rows(SessionId session, const std::uint16_t* rows, std::uint64_t total_rows, std::uint32_t width,
                        std::span<const cuda_core::ImageRowSplice::Span> spans, std::uint32_t token);
    // One past the last KV row of the session under image prompt overrides (0: none bound): rows from here are native.
    [[nodiscard]] std::uint64_t image_boundary(SessionId session) const;
    // Drops the session's image state whatever its window state (after a stream sync); the fallback of a failed clear,
    // so a reused session never inherits image rows or a gathered table.
    void drop_image(SessionId session) noexcept;
    // Device bytes the image hooks of one session allocate: `image_rows` provided rows, plus the gathered rotary table
    // when `rotary` (a multi-axis plan). Admission counts them on top of the session's own bytes.
    [[nodiscard]] std::uint64_t image_bytes(std::uint64_t image_rows, bool rotary) const;

    // Decode step (Config::decode): computes rows [position, position + rows) of the session, 1 <= rows <= 8,
    // and their next-token logits. position must equal the session length (run()'s position plus the
    // rows of earlier steps); MTP cache rows are not advanced by step().
    StepResult step(const std::uint32_t* tokens, std::uint32_t rows, std::uint64_t position, bool want_logits = false);
    // Verify window: as step() but leaves the window open; commit(keep) then keeps rows [position, position + keep)
    // (1 <= keep <= rows) and rolls the GDN recurrent/conv, PLE conv and n-gram state back to that row. The session
    // length becomes position + keep. step() = verify() + commit(rows).
    StepResult verify(const std::uint32_t* tokens, std::uint32_t rows, std::uint64_t position, bool want_logits = false);
    void commit(std::uint32_t keep);
    // MTP draft chain (Config::decode + sidecar) after the committed rows: from (h_{L-1}, pending) at position L-1,
    // up to `depth` (<= 7) drafts for positions L+1 ..; stops after the first draft whose probability is below
    // min_probability. Draft arithmetic is free (it only picks what the exact verify checks).
    Draft draft(std::uint32_t pending, std::uint32_t depth, float min_probability);

    // ---- multi-session decode (Config::decode)
    // A new session (fresh state, length 0): allocates session_bytes_at(P) = ~P * 31.6 KB + 0.23 GB of device memory
    // (P = Config::session_positions, else max_positions; or `positions`).
    SessionId create_session();
    SessionId create_session(std::uint64_t positions);
    void destroy_session(SessionId session);        // not session 0; drops the graphs that captured it
    // New position buffers of 1..max_positions for an idle session (session 0 too): its state is discarded (length 0)
    // and the graphs that captured it are dropped. Every write past capacity() is refused (run, chunks, verify, drafts).
    void reserve_session(SessionId session, std::uint64_t positions);
    [[nodiscard]] std::uint64_t capacity(SessionId session) const;
    [[nodiscard]] std::uint64_t session_bytes() const;  // device bytes of session 0's state
    [[nodiscard]] std::uint64_t session_bytes(SessionId session) const;
    [[nodiscard]] std::uint64_t session_bytes_at(std::uint64_t positions) const;  // exact bytes a session of P allocates
    [[nodiscard]] std::uint64_t length(SessionId session) const;
    // Component-major rows: 12 KV arrays (count * 1024 BF16 each), 12 raw-index arrays
    // (count * 128 BF16 each), then MTP KV and raw index when a sidecar is loaded.
    // At an intermediate prefill boundary P < position, all MTP pairs [0,P) are complete.
    // At the final prefill boundary, the last MTP pair is not yet written.
    [[nodiscard]] std::uint64_t row_bytes() const;
    // Fixed layout: current GDN matrices (FP32), GDN conv (BF16), PLE conv (BF16),
    // ngram[2] (uint32). No padding, pooled keys, held row or decode-window scratch.
    [[nodiscard]] std::uint64_t fixed_bytes() const;
    // Synchronous copies on a dedicated stream; no open window or chunk in this session.
    // Destinations and import sources may be pinned host or device pointers (UVA).
    void export_rows(SessionId session, std::uint64_t first, std::uint64_t count, void* dst);
    void export_fixed(SessionId session, void* dst);
    // One producer fence and one completion fence for all requested destinations.
    // Segments may omit already cached rows; fixed_dst may be null.
    void export_segments(SessionId session, const std::vector<RowSegment>& segments, void* fixed_dst);
    // Segments must cover [0,length) in order. Resume prefill with at least one row;
    // the caller must ensure the MTP boundary pair belongs to the resumed prompt.
    void import_state(SessionId session, std::uint64_t length, const std::vector<RowSegment>& segments, const void* fixed,
                      std::uint64_t source_target = 0);
    // run() into a session (the same computation; the implicit-session run() is run(0, ...)).
    Timing run(SessionId session, const std::vector<std::uint32_t>& tokens, std::uint64_t position, const Sink& sink,
               const RunOptions& options = {});
    // Prefill of rows [from, from + n) of a decode session (Config::export_state == false), n = min(max_rows, position -
    // from, block capacity): one block, so a scheduler can interleave decode windows between the chunks. from == 0
    // starts a fresh state; otherwise from must equal the session length. After the chunk reaching `position` the
    // session is as after run(tokens, position) (same bits: the profile does not depend on the row blocking).
    // Returns the new length.
    std::uint64_t prefill_chunk(SessionId session, const std::vector<std::uint32_t>& tokens, std::uint64_t position,
                                std::uint64_t from, std::uint32_t max_rows);
    // Independent prompt chunks using the same prefill kernel form as their solo calls.
    [[nodiscard]] serve::PrefillGroupCapacity prefill_group_capacity(std::uint32_t member_rows) const noexcept;
    [[nodiscard]] std::uint32_t prefill_group_rows(std::uint32_t member_rows = 1U) const noexcept;
    void prefill_group(std::span<const PrefillMember> members);
    // Prefill overlap (decode-first serving): a second set of block buffers and its own stream, so a prefill chunk of a
    // session that is in no window computes concurrently with the decode windows of the others (nothing is shared:
    // exactness holds). max_rows: the largest overlapped chunk. prefill_chunk_async enqueues one chunk (as
    // prefill_chunk, without waiting); prefill_wait() waits for it, sets the session length and returns the chunk's GPU
    // time. One chunk in flight at a time; the session can do nothing else until prefill_wait().
    void enable_prefill_overlap(std::uint32_t max_rows);
    [[nodiscard]] bool prefill_overlap() const;
    [[nodiscard]] std::uint32_t prefill_overlap_rows() const;
    void prefill_chunk_async(SessionId session, const std::vector<std::uint32_t>& tokens, std::uint64_t position,
                             std::uint64_t from, std::uint32_t max_rows);
    PrefillChunk prefill_wait();
    // Non-blocking completion check of the chunk in flight (cudaEventQuery): nullopt while it runs (the session stays
    // excluded; decode windows of the other sessions may keep running), else finalized as prefill_wait().
    std::optional<PrefillChunk> prefill_poll();
    [[nodiscard]] bool prefill_pending() const;
    [[nodiscard]] std::uint32_t window_capacity() const;

    // Cohort verify window: session-major, up to 16 rows per session and window_capacity() total;
    // above eight rows the row-independent families run on padded projection tiles. The
    // row-independent families (dense A8, HC, router, shared expert, routed MoE, LM head, argmax) run once over all rows;
    // GDN cores, QSA attention, PLE tails and conv histories run per session on its own state and positions. Every row's
    // bits equal the same session's verify() alone. Results are per cohort entry. commit_cohort(keep[i]) (1 <= keep[i] <=
    // rows[i], same order) must follow before any other run/verify/draft; each session rolls back as commit() does.
    // keep[i] == 0 undoes the window for that session exactly (its state is as before verify_cohort). Each entry's
    // position must equal its session's length (> 0: prefilled). A failure inside verify_cohort/commit_cohort leaves the
    // affected sessions at length 0 (a new prefill is needed); per-row failures come back as StepResult::ok == false.
    std::vector<StepResult> verify_cohort(const std::vector<CohortRows>& cohort, bool want_logits = false);
    void commit_cohort(const std::vector<std::uint32_t>& keep);
    // Drops an open cohort window after a failure: its sessions are left needing a new prefill (length 0).
    void abort_cohort() noexcept;
    Draft draft(SessionId session, std::uint32_t pending, std::uint32_t depth, float min_probability);
    // The draft chains of several sessions batched by step: step k of every chain still running (depth > k) is one
    // multi-row MTP forward (HC mixes, q/k/v/o, router, shared expert, draft head once over the rows); the MTP cache rows,
    // draft attention (each session's MTP KV/index/pooled cache and position), routed Q8 experts and the selection run per
    // session. Every chain equals draft(session, ...) bit for bit (tokens and probabilities). Results in request order.
    std::vector<Draft> draft_cohort(const std::vector<DraftRequest>& requests);
    // Config::defer_prompt_mtp: true while the session's prompt MTP rows are still to be computed. They only feed draft
    // chains, so a caller may verify the pending token alone (no draft) first. Every reader of those rows (draft,
    // draft_cohort, row export, snapshots) and every prefill that reuses the block buffers computes them first;
    // a fresh prefill, an import, a resize or a destroy of the session discards them.
    bool mtp_deferred(SessionId session) const;
    // Enqueues the session's deferred MTP rows on the engine stream (no host wait); no-op when none are deferred.
    void mtp_settle(SessionId session);
    // CUDA graphs of the verify windows (default: on unless STRIX_QRTX_GRAPHS=0). Graphs are keyed by the cohort layout
    // (session, rows, GDN buffer parity per entry), one eager warm-up per key first, LRU-capped (STRIX_QRTX_GRAPH_CACHE).
    void set_graphs(bool on);
    // Descriptor-table graphs (default on unless STRIX_QRTX_GRAPH_TABLE=0): keyed by rows per entry only; the sessions'
    // GDN/conv/PLE buffers and GDN parity are read from a per-segment device table written before each replay.
    void set_graph_table(bool on);
    // Multi-segment cores (default on unless STRIX_QRTX_MULTISEG=0): in a window of >= 2 sessions every GDN core step and QSA
    // core step is one launch across the sessions (each block one session's head / row set, the same per-row arithmetic),
    // instead of one launch per session.
    void set_multiseg(bool on);
    void set_graph_cap(std::size_t cap);            // LRU cap (>= 1); evicts down to it now
    [[nodiscard]] std::string graph_stats() const;
    // Single-session draft() chains since load (JSON): chains, steps launched / kept, host turns ("second": segments after
    // the first), split chains, host wall ms, graph captures / replays, histogram of kept drafts
    // (strix/mtp_draft_split.hpp). Receipt counters only.
    [[nodiscard]] std::string draft_stats() const;
    [[nodiscard]] GraphCounters graph_counters() const;
    [[nodiscard]] std::uint32_t max_positions() const;
    [[nodiscard]] std::uint32_t hidden_size() const noexcept;  // the language model width of this build's shape
    [[nodiscard]] std::uint32_t layer_count() const noexcept;
    [[nodiscard]] std::uint32_t stream_count() const noexcept;
    [[nodiscard]] std::uint32_t vocab_size() const noexcept;
    [[nodiscard]] ResidentTable embed_table() const;
    [[nodiscard]] ResidentTable head_table() const;
    // Attach or clear a session's tap observer (nullptr detaches). Drops cached decode graphs for that session so
    // graphs captured with/without taps never alias across observers. Not while a window or chunk is in flight.
    void set_tap_observer(SessionId session, TapObserver* observer);
    void set_tap_observer(TapObserver* observer) { set_tap_observer(0, observer); }
    [[nodiscard]] bool has_mtp() const;

    // Diagnostics for the bitwise gates: the wide residual rows after layer 47 of the last run (BF16 [rows][10240]).
    [[nodiscard]] std::string describe() const;
    // Residency: the decision JSON (mode, reason, pool, slots, positions) and, tiered only, the receipt JSON (hit rate,
    // promotions, host time); the receipt of a fully resident engine is {"expert_residency":"full"}.
    [[nodiscard]] bool tiered() const;
    [[nodiscard]] std::string residency_json() const;
    [[nodiscard]] std::string residency_receipt_json() const;
    // Routed-MoE window rows: {"requested","effective","reason","real_row_windows","padding_rows_skipped",
    // "padded_windows"} - windows counted at verify_cohort (eager and graph replays alike), 9..15-row windows only.
    [[nodiscard]] std::string moe_rows_receipt_json() const;
    // What the cohort's window cost model keys on (qwen_cohort_plan.hpp WideProfile): the routed-MoE window rows applied,
    // the declared weight pack id and whether some layer's routed experts run the native MoE path.
    [[nodiscard]] MoeRowsPolicy moe_rows() const;
    [[nodiscard]] std::string_view weight_pack_id() const;
    [[nodiscard]] bool native_experts() const;
    // Resolved card budget (tiered or an explicit cap, including full mode; 0 = full mode without an explicit cap) and the
    // device bytes it holds once loaded (measured): a server admits sessions against budget - engine bytes.
    [[nodiscard]] std::uint64_t card_budget_bytes() const;
    [[nodiscard]] std::uint64_t engine_device_bytes() const;
    [[nodiscard]] qwen_route::Identity numerical_identity() const;
    [[nodiscard]] qwen_route::Policy route_storage_policy() const;
    // No window/chunk in flight. Armed MTP includes committed predictor pairs and
    // retained pooled bytes; shared draft/window scratch is overwritten before use.
    // Includes canonical KV/index, GDN matrices,
    // histories, ngram, held row and length; excludes derived pooled caches.
    CanonicalState capture_canonical(SessionId session = 0);
    void restore_canonical(const CanonicalState&, SessionId session = 0);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace strix::cuda::qwen_prefill
