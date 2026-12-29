#pragma once
// Qwen3.8-27B dense family (`qwen35`) on one CUDA device: reusable engine over the shared cuda_core kernels.
// Home: specific (model layer composition); every arithmetic kernel lives in src/cuda_core (shared).
//
// Drafting contract (Gemma-style target):
//   forward_rows(tokens[R]) runs R rows at positions committed() .. committed()+R-1 and leaves per-row logits / argmax /
//   post-final-norm hidden on the device. NOTHING is committed: the GDN recurrent state and conv state are written to a
//   shadow copy, the KV rows are written past the committed length. commit(k) then accepts the first k rows of the LAST
//   window (0..R): k == R flips the state parity (free); 0 < k < R re-applies the first k rows of the window to the
//   pre-window state in one state pass (the window's per-row GDN inputs are kept on the device); k == 0 discards.
//   Rows 1..R are bitwise equal to row-by-row decode (every reduction order is independent of the row count).
#include <cstdint>
#include <cstdio>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include <cuda_runtime.h>

#include "strix/cuda/core/nvfp4_tile.hpp"
#include "strix/cuda_core/attention_policy.hpp"
#include "strix/cuda_core/dense.hpp"
#include "strix/model_data/qwen3_8_27b.hpp"
#include "strix/cuda_core/operand_cache_plan.hpp"
#include "strix/qwen35/config.hpp"
#include "strix/qwen35/layer_capture.hpp"
#include "strix/qwen35/cuda_weight_source.hpp"
#include "strix/split_k_policy.hpp"
#include "strix/qwen35/engine_types.hpp"
#include "strix/spec/verify/tree_window.hpp"

namespace strix::spec { class DraftRows; }

namespace strix::qwen35 {

enum class PackFormat : std::uint8_t { bf16, q8_0 };
// Prefill arithmetic policy for CudaEngine::prefill (the large-M path). exact: dense on the large-M tensor-core GEMM with the decode
// reduction order + decode attention in 32-row windows + sequential GDN: bitwise equal to forward_rows windows + commit.
// flash: exact dense, causal flash attention (bf16 P, online softmax; FAST attention, differs from decode attention).
// fast: flash + activation split of ONE bf16 term (mma1; nvfp4 weights are unchanged: their activation is f16 already).
// fast2: flash + two bf16 terms (mma2).
// fast8: fast + nvfp4 weights on the e4m3 x e4m3 mma (activation per-row e4m3, weight e2m1*e4m3 rounded to e4m3): TURBO/FAST, quality-gated.
// fast4: fast + nvfp4 weights on the block-scaled e2m1 x e2m1 mma (activation per-row NVFP4: row scale, e4m3 per 16, e2m1), gate and
//        up fused (strix/cuda/core/nvfp4_tile.hpp, nvfp4-tile-mma-f32-v1): W4A4 FAST, quality-gated, opt-in only.
enum class PrefillArith : std::uint8_t { exact, flash, fast, fast2, fast8, fast4 };
[[nodiscard]] const char* prefill_arith_name(PrefillArith a);
// GDN delta rule of the large-M prefill (non-exact prefill policies only; the exact policy keeps the decode windows):
//   serial  = the decode recurrence row by row (gdn.hpp gdn_prefill_layer), bitwise equal to the windows.
//   chunk16 = FAST gdn-chunk16-f32-v1 (strix/cuda_core/gdn_chunk.hpp): 16-row chunks, FP32, all SMs; bits differ (identity
//             suffix -gdnc16), opt-in until its logit gate passes.
//   chunk16tc = FAST gdn-chunk16-tf32-v2: the same chunks and workspace, the sequential scan on TF32 tensor cores with the FP32
//             state in accumulator registers (identity suffix -gdnc16t2, its own gate).
enum class PrefillGdn : std::uint8_t { serial, chunk16, chunk16tc };
// CLI / option spelling of PrefillGdn ("serial" | "chunk16" | "chunk16tc"); anything else is rejected, never mapped to a default.
[[nodiscard]] inline PrefillGdn parse_prefill_gdn(const std::string& s) {
    if (s == "serial") return PrefillGdn::serial;
    if (s == "chunk16") return PrefillGdn::chunk16;
    if (s == "chunk16tc") return PrefillGdn::chunk16tc;
    throw std::invalid_argument("--prefill-gdn expects serial|chunk16|chunk16tc, got '" + s + "'");
}
// FFN hidden rows H = silu(gate) * up of the FAST4 large-M prefill, between the fused gate/up GEMM and the down quantiser:
//   f32  = FP32 rows (nvfp4-tile-mma-f32-v1 as gated with fast4).
//   bf16 = FAST nvfp4-tile-h16-v1: the glu epilogue rounds each FP32 product to BF16 (RNE) and the down operand is quantised from
//          those rows (same quantiser rule on the exact widening): half the H bytes written and read; identity suffix -h16.
// Acts only under prefill_arith fast4 with NVFP4 gate / up / down weights; ignored (and not in the identity) otherwise.
enum class PrefillHid : std::uint8_t { f32, bf16 };
[[nodiscard]] inline PrefillHid parse_prefill_hid(const std::string& s) {
    if (s == "f32") return PrefillHid::f32;
    if (s == "bf16") return PrefillHid::bf16;
    throw std::invalid_argument("--prefill-hid expects f32|bf16, got '" + s + "'");
}
// The ONE spelling table of each enum lever for the profile applier (strix/profiles/qwen_dense_cuda.hpp apply() finds these by
// argument-dependent lookup on the option's type): a resolved value is converted exactly as the per-lever CLI option would be.
[[nodiscard]] inline PrefillGdn parse_lever_value(PrefillGdn, const std::string& s) { return parse_prefill_gdn(s); }
[[nodiscard]] inline PrefillHid parse_lever_value(PrefillHid, const std::string& s) { return parse_prefill_hid(s); }
// CLI spelling of EngineOptions::prefill_norm_fold ("on" | "off"); anything else is rejected.
[[nodiscard]] inline bool parse_prefill_norm_fold(const std::string& s) {
    if (s == "on") return true;
    if (s == "off") return false;
    throw std::invalid_argument("--prefill-norm-fold expects on|off, got '" + s + "'");
}
// CLI spelling of EngineOptions::prefill_tile_feed ("bulk" | "lsu", nvfp4::tile::parse_feed); anything else is rejected.
[[nodiscard]] inline cuda::core::nvfp4::tile::Feed parse_prefill_tile_feed(const std::string& s) {
    cuda::core::nvfp4::tile::Feed f{};
    if (cuda::core::nvfp4::tile::parse_feed(s.c_str(), &f)) return f;
    throw std::invalid_argument("--prefill-tile-feed expects bulk|lsu, got '" + s + "'");
}

struct EngineOptions {
    cuda_core::DenseArith dense_arithmetic = cuda_core::dense_arith();
    std::uint32_t max_positions = 4096;  // KV capacity per attention layer (and for the MTP layer)
    bool use_graphs = true;              // CUDA graph per (rows, logits mode)
    bool multi_gemv = true;              // one launch for GEMVs sharing x (q|k|v, qkv|z|beta|alpha); bitwise equal either way
    bool pdl = false;                    // experimental, default off: programmatic dependent launch + weight L2 prefetch between kernels
    bool load_mtp = true;                // read blk.<layers> (MTP) tensors when present
    bool quiet = false;
    // TURBO levers (default off = exact BF16/q8_0 identity). Each lever is individually switchable.
    TurboWeights turbo_weights = TurboWeights::off;
    std::uint32_t turbo_bits = 4;   // 4 = NVFP4 (3/2 later)
    bool turbo_lm_head = true;      // onfly: lm_head follows the source (true) or stays BF16 (false)
    // multi_gemv (above) is also the TURBO multi-launch lever.
    // Large-M prefill (CudaEngine::prefill). Default exact = bitwise equal to the windowed path.
    PrefillArith prefill_arith = PrefillArith::exact;
    bool prefill_allocation = false;  // FAST/TURBO CLI opt-in to the packbits projection allowlist
    PrefillGdn prefill_gdn = PrefillGdn::serial;  // ignored (and not in the identity) under prefill_arith exact
    PrefillHid prefill_hid = PrefillHid::f32;     // FAST4 FFN hidden rows (see PrefillHid); ignored unless prefill_arith fast4
    // FAST4 only: the hidden RMSNorms (attn / post) and, on the chunked GDN path, the gated RMSNorm of the ssm_out input are folded
    // into the A-operand quantiser (cuda_core dense_big_norm_split4 / dense_big_gated_norm_split4), so no f32 normalised rows are
    // written and re-read. Bitwise equal to norm + quantise (no identity suffix); a non-FAST4 consumer gets the f32 rows materialised
    // on demand. Default on: identity PASS + strict A/B x3 on the device for the hidden fold (8K FAST4 + chunk16 -4.4 %);
    // --prefill-norm-fold off is the rollback.
    bool prefill_norm_fold = true;
    // FAST4 only: stage feed of the tile GEMMs (cuda/core nvfp4_tile Feed). bulk = one producer warpgroup with 1-D bulk copies
    // into an mbarrier ring; lsu = every thread's cp.async + one CTA barrier per stage. Same bits (no identity suffix).
    // Default lsu preserves the incumbent kernel; opt in to the measured operator-level bulk feed with --prefill-tile-feed bulk.
    // End-to-end prefill validation is still required before a default switch.
    cuda::core::nvfp4::tile::Feed prefill_tile_feed = cuda::core::nvfp4::tile::kDefaultFeed;
    std::uint32_t prefill_chunk = 2048;  // rows per large-M chunk (multiple of 128, <= 8192); buffers are allocated on first use
    // Wave-aligned steps (strix/wave_fit.hpp, scheduling only, bitwise): prompts of >= this many tokens step by the largest
    // rows <= prefill_chunk whose flash grid fills whole waves (4096 -> 3968 on 188 SMs: flash +16 % at 128K, bench). 0 = off
    // (opt-in until the 128K/256K wall ABAB; then the measured crossover becomes the default).
    std::uint32_t prefill_wave_min_tokens = 0;
    std::uint32_t prefill_slots = 2;     // chunks in flight (1..2): 2 overlaps the sequential GDN kernel of one chunk with the GEMMs of the next
    // bounded submission (cuda_core/submit_window.hpp): the host queues at most this many chunks ahead of the GPU (waits on
    // chunk i - N before queuing chunk i). Scheduling only, bitwise. 0 = unbounded (whole prefill queued before one sync).
    std::uint32_t prefill_inflight = 3;
    std::uint32_t prefill_ramp = 0;      // > 0: first chunks grow ramp, 2*ramp, ... (< prefill_chunk) from idle; 0 = off
    bool prefill_big = true;             // false: prefill() runs forward_rows windows of 32 + commit (reference / fallback)
    // Long-context prefill attention (non-exact prefill policies only; the exact policy keeps attention_decode).
    // flash_pipe: shared-memory pipeline of the flash kernel (scheduling only, bitwise equal across pipes).
    cuda_core::FlashPipe flash_pipe = cuda_core::FlashPipe::pad2;
    // flash_tail: wave-tail split of the flash grid (scheduling only, bitwise equal; measured +4.5 % flash at 4096-row chunks). off = old grid.
    cuda_core::FlashTail flash_tail = cuda_core::FlashTail::split;
    // attn8: e4m3 flash attention over an e4m3 shadow of the KV cache (bit-changing, own identity suffix "-a8"; FAST gate required).
    bool prefill_attn8 = false;
    // decode_attn8: decode / verify attention on e4m3 tensor cores over the same e4m3 shadow (cuda_core attention_decode8; FAST class
    // d8, bit-changing vs BF16 attention_decode, own identity suffix "-d8"; opt-in until its quality gate passes). Main session only.
    bool decode_attn8 = false;
    // decode_nvfp4 (--kv nvfp4): decode / verify attention over an NVFP4 shadow of the BF16 cache (cuda_core attention_decode_nvfp4 through
    // attention_decode_kv; values of kv-nvfp4-g16-row-pow2-v1, first / last 256 keys from BF16; FAST class kq4, bit-changing, own identity
    // suffix "-kq4"; explicit only until its quality gate names a tier). Main session only; exclusive with decode_attn8.
    bool decode_nvfp4 = false;
    // decode_int4 (--kv int4): the Int4G16 trait of the same shadow writer / split-K reader (values of kv-shadow-i4g16-v1, the HIP
    // Form::i4 shadow; signed nibbles x half scale per 16 features); identity suffix "-ki4"; exclusive with decode_nvfp4 / decode_attn8.
    bool decode_int4 = false;
    bool nvfp4_rne = false;  // scale policy of the NVFP4 shadow when enabled (--kv nvfp4-rne; default false = pow2 scales)
    bool qual_null_order = false;  // gate control: swap the final two warp partials of output RMSNorm
    bool dense_activation = false;  // narrow MMA for selected trunk-window projections
    // Resident expanded prefill operands (strix/cuda_core/operand_cache_plan.hpp, shared dense_big core): each NVFP4 / q8_0 weight
    // is expanded into its MMA operand once per engine instead of once per chunk, slot and request. Bitwise neutral (same bytes,
    // same kernel). auto = FAST8 e4m3 operands only (the measured per-call cost), on = also the exact f16 / q8 operands; both
    // under free VRAM - max(4 GiB, 10 % total) and prefill_operand_cache_cap_mib (0 = no cap). off = per-call expansion.
    cuda_core::operand_cache::Mode prefill_operand_cache = cuda_core::operand_cache::Mode::automatic;
    std::uint32_t prefill_operand_cache_cap_mib = 0;
    // NVFP4 GEMV split-K policy (strix/split_k_policy.hpp; resolved by the profile resolver strix/profiles/qwen_dense_cuda.hpp, lever split_k): exact = target
    // 1000 (today's bits); fast = FAST nvfp4-splitk-fast-v1 (per-shape targets for the device, identity suffix "-skf1").
    // Per-engine plan bound to the weights at init. The "-skf1" suffix names the request; on a device without FAST rows the bits
    // are EXACT (print_split_policy reports the effective policy and the device key).
    split_k::Profile nvfp4_split = split_k::Profile::exact;
    int capture_layer_index = no_capture;  // zero-based decoder output, before the next or final norm
};

// Named identity of the arithmetic + weight source; also the prefix-cache key (caches never mix identities).
[[nodiscard]] inline std::string engine_identity(const EngineOptions& o) {
    static const char* names[] = {"fp32", "mma3", "mma2", "mma1"};
    static const char* pf_names[] = {"exact", "flash", "fast", "fast2", "fast8", "fast4"};
    const std::string a = names[static_cast<unsigned>(o.dense_arithmetic)];
    // a non-exact prefill policy is a different arithmetic identity (prefix caches never mix them)
    // decode_attn8 changes the decode bits and so every later K/V row: its own suffix (FAST class d8, never an exact identity)
    namespace narrow = strix::model_data::qwen3_8_27b::profile::dense_activation;
    const std::string narrow_id = o.dense_activation
        ? "-dense-window-v1-" + std::string(narrow::attention_output) + "-" + std::string(narrow::recurrent_output) +
            "-" + std::string(narrow::ffn_down)
        : std::string();
    const std::string pf = (o.prefill_arith == PrefillArith::exact
        ? std::string()
        : std::string("-pf-") + pf_names[static_cast<unsigned>(o.prefill_arith)] + (o.prefill_attn8 ? "-a8" : "") +
              (o.prefill_gdn == PrefillGdn::chunk16 ? "-gdnc16" : o.prefill_gdn == PrefillGdn::chunk16tc ? "-gdnc16t2" : "") +
              (o.prefill_arith == PrefillArith::fast4 && o.prefill_hid == PrefillHid::bf16 ? "-h16" : "")) +
          (o.decode_attn8 ? "-d8" : "") + (o.decode_nvfp4 ? (o.nvfp4_rne ? "-kq4-rne" : "-kq4") : "") + (o.decode_int4 ? "-ki4" : "") + narrow_id + (o.qual_null_order ? "-null-rms-v1" : "");
    if (o.turbo_weights == TurboWeights::off) return "qwen35-cuda-exact-" + a + "-v1" + pf;
    // the FAST split policy changes the NVFP4 GEMV summation order (decode, verify and the exact prefill's split ranges)
    const std::string sk = o.nvfp4_split == split_k::Profile::fast ? "-skf1" : "";
    if (o.turbo_weights == TurboWeights::native) return "qwen35-turbo-native-" + a + "-v1" + pf + sk;
    // converted packs hold the onfly bytes: same arithmetic identity as onfly (prefix caches may be shared)
    return "qwen35-turbo-nvfp4-onfly-rtn16-v2-retained-" + a + (o.turbo_lm_head ? "" : "-lmhead-bf16") + pf + sk;
}
// Diagnostic route key. The numerical cache identity remains independent of draft and graph scheduling.
[[nodiscard]] inline std::string effective_route_key(const EngineOptions& o, std::string_view draft) {
    const char* decode = o.decode_int4 ? "int4" : o.decode_nvfp4 ? (o.nvfp4_rne ? "nvfp4-rne" : "nvfp4")
                       : o.decode_attn8 ? "fp8" : "bf16";
    return engine_identity(o) + "/prefill_kv=" +
           (o.prefill_attn8 && o.prefill_arith != PrefillArith::exact ? "fp8" : "bf16") +
           "/decode_kv=" + decode + "/draft=" + std::string(draft) + "/graphs=" + (o.use_graphs ? "on" : "off");
}
// Writes the onfly NVFP4 weights of the BF16 gguf `src` as a converted pack at `out` (use with TurboWeights::converted). Returns bytes.
std::uint64_t save_converted_pack(const std::string& src, const std::string& out, const EngineOptions& opt);
// Effective-config text (identity, prefix-cache key, every lever).
void print_effective_config(const EngineOptions& o, const char* dense_arith, std::FILE* f);
// The "  split-k:" line of the effective config: the split policy the device really runs (identity, SM count, compute
// capability); FAST requested on a device without rows prints "FAST requested, bits EXACT". Turbo weights only.
void print_split_policy(const EngineOptions& o, std::FILE* f);

// Outputs of the last forward (device pointers, valid until the next forward on this engine).
struct RowsOut {
    const float* logits = nullptr;    // [rows][vocab] (all) or [1][vocab] (last), null for none
    const std::uint32_t* top = nullptr;  // [rows] argmax (lowest index on ties) (all) or [1] (last)
    const float* hidden_post = nullptr;  // [rows][hidden] after the final norm (always)
    const float* hidden_pre = nullptr;   // [rows][hidden] residual stream before the final norm
};

// Multi-session decode (slots): one batch = groups; a group is `rows` consecutive rows of ONE session slot (1 = a decode lane,
// more = a verify / prefill window). Total rows over all groups <= 32.
struct SlotRows {
    std::uint32_t slot = 0;
    std::uint32_t rows = 1;
};

class CudaEngine {
public:
    static constexpr bool stream_ordered_commit = true;
    using Rows = RowsOut;  // shared MtpChain binding (strix/spec/mtp_chain.hpp)
    using LogitRows = qwen35::LogitRows;
    ~CudaEngine();
    CudaEngine(const CudaEngine&) = delete;
    CudaEngine& operator=(const CudaEngine&) = delete;

    static std::unique_ptr<CudaEngine> from_gguf(const std::string& path, const EngineOptions& opt);
    // Real dimensions of `cfg` (defaults = Qwen3.8-27B) with weights generated on the device by a counter-based RNG
    // (deterministic in seed, scaled so activations stay finite). No disk. Timing equals the real model (memory bound).
    static std::unique_ptr<CudaEngine> synthetic(const Config& cfg, PackFormat pack, const EngineOptions& opt,
                                                 std::uint64_t seed);

    [[nodiscard]] const Config& config() const;
    [[nodiscard]] const EngineOptions& options() const;
    [[nodiscard]] std::string identity() const;  // engine_identity(options(), current dense arith)
    [[nodiscard]] std::uint32_t nvfp4_tensors() const;  // number of tensors stored as NVFP4
    [[nodiscard]] bool has_mtp() const;
    [[nodiscard]] cudaStream_t stream() const;
    [[nodiscard]] std::uint32_t committed() const;             // committed sequence length
    [[nodiscard]] std::uint64_t weight_bytes() const;          // bytes read per pass by the trunk + lm_head
    [[nodiscard]] std::uint64_t state_bytes_per_pass() const;  // GDN state read + write per pass

    void reset();  // committed length 0, all recurrent state zero, window discarded

    // rows 1..32 (cuda_core::kMaxShortRows). tokens: host array. Async on stream(); read outputs after synchronizing.
    RowsOut forward_rows(const std::uint32_t* tokens, std::uint32_t rows, LogitRows want = LogitRows::all);
    // One-step-ahead greedy feed: forward_rows of ONE row whose token id is the argmax the previous main-session window
    // left in its top[src_row] (src_row < that window's top rows: rows for LogitRows::all, 1 for last), read on the device
    // by the same FedRows input scatter as forward_rows_fed. The window's device inputs (ids, position, padding) and graph
    // key are byte-identical to forward_rows(&id, 1, want), so its outputs are bitwise those of the host-fed window. The
    // host enqueues step i + 1 (after commit(1) of step i) before it waits for token i (read_top_async / read_top_wait).
    RowsOut forward_top_fed(std::uint32_t src_row = 0, LogitRows want = LogitRows::last);
    // Async top read-back: read_top_async queues the copy of o.top[0..rows) to pinned staging `stage` (< kTopStages) and
    // returns; read_top_wait(stage, rows, host) waits for THAT copy only (not for work queued after it) and fills host.
    static constexpr std::uint32_t kTopStages = 2;
    void read_top_async(const RowsOut& o, std::uint32_t rows, std::uint32_t stage);
    void read_top_wait(std::uint32_t stage, std::uint32_t rows, std::uint32_t* host);
    // Opt-in fixed-key CUDA Program for one linear MMA3/BF16-KV decode row.
    void prepare_step_program();
    RowsOut forward_step_program(std::uint32_t token);
    // Prefill n tokens (any n >= 1) at positions committed() .. committed()+n-1 and COMMIT them (same committed state as forward_rows
    // windows + commit(rows) under PrefillArith::exact). Returns the logits / argmax / hidden of the LAST token (want = last; none
    // skips the lm_head). Runs the large-M tensor-core path in chunks of options().prefill_chunk rows; falls back to windows when
    // prefill_big is off, dense arith is fp32 or a weight shape is unsupported. Synchronises the host at the end (own streams); no CUDA graphs.
    // rows_out (device, [n][hidden] floats, optional): receives EVERY row's hidden in prompt order, the final-norm output
    // (RowsOut::hidden_post convention) or with rows_pre the final residual (hidden_pre): what an MTP chain needs to fill its
    // K/V over a long prompt (strix/qwen35/cuda_spec.hpp SpecEngine::prefill_big). Complete when prefill() returns.
    RowsOut prefill(const std::uint32_t* tokens, std::uint32_t n, LogitRows want = LogitRows::last, float* rows_out = nullptr,
                    bool rows_pre = false);
    [[nodiscard]] bool prefill_is_big() const;  // whether prefill() takes the large-M path for this engine
    // Admission of the large-M route for an n-token prompt, BEFORE any prompt state changes: the shape / policy checks of
    // prefill_is_big(), then the per-slot workspace (activations, EXACT attention scratch, GEMM reserve) of
    // min(prefill_slots, chunks) slots is allocated and must leave `headroom_bytes` of device memory free (one slot when two
    // do not fit). Declined: nothing stays allocated by it and prefill() runs its windows fallback until an admission
    // succeeds. Without a call prefill() behaves as before (no budget check).
    struct PrefillAdmission {
        bool admitted = false;
        std::string reason;                          // decline reason (empty when admitted)
        std::uint32_t slots = 0, slots_wanted = 0;   // admitted slots / what the chunk plan wanted
        std::uint32_t fallback_rows = 0;             // rows per window of prefill()'s own fallback
        std::uint64_t workspace_bytes = 0;           // device memory this admission newly took
        std::uint64_t free_bytes = 0;                // device memory free after it
    };
    PrefillAdmission admit_prefill(std::uint32_t n, std::uint64_t headroom_bytes);
    // Accepts the first k rows of the last forward_rows window (0 <= k <= rows). Async on stream().
    void commit(std::uint32_t k);
    // Token tree (strix/spec/tree_window.hpp): the rows of `tree` (tokens[tree.rows]) in one window; each row gets the bits a
    // linear window of its own path gives (EXACT). Accept with commit_path (commit(k) refuses a tree window). Async on stream().
    [[nodiscard]] bool supports_tree_kv() const;
    RowsOut forward_tree(const std::uint32_t* tokens, const strix::spec::TreeWindow& tree, LogitRows want = LogitRows::all);
    void commit_path(const strix::spec::PathCommit& pc);

    // MTP layer (single full-attention block with its own KV; positions are explicit, no hidden state to commit).
    // Row r runs at position pos0 + r with input token next_tokens[r] (the token FOLLOWING the hidden's position) and
    // hidden_dev[r] = the trunk hidden of position pos0 + r (use RowsOut::hidden_post or hidden_pre: the convention is the
    // caller's choice). Rows are causal inside the call; earlier positions must have been written by earlier calls.
    struct MtpOut {
        const float* logits = nullptr;  // [rows][vocab]
        const std::uint32_t* top = nullptr;
        const float* hidden_pre = nullptr;   // MTP block output before mtp.norm (feed back for chains, convention 'pre')
        const float* hidden_post = nullptr;  // after mtp.norm
        std::uint32_t logits_rows = 0;
    };
    void read_mtp_logits(const MtpOut& out, std::uint32_t row, std::vector<float>& logits,
                         std::vector<std::uint32_t>& ids) const;
    MtpOut mtp_forward(const std::uint32_t* next_tokens, const float* hidden_dev, std::uint32_t rows, std::uint32_t pos0,
                    bool want_top = true);  // want_top=false: skip lm_head + argmax (logits/top null): KV/hidden only
    // K/V-only MTP rows: writes exactly the MTP K/V that mtp_forward(next_tokens, hidden_dev, rows, pos0, *) writes (same
    // kernels and operands up to kv_store) and computes nothing else; no output. For catch-up rows whose block output and
    // draft nobody reads (strix/spec/mtp_chain.hpp MtpKvEngine).
    void mtp_kv(const std::uint32_t* next_tokens, const float* hidden_dev, std::uint32_t rows, std::uint32_t pos0);
    // Witness of the MTP K/V (exactness gates: K/V-only vs full catch-up): copies cache rows [pos0, pos0 + rows) of every
    // K/V head to the host as bf16 bit patterns, head-major [kv_heads][rows][head_dim] (k_host, v_host: kv_heads * rows *
    // head_dim each). Synchronizes the stream; not for the decode path.
    void mtp_kv_read(std::uint32_t pos0, std::uint32_t rows, std::uint16_t* k_host, std::uint16_t* v_host) const;
    // Device-fed MTP chain (strix/spec/mtp_chain.hpp): one row at `pos` whose input id is *in_host (by value) or, with
    // in_host null, the id in feed slot in_slot on the device; want_top also stores the row's draft id in slot out_slot.
    // The chain enqueues a whole draft without host round trips and reads the ids once (mtp_feed_read). Same kernels and
    // operands as mtp_forward(rows 1), so the drafted ids are bitwise those of the host-fed chain.
    static constexpr std::uint32_t kMtpFeedSlots = 64;
    MtpOut mtp_step_fed(const std::uint32_t* in_host, std::uint32_t in_slot, std::uint32_t out_slot, const float* hidden_dev,
                        std::uint32_t pos, bool want_top = true);
    void mtp_feed_put(std::uint32_t slot, const std::uint32_t* top_dev);  // slot = *top_dev (async, device to device)
    void mtp_feed_read(std::uint32_t n, std::uint32_t* host) const;       // host[0..n) = slots 0..n-1 (synchronizes)
    // Verify pre-launch (strix/spec/block_drafter.hpp): mtp_feed_read_async(n) queues the copy of slots 0..n-1 to pinned
    // host staging (no wait); mtp_feed_wait(n, host) waits for THAT copy only (not for work queued after it).
    void mtp_feed_read_async(std::uint32_t n);
    // MTP round (strix/spec/mtp_chain.hpp MtpRoundEngine): rows of several slots (configure_slots(n, true)) in ONE MTP pass,
    // row r at slot / pos with input id host_id or *dev_id (device), hidden input `hidden`; top_out (device, optional)
    // receives the row's draft id, hidden_out (optional) its hidden (post = after mtp.norm, else the block output). Inputs
    // are read before outputs are written. mtp_round_feed(): kMtpRoundFeed device ids for the round's drafts;
    // mtp_round_read(n, host) copies the first n to the host (synchronizes).
    struct MtpSlotRow {
        std::uint32_t slot = 0, pos = 0, host_id = 0;
        const std::uint32_t* dev_id = nullptr;
        const float* hidden = nullptr;
        float* hidden_out = nullptr;
        std::uint32_t* top_out = nullptr;
    };
    static constexpr std::uint32_t kMtpRoundFeed = 32 * 17;
    void mtp_slot_rows(const MtpSlotRow* rows, std::uint32_t n, bool post);
    [[nodiscard]] std::uint32_t* mtp_round_feed();
    void mtp_round_read(std::uint32_t n, std::uint32_t* host);
    void mtp_feed_wait(std::uint32_t n, std::uint32_t* host);
    // forward_rows whose first nhost row ids are host values (host_ids) and whose next k rows take their ids on the device
    // from feed slots slot[j] (or host_vals[j] when slot[j] == strix::spec::DraftFeed::kHost = 0xFFFFFFFF). Same graph,
    // same operands as forward_rows(tokens) with tokens = host ids + the feed ids; nothing is read or waited for.
    RowsOut forward_rows_fed(const std::uint32_t* host_ids, std::uint32_t nhost, const std::uint32_t* slot,
                             const std::uint32_t* host_vals, std::uint32_t k, LogitRows want = LogitRows::all);
    // + host2[0..n) = each slot's runner-up (0xFFFFFFFF: none) and gaps[0..n) = its draft-head logit gap top-1 minus
    // runner-up (NaN: none; nullptr: not read); one synchronization (token-tree siblings / probe).
    void mtp_feed_read2(std::uint32_t n, std::uint32_t* host, std::uint32_t* host2, float* gaps = nullptr) const;
    // Draft runner-ups (argmax2 + gap) on / off (default off: the draft head runs the plain argmax launches and
    // mtp_feed_read2 reports none). A token-tree verify target turns them on (Qwen35SpecTarget::set_tree).
    void set_runner_ups(bool on);
    // Draft-only MTP head over a vocabulary subset (strix/spec/draft_rows.hpp, group 16 = one NVFP4 tile of the head):
    // before each head launch the engine copies the rows' new tiles into a compact head (device-to-device, no
    // re-quantisation) and maps the argmax back to token ids on the device, so MtpOut::top stays a token id. MtpOut::logits
    // then hold the compact rows. nullptr = the full head (default). Requires an NVFP4 lm_head; the caller keeps `rows`
    // alive while set. Drafts only steer acceptance: verify emits the target's own tokens either way.
    void set_draft_rows(strix::spec::DraftRows* rows);

    // Host copies (synchronize the stream).
    void read_logits(const RowsOut& o, std::uint32_t row, float* host_vocab) const;
    void read_top(const RowsOut& o, std::uint32_t rows, std::uint32_t* host, std::uint32_t row0 = 0) const;
    // Device [rows][hidden] float residual after the selected block, null when disabled.
    // All n prompt rows for prefill, otherwise the last trunk window in batch order.
    // Same stream and lifetime as hidden_pre. Independent of commit and LogitRows.
    [[nodiscard]] const float* captured_hidden() const;
    void read_hidden(const float* dev, std::uint32_t rows, float* host) const;
    void sync() const;

    // ---- Multi-session (slots). Home: shared mechanism (row map + slot tables live in cuda_core attention/rope/gdn); the layer
    // composition below is model-specific. Slots have their own KV, GDN/conv state, parity and length; the single-session API above
    // is a separate session (do not interleave its pending window with a slot batch: both reuse the window buffers).
    // Arithmetic per row is bitwise equal to running that session alone (every reduction is independent of the row count/mix).
    void configure_slots(std::uint32_t n, bool mtp = false);  // once, before graphs; n >= 1
    // Select the MTP cache for the next drafter invocation. The trunk state is independent.
    void select_mtp_slot(std::uint32_t slot);
    [[nodiscard]] std::uint32_t slot_count() const;
    [[nodiscard]] std::uint32_t slot_committed(std::uint32_t slot) const;
    void reset_slot(std::uint32_t slot);
    void copy_slot(std::uint32_t dst, std::uint32_t src);  // dst becomes a copy of src (KV prefix, GDN state, length)
    // tokens: host [sum rows] in group order; group g row i runs at position slot_committed(slot)+i. want: none/all (last == all for
    // 1-row groups; for wider groups it also returns all rows). auto_commit: every row is accepted (state committed inside the graph);
    // false keeps the window until commit_slots. score_row0: first batch row needing logits/argmax (0..rows; prompt rows before it keep
    // hidden_post / hidden_pre without running lm_head or argmax). Logits / top / hidden are indexed by batch row.
    RowsOut forward_slots(const SlotRows* groups, std::uint32_t n, const std::uint32_t* tokens, LogitRows want = LogitRows::all,
                          bool auto_commit = true, std::uint32_t eager_groups = 0, std::uint32_t score_row0 = 0);
    // On a staged pass, eager_groups commits that many leading groups in full during forward_slots.
    // commit_slots then takes one count for each of the remaining groups.
    // After forward_slots(..., auto_commit=false): accept[g] rows of group g (0..rows) are committed, the rest discarded.
    void commit_slots(const std::uint32_t* accept);

    // Diagnostics (no effect on arithmetic).
    void set_graphs(bool on);
    [[nodiscard]] std::uint64_t launches_last_forward() const;

private:
    CudaEngine();
    struct Impl;
    std::unique_ptr<Impl> p_;
};

}  // namespace strix::qwen35
