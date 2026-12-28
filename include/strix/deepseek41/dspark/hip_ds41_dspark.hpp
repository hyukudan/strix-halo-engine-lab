#pragma once

// Device side of the DSpark drafter (gfx1151, wave32): the kernels of ds41_dspark.hpp's declared
// operations and a resident drafter that runs a draft step. Every result equals the host reference
// bitwise (tests/hip_ds41_dspark_tests.hip).

#include "strix/deepseek41/dspark/ds41_dspark.hpp"
#include "strix/deepseek41/dspark/ds41_dspark_batch_plan.hpp"
#include "strix/deepseek41/dspark/ds41_dspark_context.hpp"
#include "strix/deepseek41/dspark/ds41_dspark_driver.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <span>
#include <vector>

namespace strix::ds41::dspark {

// ---- single operations (device pointers; stream = hipStream_t or nullptr) ----

// out[r] = main_hidden_row of layer37/38/39[r] (each [rows][4][5120]).
void enqueue_main_hidden(const float* layer37, const float* layer38, const float* layer39, std::uint32_t rows, float* out, void* stream);
void enqueue_rms_norm(const float* x, std::uint32_t rows, std::uint32_t width, const float* weight, float* out, void* stream);
// mixes[r][24] of streams[r] (hc_mixes); fn is [24][20480] F16.
void enqueue_hc_mixes(const float* streams, std::uint32_t rows, const std::uint16_t* fn, const float* scale, const float* base,
                      float* scratch /* rows * 25 */, float* mixes, void* stream);
void enqueue_hc_pre(const float* streams, std::uint32_t rows, const float* coefficients, std::uint32_t stride, float* out, void* stream);
void enqueue_hc_post(const float* x, const float* residual, std::uint32_t rows, const float* mixes, float* out, void* stream);
// RoPE of the last 64 values of every head_width chunk; table[r] = rope_row(position of row r) as
// 32 cosines then 32 sines.
void enqueue_rope(float* x, std::uint32_t rows, std::uint32_t row_width, std::uint32_t head_width, const float* table, bool inverse,
                  void* stream);
// FP8 entries of rows of 512 values; row r goes to entries[(first + r) % capacity] (capacity 0: entry r).
void enqueue_fp8_entries(const float* x, std::uint32_t rows, std::uint8_t* entries, std::uint32_t capacity, std::uint64_t first,
                         void* stream);
// Block attention before the inverse RoPE of the output (block_attention without its last step):
// keys = ring positions oldest .. oldest + ring_keys - 1 (slot % 128), then the block's `rows` entries.
// key_scratch holds the decoded keys (ring_keys + rows rows of 512 floats).
void enqueue_block_attention(const float* q, std::uint32_t rows, const std::uint8_t* ring, std::uint32_t ring_keys,
                             std::uint64_t oldest, const std::uint8_t* block, const float* sinks, float* key_scratch, float* out, void* stream);
// streams[r][k] = token_embd[tokens[r]] for the four copies.
void enqueue_embed_block(const std::uint16_t* token_embd, const std::uint32_t* tokens, std::uint32_t rows, float* streams, void* stream);
// Markov step i of the head: markov[i] = embed[tokens[i]], logits[i][v] += wave_dot(head[v], markov[i]),
// tokens[i + 1] = argmax(logits[i]).
void enqueue_apply_transition_bias(const std::uint16_t* embed, const std::uint16_t* head, std::uint32_t* tokens, std::uint32_t step, float* logits,
                         float* markov, void* stream);
// confidence[r] = wave_dot(weight, concat(x[r], markov[r])).
void enqueue_confidence(const float* weight, const float* x, const float* markov, std::uint32_t rows, float* out, void* stream);

// ---- resident drafter ----

// Exchanges `bytes` of device memory with the other rank, ordered on `stream` (e.g. the communicator's
// exchange): remote receives the other rank's local.
using RankExchange = std::function<void(void* stream, const void* local, void* remote, std::size_t bytes)>;

struct DraftTimes {
    double total_ms = 0.0;              // wall time of draft(), host syncs included
    double stages_ms[stages] = {};
    double head_ms = 0.0;
};

struct DeviceDrafterOptions {
    bool allow_graphs = true;                          // permits STRIX_DS41_DSPARK_GRAPHS when enabled
    const std::uint16_t* shared_token_embd = nullptr;  // borrowed FP16 [vocab][hidden] on device (skips upload)
    std::uint32_t expert_first = 0U;                   // first routed expert owned by this rank
    std::uint32_t expert_count = max_experts;              // routed experts owned by this rank (max_experts or max_experts/2)
    // Two ranks (set_rank world 2): both ranks feed every context the same ids in the same order (set_vocabulary,
    // add_vocabulary, draft anchors), as the EP2 cohort pair does. With an explicit STRIX_DS41_DSPARK_SHORTLIST=1 the
    // split head then keeps the dynamic shortlist domain (ds41_dspark_shortlist.hpp split_admitted). A pair-level
    // contract: both ranks pass the same value. set_rank(world 2) then exchanges both ranks' shortlist admission words
    // once through `exchange` and throws on both ranks when they differ. Default false.
    bool replicated_history = false;
    // Immutable device Q8_0 rows from the same base checkpoint, owned by the target.
    // When shared_output_count != 0 && shared_output_count < vocab (TP2 split head),
    // shared_output covers rows [shared_output_first, shared_output_first + shared_output_count).
    std::span<const std::uint8_t> shared_output{};
    // Default for STRIX_DS41_DSPARK_BATCH_1PASS when unset in the environment.
    bool default_batch_one_pass = false;
    std::uint32_t shared_output_first = 0U;
    std::uint32_t shared_output_count = 0U;
};

class DeviceDrafter {
public:
    using Options = DeviceDrafterOptions;
    // Uploads every tensor the drafter reads (or borrows shared_token_embd / shards routed experts per options).
    explicit DeviceDrafter(const Weights& weights);
    // A borrowed target embedding must outlive the drafter and its captured graphs.
    DeviceDrafter(const Weights& weights, bool allow_graphs, const std::uint16_t* borrowed_token_embd = nullptr);
    DeviceDrafter(const Weights& weights, Options options);
    ~DeviceDrafter();
    DeviceDrafter(const DeviceDrafter&) = delete;
    DeviceDrafter& operator=(const DeviceDrafter&) = delete;

    // main_x of committed target rows (main_hidden [rows][15360]), downloaded.
    [[nodiscard]] std::vector<float> main_rows(std::span<const float> main_hidden, std::uint32_t rows);
    // Appends main_x rows at the next positions; append_hidden does main_rows + append on the device.
    void append(std::span<const float> main_x, std::uint32_t rows);
    void append_hidden(std::span<const float> main_hidden, std::uint32_t rows);
    // The same from rows already in device memory (e.g. the target window's captured inputs of layers
    // 37-39, reduced by enqueue_main_hidden); the caller's producer must be complete or ordered on
    // `stream` (nullptr: the drafter waits for the whole device).
    void append_hidden_device(const float* main_hidden, std::uint32_t rows, void* stream = nullptr);
    // Group preparation of several contexts before one draft batch. begin_group orders the drafter's stream behind
    // everything already enqueued on `producer` with a device event (no host wait; nullptr waits for the whole
    // device). Until settle_group, append_hidden_group and add_vocabulary of any selected context are enqueued without
    // a host wait: the host memory their uploads read is leased and released only after settle_group has waited for
    // the stream once. reset, append_hidden_device, draft and draft_batch settle an open group first, so a lease
    // never outlives the next use of the drafter.
    void begin_group(void* producer);
    void settle_group();
    [[nodiscard]] bool group_open() const noexcept;
    void append_hidden_group(const float* main_hidden, std::uint32_t rows);
    // One draft step from `token` at position next() (as dspark::draft).
    // Keep the full attention block, but score only as many leading tokens as
    // the verifier can buy. Full diagnostic results always score the whole block.
    [[nodiscard]] Draft draft(std::uint32_t token, bool keep_logits, DraftTimes* times = nullptr,
                              std::uint32_t depth = block_size);
    // Chained windows (STRIX_DS41_DSPARK_CHAIN2, ds41_dspark.hpp ChainContext). set_chain_capture(true): every later
    // single draft() at offset 0 keeps block 1's own kv entries of every stage (written there directly, no copy); a
    // tail block 2 then builds each stage's scratch ring = its committed ring with those entries in the slots of
    // positions next() .. next() + 4 (chain_scratch_bytes, allocated on first use; the committed rings are never
    // written), so a window without a second block copies nothing. draft_next_block(token, context): block 2 from `token` at positions
    // next() + 5 .. next() + 9; ring = the committed rings with a gap at next() .. next() + 4, tail = the scratch rings
    // (needs the capture of the last draft at this next() and context). Nothing is appended; host-reference bits
    // (draft_block). Off (the default) adds no work to draft().
    static constexpr std::uint64_t chain_scratch_bytes = std::uint64_t{stages} * (window + block_size) * entry_bytes;
    void set_chain_capture(bool on);
    [[nodiscard]] Draft draft_next_block(std::uint32_t token, ChainContext context, DraftTimes* times = nullptr);
    using DraftRequest = batch::DraftRequest;
    // Independent context proposals in request order. Input staging and the
    // reply transfer are shared. Each request uses its own rings and vocabulary.
    // STRIX_DS41_DSPARK_BATCH_1PASS=1 (default 0, read at construction): two or more requests run as one batched
    // forward per pass of STRIX_DS41_DSPARK_BATCH_LANES contexts (ds41_dspark_batch_plan.hpp: the stateless
    // operations once over every lane's rows, attention and the Markov chain per lane), the same tokens and confidence
    // bits as one draft per context. A single request, a repeated sequence, a split head or host-built routes keep
    // one draft per context, and a pass left with one lane runs the single draft for it.
    [[nodiscard]] std::vector<Draft> draft_batch(std::span<const DraftRequest> requests);
    // What draft_batch did: calls that ran batched / one draft per context, the passes and lanes of the batched
    // calls, how many of those passes had one lane and ran the single draft, and why the last call took its form
    // (ds41_dspark_batch_plan.hpp Schedule::reason).
    struct BatchStats {
        std::uint64_t batched_calls = 0, serial_calls = 0, passes = 0, lanes = 0, single_passes = 0;
        const char* reason = "off";
    };
    [[nodiscard]] BatchStats batch_stats() const noexcept;
    [[nodiscard]] std::uint64_t next() const noexcept;
    // Draft vocabulary (default: all 129,280 ids). Extra ids are gathered from the resident head.
    void set_vocabulary(const Vocab& vocabulary);
    [[nodiscard]] Vocab vocabulary() const;
    // Adds context ids (prompt and committed tokens) not yet in the vocabulary; returns how many.
    std::size_t add_vocabulary(std::span<const std::uint32_t> ids);
    // Head split by vocabulary over two ranks: this rank evaluates its half of the vocabulary rows
    // (core ids, then extras, split by position) and each Markov step exchanges its candidate (value,
    // id; 8 bytes) through `exchange`; both ranks take the better (larger value, lower id), so the tokens
    // equal the one-rank draft. Everything else of the drafter is replicated (same inputs, same bits).
    void set_rank(std::uint32_t rank, std::uint32_t world, RankExchange exchange);
    // Markov chain form, read from the environment at construction (both ranks of a split head must agree):
    // STRIX_DS41_DSPARK_MARKOV=cand (default: every step scores each domain half's top-C head logits of the row plus H,
    // the |H| domain ids of largest Markov-head row norm; one payload exchange per draft instead of one per step with two
    // ranks; the drafts can differ from full, the target verifies them as always) | full (every step scores the whole domain).
    // STRIX_DS41_DSPARK_MARKOV_C / _H: C and |H|. A half smaller than C runs the full chain.
    struct MarkovConfig {
        bool cand = true;
        std::uint32_t C = 4096, H = 8192;
    };
    [[nodiscard]] static MarkovConfig markov_config();
    [[nodiscard]] MarkovConfig markov() const noexcept;
    // Admission of the candidate chain (strix/spec/dspark/markov_cand_gate.hpp), read at construction:
    // STRIX_DS41_DSPARK_MARKOV_DEVICE_GATE (default 1; 0 = this host form) decides it on the device with one rank (no host wait inside a draft, none
    // per lane of a batched pass; the counts ride the reply in pinned host words and a refused chain is redone with the
    // full chain after it); 0 or unset keeps the host form (the counts are downloaded mid-draft). Same drafts bit for bit.
    // form / reason: the last chain call's resolution; device_chains: candidate chains admitted on the device; refused:
    // those redone with the full chain.
    struct MarkovGateStats {
        std::uint64_t device_chains = 0, refused = 0;
        const char* form = "host";
        const char* reason = "off";
    };
    [[nodiscard]] MarkovGateStats markov_gate_stats() const noexcept;
    // Shortlist head (strix/deepseek41/dspark/ds41_dspark_shortlist.hpp, read at construction):
    // STRIX_DS41_DSPARK_SHORTLIST=1 turns a full-vocabulary set_vocabulary of a one-rank drafter (or a two-rank one with
    // Options::replicated_history and the switch set to 1 explicitly on both ranks, agreed at set_rank: each rank scores
    // half of the shortlist domain and both compare a digest of each draft's domain, depth and decision first) into the
    // shared shortlist domain (strix/spec/dspark/shortlist_domain.hpp): static ids, the control range and gathered rows
    // of the prompt's and the committed stream's other ids (add_vocabulary feeds it: before the first draft as prompt
    // context, after it as committed ids), with the full head for the next draft after a miss. Default 0: the incumbent
    // domain, nothing else changes. on / reason: the last install's admission; the counters are the shared head's.
    struct ShortlistStats {
        bool on = false;
        const char* reason = "off";
        std::uint32_t domain = 0;  // ids of a shortlist draft's head
        std::uint64_t shortlist_drafts = 0, full_drafts = 0, fallback_anchor = 0, fallback_window = 0;
        std::uint64_t committed = 0, shortlist_tokens = 0, shortlist_hits = 0, misses = 0, evictions = 0;
    };
    [[nodiscard]] ShortlistStats shortlist_stats() const noexcept;
    // Forgets every appended row (new sequence).
    void reset();
    [[nodiscard]] ContextSnapshot export_context() const;
    void import_context(const ContextSnapshot&);
    // An empty context continues a sequence at `position` whose earlier rows it never saw (e.g. a prompt read by the
    // device prefill): appends and drafts start there and the attention reads only the rows appended since.
    void skip_to(std::uint64_t position);
    // Sequence contexts: several requests drafted by one drafter over one copy of its weights (BatchForward). A context
    // is what one request's drafting owns: the stage rings, the position (next()) and the draft vocabulary.
    // set_sequences(n) keeps context 0 (the current one) and adds n - 1 fresh ones (empty, full vocabulary);
    // select(i) makes context i the one append / draft / next / vocabulary / reset act on. Each context drafts
    // exactly as its own DeviceDrafter would (same weights, same kernels, its own state).
    void set_sequences(std::uint32_t count);
    [[nodiscard]] std::uint32_t sequences() const noexcept;
    void select(std::uint32_t sequence);
    [[nodiscard]] std::uint32_t selected() const noexcept;
    [[nodiscard]] std::vector<std::uint8_t> ring(std::uint32_t stage) const;

    // Device bytes a drafter over `weights` with `sequences` contexts allocates (no device needed: the sizes of the
    // constructor's uploads, its scratch and set_sequences' contexts; hipMalloc rounding not included).
    struct Footprint {
        std::uint64_t weights = 0, scratch = 0, contexts = 0;
        [[nodiscard]] std::uint64_t total() const noexcept { return weights + scratch + contexts; }
    };
    [[nodiscard]] static Footprint footprint(const Weights& weights, std::uint32_t sequences, Options options = {});

private:
    // counts: pinned words of a device-admitted candidate chain (nullptr: host form); *gated_out: that form ran.
    [[nodiscard]] Draft draft_impl(std::uint32_t token, bool keep_logits, DraftTimes* times, std::uint32_t depth,
                                   const std::uint32_t* batch_tokens, const float* batch_rope, void* batch_reply, std::uint32_t* counts,
                                   bool* gated_out, std::uint64_t offset = 0, bool tail = false);
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// Retain the target's committed tap rows until this slot next drafts. The three
// target streams are transient; the reduced rows are ordered on target_stream.
class DeviceTapStaging {
public:
    static constexpr std::uint32_t capacity = 128U;
    DeviceTapStaging(DeviceDrafter& drafter, std::uint32_t slots, std::size_t row_elements, void* target_stream);
    ~DeviceTapStaging();
    DeviceTapStaging(const DeviceTapStaging&) = delete;
    DeviceTapStaging& operator=(const DeviceTapStaging&) = delete;

    [[nodiscard]] static constexpr std::uint64_t bytes(std::uint32_t slots) noexcept {
        return std::uint64_t{slots} * capacity * main_width * sizeof(float);
    }
    [[nodiscard]] std::uint32_t pending(std::uint32_t slot) const { return rows_.at(slot); }
    void reset(std::uint32_t slot) { rows_.at(slot) = 0U; }
    void stage(std::uint32_t slot, std::array<const float*, 3> taps, std::uint32_t first, std::uint32_t count,
               void* stream);
    void flush(std::uint32_t slot);
    // The staged rows of every listed slot reach its context inside the drafter's preparation group (opened here when
    // none is open): one device-side dependency on the target stream for all of them and no host wait. The caller
    // ends the group with DeviceDrafter::settle_group once the group's work is enqueued. The staged rows are not
    // rewritten before that: stage() settles an open group first.
    void flush_group(std::span<const std::uint32_t> slots);

private:
    DeviceDrafter& drafter_;
    std::vector<std::uint32_t> rows_;
    std::size_t row_elements_;
    void* target_stream_;
    float* buffer_ = nullptr;
};

// The device drafter behind the speculative driver's Drafter interface.
class DeviceDrafterAdapter final : public Drafter {
public:
    explicit DeviceDrafterAdapter(DeviceDrafter& drafter) : drafter_(drafter) {}
    void append(std::span<const float> main_hidden, std::uint32_t rows) override {
        for (std::uint32_t r0 = 0; r0 < rows; r0 += 128U) {
            const std::uint32_t n = rows - r0 < 128U ? rows - r0 : 128U;
            drafter_.append_hidden(main_hidden.subspan(static_cast<std::size_t>(r0) * main_width, static_cast<std::size_t>(n) * main_width), n);
        }
    }
    Draft draft(std::uint32_t token) override { return drafter_.draft(token, false); }
    void add_context(std::span<const std::uint32_t> ids) override { (void)drafter_.add_vocabulary(ids); }
    bool enable_chain(ChainContext context) override {
        drafter_.set_chain_capture(context == ChainContext::tail);
        return true;
    }
    Draft draft_next_block(std::uint32_t token, ChainContext context) override { return drafter_.draft_next_block(token, context); }

private:
    DeviceDrafter& drafter_;
};

} // namespace strix::ds41::dspark
