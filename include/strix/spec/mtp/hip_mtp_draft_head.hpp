#pragma once
#include "strix/spec/mtp/mtp_draft_cut.hpp"
#include "strix/spec/mtp/mtp_draft_projections.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace strix {
namespace spec { class MtpSelectorExchange; }
// Draft-only MTP output head. Drafts are guesses verified by the target, so the
// head may cover a vocabulary subset: a static base set plus distinct context
// tokens (prompt and output, capped). Rows are gathered from the Q8_0 head into
// a compact copy at setup/update; each active row computes exactly the logit of
// the full head (same row kernel), and argmax maps back to real token ids with
// the full selector's finite first-max order (ties pick the lowest token id).
// Full mode keeps the original head and identity ids (acceptance A/B baseline).
// Source formats: the model's head as Q8_0 rows (gathered as stored), or as BF16 rows (gathered through the ggml
// Q8_0 rule, strix/q8_0_rule.hpp: a draft-only Q8_0 copy of a BF16 head; base_tokens = every id gives the whole head),
// or as GGUF K-quant / IQ4_NL rows (ggml: each element decoded by the shared hip_ggml::element decoder, then the same
// Q8_0 rule; a draft-only copy of a K-quant target head, so the target's tokens never depend on it).
enum class HipMtpDraftHeadSource : std::uint8_t {q8_0,bf16,ggml};
// GGUF types the ggml source gathers (Q4_K, Q5_K, Q6_K, IQ4_NL).
[[nodiscard]] constexpr bool hip_mtp_draft_head_ggml_type(std::uint32_t type) noexcept {
    return type==12U || type==13U || type==14U || type==20U;
}
enum class HipMtpDraftHeadIu4 : std::uint8_t {off,split,fused};
struct HipMtpDraftHeadConfig {
    std::uint32_t hidden_size=0,vocab_size=0,max_depth=0;
    bool full=true;
    std::vector<std::uint32_t> base_tokens;
    std::uint32_t context_capacity=0;
    // Subset rows requantized Q8_0 -> Q4_0 at gather (about half the head bytes);
    // changes draft logits only, so acceptance must be checked A/B.
    bool q4=false;
    // Also reduce the runner-up logit and publish its softmax probability (window controller
    // features and diagnostics); the selected token and its probability are unchanged.
    bool runner_up=false;
    HipMtpDraftHeadSource source=HipMtpDraftHeadSource::q8_0; // full mode needs q8_0 (it reads the head itself)
    std::uint32_t source_type=0; // ggml source only: the head's GGUF type (hip_mtp_draft_head_ggml_type)
    // Gather the target's already-loaded Q4G64 rows using the same token IDs.
    HipMtpDraftHeadIu4 iu4=HipMtpDraftHeadIu4::off;
    // Storage of the drafter's 11 projections (strix/spec/mtp/mtp_draft_projections.hpp), resolved by the binding
    // from the drafter's target data and STRIX_MTP_DRAFT_Q4_ALL; proposals only.
    spec::MtpDraftProjections projections=spec::mtp_draft_projections_incumbent;
    spec::MtpSelectorExchange* selector=nullptr; // optional, greedy single-session only
};
// Batch limits of HipMtpDraftHead::launch_rows. strip_size is the member capacity of one batched head launch (the
// kernel argument block holds that many members; it equals the draft body's hip_mtp_draft_batch_rows, asserted where
// both are visible). max_batch is how many members one launch_rows call accepts: it runs them as consecutive strips.
inline constexpr std::uint32_t hip_mtp_draft_head_max_batch = 64U;
inline constexpr std::uint32_t hip_mtp_draft_head_strip_size = 8U;

struct HipMtpDraftHeadStrip {
    std::uint32_t offset = 0U;
    std::uint32_t count = 0U;
};

[[nodiscard]] constexpr bool hip_mtp_draft_head_batch_admitted(std::size_t batch_size) noexcept {
    return batch_size != 0U && batch_size <= hip_mtp_draft_head_max_batch;
}

[[nodiscard]] constexpr std::uint32_t hip_mtp_draft_head_strip_count(std::uint32_t batch_size) noexcept {
    return batch_size == 0U ? 0U : (batch_size + hip_mtp_draft_head_strip_size - 1U) / hip_mtp_draft_head_strip_size;
}

[[nodiscard]] constexpr HipMtpDraftHeadStrip hip_mtp_draft_head_strip(std::uint32_t batch_size,
                                                                      std::uint32_t strip_index) noexcept {
    // 64-bit product: a strip index past the batch can never wrap back into it.
    const std::uint64_t first = static_cast<std::uint64_t>(strip_index) * hip_mtp_draft_head_strip_size;
    if (first >= batch_size) return {batch_size, 0U};
    const auto offset = static_cast<std::uint32_t>(first);
    const std::uint32_t rem = batch_size - offset;
    return {offset, rem < hip_mtp_draft_head_strip_size ? rem : hip_mtp_draft_head_strip_size};
}

// Draft batch admission of two heads' forms (HipMtpDraftHead::shared_rows): compact heads only, both Q4 copies or
// both Q8_0 rows gathered from a Q8_0 head (a static prefix vocabulary keeps Q8_0 rows: Qwen4), same source, width
// and runner-up mode. The batch then runs that form's one-token arithmetic per member (same bits).
[[nodiscard]] inline bool hip_mtp_draft_head_batch_forms(const HipMtpDraftHeadConfig& a,const HipMtpDraftHeadConfig& b) noexcept {
    return !a.selector && !b.selector && !a.full && !b.full && a.iu4==HipMtpDraftHeadIu4::off && b.iu4==HipMtpDraftHeadIu4::off &&
        a.q4==b.q4 && a.source==b.source && a.source_type==b.source_type && (a.q4 || a.source==HipMtpDraftHeadSource::q8_0) &&
        a.hidden_size==b.hidden_size && a.runner_up==b.runner_up;
}
struct HipMtpDraftHeadStats {
    std::uint32_t rows=0,base_rows=0,context_rows=0,context_dropped=0;
};
// Serial owner bound to one stream. Results land in host-mapped coherent memory:
// read() is valid only after the caller has completed the stream.
class HipMtpDraftHead final {
public:
    // head: [vocab][hidden] rows in config.source's format.
    HipMtpDraftHead(const void* head,HipMtpDraftHeadConfig,void* stream);
    ~HipMtpDraftHead();
    HipMtpDraftHead(const HipMtpDraftHead&)=delete;
    HipMtpDraftHead& operator=(const HipMtpDraftHead&)=delete;
    // Admits unseen context ids (up to the cap) and enqueues their row gather.
    void observe(std::span<const std::uint32_t> tokens);
    // Clears mapped status/tokens and disarms the device cut; the previous chain must have completed.
    void begin_chain();
    [[nodiscard]] bool paired_selector() const noexcept;
    // After begin_chain: evaluate `cut` on the device as each step's probability is produced. A cut
    // stores the chain depth (plus one) in a device word and in the mapped reply; later head steps of
    // this chain exit at entry (no logits, no argmax, no completion count), so the caller must not
    // wait_step() past the cut. `stream` must be the head's stream (orders the word's reset).
    void arm_cut(const spec::MtpDraftCut& cut,void* stream,const spec::MtpDraftSchedule& schedule={});
    [[nodiscard]] std::uint32_t completed_steps() const;
    // Non-blocking read of the mapped cut: 0 while no step has cut, else the chain depth plus one.
    // Final once the chain's stream has completed.
    [[nodiscard]] std::uint32_t cut() const;
    // The device cut word while a cut is armed (arm_cut until the next begin_chain), else nullptr. The chain
    // passes it to every draft-step stage (MtpNativeContext::halt), so steps past a cut exit at entry.
    [[nodiscard]] const std::uint32_t* armed_halt() const;
    // Head over the active rows for hidden BF16[hidden], then argmax into the
    // device token slot(step) and mapped token[step].
    void launch(const std::uint16_t* hidden,std::uint32_t step,void* stream);
    // Same for an FP32 hidden: rounded to BF16 (nearest even) into the head's own buffer first.
    void launch(const float* hidden,std::uint32_t step,void* stream);
    // Multi-session draft batch (1..max_batch, tiled in 8-row strips so n <= 8 runs one unchanged strip and n = 9..64
    // keeps per-lane bit identity). shared_rows: the number of leading compact rows holding the same ids in every
    // head (same Q8 head, Q4 subset heads with the same hidden size and runner-up setting, no runner-up
    // diagnostic), UINT32_MAX when the heads cannot be batched. launch_rows: launch() of every head at `step`
    // as one batch on `stream` (rows [0, shared) read once per strip); each head's logits, slot and reply
    // equal its own launch() bit for bit. Each head's previous work must be ordered before `stream`.
    static constexpr std::uint32_t max_batch = hip_mtp_draft_head_max_batch;
    static constexpr std::uint32_t strip_size = hip_mtp_draft_head_strip_size;
    [[nodiscard]] static std::uint32_t shared_rows(std::span<HipMtpDraftHead* const> heads);
    static void launch_rows(std::span<HipMtpDraftHead* const> heads,std::span<const std::uint16_t* const> hidden,
        std::uint32_t step,std::uint32_t shared,void* stream);
    [[nodiscard]] const std::uint32_t* device_token(std::uint32_t step) const;
    // Throws on a non-finite selected row; the caller already synchronized.
    [[nodiscard]] std::vector<std::uint32_t> read(std::uint32_t count) const;
    // Max softmax probability of step's selected row over the active head rows
    // (1/sum exp(l - max), finite rows only; 0 for a failed step). Same mapped
    // reply and completion rule as read(); never affects the selected token.
    [[nodiscard]] float probability(std::uint32_t step) const;
    // Softmax probability of the best row after the selected one (same rows and completion rule);
    // 0 when the head was built without runner_up or the step failed.
    [[nodiscard]] float runner_up_probability(std::uint32_t step) const;
    // Waits until step's selection is published in the mapped reply (its last kernel stores a
    // completion count after the reply fields), polling instead of a stream synchronisation;
    // falls back to synchronising `stream` (and reports its errors) if the count does not
    // arrive. Equivalent to synchronising before reading probability(step). `stream` is the stream carrying
    // the step: the head's own, or the multi-session draft batch stream (launch_rows).
    void wait_step(std::uint32_t step,void* stream) const;
    // wait_step for a chain with an armed cut: also returns once any step has cut (a step past the cut never
    // publishes its count).
    void wait_step_or_cut(std::uint32_t step,void* stream) const;
    // After wait_step(step): the token the step selected (unchecked; a hint, e.g. for cache warming).
    [[nodiscard]] std::uint32_t step_token(std::uint32_t step) const;
    // Sampled drafts: after wait_step(step), copy the active rows' logits to the host,
    // and replace the step's selection (device slot and mapped reply) before the
    // next step reads it. host_ids() maps rows to token ids (empty in full mode).
    void read_logits(std::vector<float>& out) const;
    [[nodiscard]] std::span<const std::uint32_t> host_ids() const noexcept;
    void set_token(std::uint32_t step,std::uint32_t token,void* stream);
    // Drafts sampled on the device: the step's device slot (written by the sampler's kernels after launch()),
    // the entry capacity, and the host record of a token the device wrote (for read(), after completion).
    [[nodiscard]] std::uint32_t* device_token_slot(std::uint32_t step);
    [[nodiscard]] std::uint32_t capacity() const noexcept;
    void record_token(std::uint32_t step,std::uint32_t token);
    // Diagnostic (STRIX_MTP_DRAFT_TOP2=1 at construction): every step's logits are also copied to pinned host
    // memory, so the runner-up row of a completed step can be read. Off by default; never affects selection.
    [[nodiscard]] bool records_runner_up() const noexcept;
    // Runner-up of step (second in the selector's order) and its softmax probability over the active rows;
    // false when not recorded or fewer than two finite rows. Valid after the caller completed the stream.
    bool runner_up(std::uint32_t step,std::uint32_t& token,float& probability) const;
    [[nodiscard]] bool full() const noexcept;
    [[nodiscard]] HipMtpDraftHeadStats stats() const noexcept;
    // Device views for tests: compact logits [rows] and real ids [rows] (null in full mode).
    [[nodiscard]] const float* logits() const noexcept;
    [[nodiscard]] const std::uint32_t* ids() const noexcept;
    // A comma-separated list of little-endian uint32 token-id files and id ranges, their union in list order (first
    // occurrence kept); ids >= vocabulary are rejected. A range entry is "prefix:N" (ids [0,N): the frequent BPE ids)
    // or "controls:A-B" (ids [A,B): a tokenizer's added/control ids; "controls:A" runs to the vocabulary).
    [[nodiscard]] static std::vector<std::uint32_t> read_token_file(const std::string& path,std::uint32_t vocabulary);
    // An id-range entry of the list above (not a file).
    [[nodiscard]] static bool is_vocabulary_range(std::string_view entry) noexcept;
    // "auto:DIR": DIR/core32k.bin plus the DIR/pack-<lang>16k.bin holding the most prompt tokens, when that is
    // at least 2 tokens and 5 % of the prompt (otherwise the core alone). Any other spec is returned unchanged.
    // `chosen` receives a short description of the selection. STRIX_MTP_DRAFT_VOCAB=2 uses pack2-<lang>.bin for the
    // chosen pack and core64k.bin when no pack is chosen; STRIX_MTP_DRAFT_CORE=<N>k forces core<N>k.bin.
    [[nodiscard]] static std::string resolve_vocabulary_spec(const std::string& spec,
        std::span<const std::uint32_t> prompt,std::uint32_t vocabulary,std::string& chosen);
    // Upper bound on the ids of any resolution of `spec` (any prompt) after read_token_file, at most `vocabulary`;
    // 0 for an empty spec. For admission charges: never throws, and an unreadable entry counts as the vocabulary.
    [[nodiscard]] static std::uint64_t vocabulary_capacity_bound(const std::string& spec,std::uint32_t vocabulary) noexcept;
private:
    void wait_published(std::uint32_t step,void* stream,bool or_cut) const;
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
} // namespace strix
