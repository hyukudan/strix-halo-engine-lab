#pragma once
// Hy4-flash host reference (the CPU oracle every backend is compared with): one decode step at a time over the text
// model, every tensor read by its GGUF name (the names of the shared naming map, src/weight hy_v4_flash table).
// Package notes and the contract: docs/models/hy4-flash/README.md.
//
// Arithmetic contract hy4-host-ref-v1 (what EXACT means for this oracle):
//   * weights: every tensor decoded to its exact stored value by the shared decoders (ggml_dequant for Q8_0 / Q4_K /
//     Q6_K / BF16 / F32, the shared E4M3 codec for the Engram table), widened to FP32; no requantisation;
//   * activations: BF16 at the reference model's rounding points (every Linear output, every norm output with the
//     model's double rounding w * bf16(x * r), the four residual streams after every update); FP32 elsewhere (router,
//     hyper-connection mixes, indexer pooling and scores, softmax, lm_head);
//   * reductions: the shared declared orders (ds41_layer.hpp chunked_dot_of: lane-strided chunks of 640, ascending),
//     small sums ascending by index, exp / sqrt / sigmoid by the declared functions (ds41_moe.hpp); no fused
//     multiply-add (build with contraction off);
//   * ties: top-k and argmax take the lower index.
// A run reproduces its logits bit for bit on every host. A backend identity is EXACT when it matches these bits;
// an identity that changes activation precision (A8 / FP8 activations, fused or reordered sums) is a declared FAST
// class compared by logits distance and token agreement, never called exact.
#include "strix/engram/hasher.hpp"
#include "strix/hy4/engram_spec.hpp"

#include <cstdint>
#include <filesystem>
#include <memory>
#include <span>
#include <string>
#include <vector>

namespace strix::core { class RoutedReference; }

namespace strix::hy4 {

struct Config {
    std::uint32_t hidden = 3072, vocab = 120832, layers = 42;
    float rms_eps = 1e-5F, hc_eps = 1e-6F;
    // torch nn.RMSNorm(eps=None) resolves to the opmath (float) epsilon, not finfo(bf16).eps: measured 1.19e-7 on BF16
    // and FP32 input (torch 2.10). Feeds the oracle and the HIP forward (one field).
    float engram_norm_eps = 0x1p-23F;
    std::uint32_t q_lora = 1024, kv_lora = 512, qk_nope = 192, qk_rope = 64, v_head = 256;
    float rope_theta_indexed = 1e7F, rope_theta_sliding = 1e4F;
    std::uint32_t window = 512;  // keys q-window+1 .. q (the query included)
    std::uint32_t index_heads = 16, index_dim = 128, index_ratio = 4, index_groups = 512;  // groups incl. the own group
    std::uint32_t experts = 512, top_k = 16, latent = 1536, expert_ff = 1536, shared_ff = 1536, dense_ff = 13824;
    float routed_scale = 3.998F, swiglu_limit = 10.0F;
    std::vector<std::uint8_t> indexed;  // per layer: compressed-indexer (DSA) attention, else sliding window
    std::vector<std::uint32_t> heads;   // per layer attention heads
    std::vector<std::uint8_t> dense;    // per layer: dense SwiGLU FFN, else LatentMoE
    // Engram
    std::vector<std::uint32_t> engram_layers;  // layer ids (0-based)
    std::uint32_t engram_dim = 96, ngram = 3, heads_per_ngram = 8;
    std::vector<std::int64_t> engram_mult;     // [engram layer][window slot]
    std::vector<std::uint64_t> head_offsets;   // [engram layer][head] rows into the one table
    std::vector<std::uint64_t> head_sizes;     // [engram layer][head] prime moduli
    std::vector<std::int32_t> token_map;
    std::uint32_t pad_token = 120002;
    std::uint32_t engram_table_size = kLookupTableSize;  // ids >= min(this, token_map size) read the pad's compressed id
    // Next-token (MTP) block after the text layers (GGUF nextn_predict_layers; block id `layers`): 0 = none. Its
    // attention form: `nextn_heads` heads, indexed (DSA) when the block carries the indexer tensors (the pack's
    // attention.indexer.types array covers the text layers only).
    std::uint32_t nextn = 0, nextn_heads = 0;
    std::uint8_t nextn_indexed = 1;

    [[nodiscard]] std::uint32_t engram_heads() const { return (ngram - 1U) * heads_per_ngram; }
    [[nodiscard]] std::uint32_t qk_head() const { return qk_nope + qk_rope; }
    // Structure checks (array lengths, divisibility); throws std::invalid_argument.
    void validate() const;
    // The Hy4-flash pack: scalars and arrays from its GGUF metadata (hy_v4_flash.*); reads the header only.
    [[nodiscard]] static Config from_gguf(const std::filesystem::path& first_part);
    // A small configuration with the real structure: layer 0 indexed + dense, layer 1 sliding + MoE + Engram,
    // layer 2 indexed + MoE + Engram.
    [[nodiscard]] static Config tiny();
    // The same model cut to its first `n` trunk layers (1 <= n <= layers): per-layer arrays cut, Engram layers >= n
    // dropped with their multipliers / head offsets / moduli; the output head follows layer n - 1. A truncated
    // model is a complete model: the depth-N compare of a backend against this oracle runs on it.
    [[nodiscard]] Config truncated(std::uint32_t n) const;
};

// Decoded tensors by GGUF name, row-major in GGUF order: a tensor of extents [ne0, ne1, ...] is ne1*... rows of ne0.
class Weights {
public:
    virtual ~Weights() = default;
    [[nodiscard]] virtual const std::vector<float>& tensor(const std::string& name) = 0;
    // One row of a large table (the Engram table) without decoding the whole tensor.
    [[nodiscard]] virtual std::vector<float> row(const std::string& name, std::uint64_t row) = 0;
    // Optional native 68 B/group symmetric int4_g128 row-block export (zero FP32 unpack/requantize). Default: unavailable.
    [[nodiscard]] virtual bool pack_int4_g128(const std::string& /*name*/, std::vector<std::uint8_t>& /*out*/,
                                              std::uint64_t& /*rows*/, std::uint64_t& /*cols*/) {
        return false;
    }
};

// Random weights with the pack's names and shapes for `config` (deterministic in seed). Tensors whose name contains
// `reseed_filter` (non-empty) are drawn from seed + 1: a way to perturb one component in tests.
[[nodiscard]] std::unique_ptr<Weights> synthetic_weights(const Config& config, std::uint64_t seed,
                                                         const std::string& reseed_filter = {});
// The pack's tensors (all parts of a split GGUF), decoded on first use by the shared decoders.
[[nodiscard]] std::unique_ptr<Weights> pack_weights(const std::vector<std::filesystem::path>& parts);

// Router of a LatentMoE layer: selection key = sigmoid(logit) + bias, top_k by key (lower id on ties); weights =
// unbiased scores of the selection / (their sum in ascending expert id + 1e-20) * scale. Ids ascending.
struct Route {
    std::vector<std::uint32_t> ids;
    std::vector<float> weights;
};
[[nodiscard]] Route route(const std::vector<float>& logits, const std::vector<float>& bias, std::uint32_t top_k, float scale);

// Host threads for the oracle's large row loops (default 1). Each row is one independent declared dot, so the thread
// count never changes a bit; it only bounds the oracle's wall time on the real pack. A loop is split only when
// rows x width >= min_work (tests pass 1 to split the tiny model's loops).
void set_ref_threads(unsigned threads, std::size_t min_work = std::size_t{1} << 20) noexcept;

// Engram table rows through the shared hash (strix/engram/hasher.hpp): the Spec of the configuration (the same adapter as
// the pack loader, hy4::engram_spec) and the flat-table base of each Engram layer. Rows of position q of a token
// history at Engram layer ordinal `ordinal`, heads order-2 first, then order-3; the pad id before the sequence start;
// ids >= the reference table size read the pad's compressed id.
[[nodiscard]] engram::Spec engram_spec(const Config& config);
class EngramRows {
public:
    explicit EngramRows(const Config& config);
    [[nodiscard]] std::uint32_t columns() const noexcept { return hasher_.columns(); }
    // rows.size() == columns(); flat-table rows (per_layer_token_embd.weight row ids).
    void at(std::span<const std::uint32_t> tokens, std::uint32_t q, std::uint32_t ordinal, std::span<std::uint64_t> rows) const;
    // rows.size() == columns(); layer-local rows (for multi-table Engram readers where table == ordinal).
    void at_local(std::span<const std::uint32_t> tokens, std::uint32_t q, std::uint32_t ordinal, std::span<std::uint64_t> rows) const;

private:
    engram::Hasher hasher_;
    std::vector<std::uint64_t> base_;  // [Engram layer] first row of the layer inside the one flat table
};

class HostRef {
public:
    HostRef(Config config, Weights& weights, core::RoutedReference* operators = nullptr);
    ~HostRef();
    HostRef(const HostRef&) = delete;
    HostRef& operator=(const HostRef&) = delete;
    // Feeds one token at the next position; returns the FP32 logits of the next token.
    const std::vector<float>& step(std::uint32_t token);
    [[nodiscard]] std::uint32_t position() const noexcept;
    [[nodiscard]] std::uint32_t next_token() const noexcept;  // argmax of the last logits, lower index on ties
    [[nodiscard]] const Config& config() const noexcept;
    // Read-only taps for a drafter that shares this model's state (DFly2 KV Share + last-layer hidden); no bit change.
    // The latent row of `layer` at `position`: [kv_lora (kv_a_norm output) | qk_rope (after RoPE)], as cached.
    [[nodiscard]] const std::vector<float>& latent_row(std::uint32_t layer, std::uint32_t position) const;
    // The last step's hc_head output (the one stream before output_norm) or, when `normed`, the output_norm output.
    [[nodiscard]] const std::vector<float>& last_hidden(bool normed) const;

    // Next-token (MTP) block (Config::nextn == 1, GGUF block `layers`), the drafter the pack ships:
    //   x = eh_proj(cat(enorm(e(token)), hnorm(h)))           (e = token_embd row, BF16 values)
    //   x = x + attn(attn_norm(x)); x = x + ffn(ffn_norm(x))   (one residual stream: the block has no hc_* tensors;
    //                                                           the same attention / MoE arithmetic as a text layer)
    //   logits = output(shared_head_norm(x))                   (the shared output head)
    // at `position` with its own K/V (positions 0 .. position-1 must be cached: by earlier steps of this block).
    // `h` is the hidden the caller chooses (the target's last_hidden at position, or this block's previous `hidden`
    // when chaining drafts). The step never touches the text layers' state.
    struct NextnStep {
        std::vector<float> logits;
        std::vector<float> hidden;  // x before shared_head_norm
        std::vector<float> normed;  // shared_head_norm(x): the head's input
        std::uint32_t argmax = 0;   // lower index on ties
    };
    [[nodiscard]] NextnStep nextn_step(std::uint32_t token, const std::vector<float>& h, std::uint32_t position);
    // Drops the block's cached positions >= `positions` (rollback of rejected drafts).
    void nextn_truncate(std::uint32_t positions);
    [[nodiscard]] std::uint32_t nextn_positions() const noexcept;

private:
    struct State;
    std::unique_ptr<State> state_;
};

}  // namespace strix::hy4
