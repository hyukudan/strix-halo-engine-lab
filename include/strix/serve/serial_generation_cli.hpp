#pragma once

#include "strix/exec/descriptor.hpp"
#include "strix/spec/draft/dual_sam_policy.hpp"
#include "strix/spec/selector/chain_arm.hpp"
#include "strix/quality/scl.hpp"
#include "strix/serve/qgate_runner.hpp"
#include "strix/serve/repetition_guard.hpp"
#include "strix/token_sampling.hpp"

#include <functional>

namespace strix::moe { class RouteTap; }
#include <vector>

#include <cstdint>
#include <limits>
#include <filesystem>
#include <iosfwd>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>

namespace strix::session {
class EmbedTable;
}

namespace strix::spec {
class BlockDrafter;
struct BlockConfig;
class ChainDrafter;
class VerifyTarget;
}

namespace strix::serve {

class BpeTokenizer;
class ApiMediaAdapter;

enum class CliSpeculation { off, automatic, verify, lookup };

// Bind one positional-checkpoint CLI family. The decoder consumes all prompt
// IDs at prefill, then one emitted ID per decode. Each call returns checked
// first-max and also fills the full output row when the span is nonempty.
class SerialGenerationDecoder {
public:
    virtual ~SerialGenerationDecoder() = default;
    virtual std::uint32_t prefill(std::span<const std::uint32_t>, std::span<float>) = 0;
    // Prefill of a prompt that holds virtual ids (session/embed_rows.hpp) resolved by `table`: the rows of those
    // ids come from the table instead of the embedding table. A family without provided rows refuses a table;
    // a null table is the plain prefill.
    virtual std::uint32_t prefill_embedded(std::span<const std::uint32_t> ids,
                                           const std::shared_ptr<const session::EmbedTable>& table,
                                           std::span<float> logits);
    virtual std::uint32_t decode(std::uint32_t, std::span<float>) = 0;
    // Optional sampled decode on the device (strix/token_sampling_device.hpp): the step keeps its logits row on the
    // device and the shared device sampler decides it with `sampler`'s uniforms for `position` (the decision
    // sampler.decide makes over the host row), counted in `sampler`; the row is never copied to the host.
    [[nodiscard]] virtual bool samples_on_device() const { return false; }
    virtual std::uint32_t decode_sampled(std::uint32_t token, TokenSampler& sampler, std::uint64_t position);
    virtual spec::VerifyTarget* verify_target() { return nullptr; }
    // Includes the anchor. Zero declines the requested mode.
    virtual std::uint32_t max_verify_rows(CliSpeculation) const { return 0; }
    // A native pass consumes device proposals, appends the target rows and
    // publishes the decided prefix before returning. An empty reply declines
    // this window before submission so the caller may decode one plain row.
    [[nodiscard]] virtual bool admits_resident_speculation(const TokenSampler*) const { return false; }
    virtual exec::ResidentDraftVerifyOutput resident_speculation_step(std::uint32_t, std::uint32_t, std::uint32_t,
        std::uint32_t, TokenSampler*) { return {}; }
    // Optional, request-owned drafter. Called after prefill for greedy auto.
    virtual spec::ChainDrafter* chain_drafter(std::uint32_t, std::uint32_t) { return nullptr; }
    // Optional: several request-owned drafters for the shared per-regime selector (spec::ArmSelector), asked after
    // prefill for greedy auto before chain_drafter; two or more arms replace the single chain. Arm 0 is the fallback
    // (always available). Per arm: probe_min_tokens (probe it only while the active arm emits at least this many
    // tokens per pass), wins_ties (it takes inconclusive probes: stated from device receipts) and probe_max_tokens
    // (probe it only while the active arm emits at most this many tokens per pass). Never changes ids.
    using ChainArm = spec::ChainArm;  // strix/spec/chain_arm.hpp (the served lane declares the same arms)
    virtual std::vector<ChainArm> chain_arms(std::uint32_t, std::uint32_t) { return {}; }
    // Optional engine data for the shared speculator (auto and lookup): arbiter windows, the copy + chain hybrid,
    // chain cost seeds. Called before the request's mode settings (block width, forced lookup, diagnostic prices),
    // which win. Never changes emitted ids.
    virtual void tune_speculation(spec::BlockConfig&) const {}
    // Optional engine cost seeds (verify walls per row, chain survival), after construction. Skipped by the
    // `verify` diagnostic, which prices every row equally.
    virtual void seed_speculation(spec::BlockDrafter&) const {}
    // Device identity of the verify target (backend, device name, link): with one, auto and lookup persist their
    // measured verify walls per (executable, device, model, policy) through the shared cost table and seed the next
    // run from them (strix/spec/verify_cost_table.hpp; off: STRIX_COST_TABLE=0). Empty (default): nothing persists.
    [[nodiscard]] virtual std::string verify_cost_device() const { return {}; }
    // SCL contrast tap (strix/quality/scl_decode.hpp, a decoder loaded with SerialGenerationLoad::scl): writes the head
    // scores of the declared tap row (`layer`, the family's tap_layer) of the last decoded row; false: no tap row.
    virtual bool scl_tap_scores(std::uint32_t layer, std::span<float> scores) {
        (void)layer;
        (void)scores;
        return false;
    }
    // Optional: return to an empty context for a new request in the same load (positions and chunk capacity
    // unchanged), with the bits of a fresh load. false (default): unsupported; the Q-gate runner then reloads.
    virtual bool rewind() { return false; }
    // Optional: record every MoE router call into `tap` from now on (nullptr: stop). false: no route tap here.
    virtual bool set_route_tap(moe::RouteTap* tap) {
        (void)tap;
        return false;
    }
};

struct SerialGenerationLoad {
    const std::string& checkpoint;
    std::uint32_t positions;
    std::uint32_t prefill_chunk;
    bool packed_decode;
    // Maximum useful target width for a speculative request (greedy, or sampled
    // when the family declares sampled_speculation), or zero.
    // Backends cap this to their verifier's supported widths.
    std::uint32_t verify_rows = 0;
    // The request's speculation mode (off when verify_rows is zero): a decoder loads its drafter only when it may run.
    CliSpeculation speculation = CliSpeculation::off;
    // Rows the final prefill chunk takes beyond prefill_chunk (prompt_windows::append_chunks tail_rows); the decoder's
    // chunk capacity is prefill_chunk + prefill_tail. Zero unless the family opts in (prefill_tail_divisor).
    std::uint32_t prefill_tail = 0;
    std::uint32_t prompt_tokens = 0;
    // SCL drives the decode (options.scl on, the family binds it, greedy): the decoder loads its drafter for the
    // lookahead branches, records its tap row and admits verify_rows scored window rows. False: nothing changes.
    bool scl = false;
    // Both the production load and the Q-gate arms use the resolved parameters.
    quality::scl::Params scl_params{};

    void enable_scl(quality::scl::Params params) {
        params.on = true;
        quality::scl::validate(params);
        scl = true;
        scl_params = params;
        speculation = CliSpeculation::off;
        verify_rows = params.depth - 1U;
    }
};

// Image input of --messages: owns the family's media adapter (e.g. vision::ApiMediaBridge over its VisionAdapter,
// encoder backend, weights and interner) for one run.
// Device and file number of the file `path` names now (links followed; nullopt: nothing there). Equal keys name one
// file, whatever the paths (hard links, links, aliases).
struct FileKey {
    std::uint64_t device{}, file{};
    bool operator==(const FileKey&) const = default;
};
[[nodiscard]] std::optional<FileKey> file_key(const std::filesystem::path& path);
[[nodiscard]] std::optional<FileKey> descriptor_file_key(int descriptor);  // of an open C runtime descriptor

class SerialMediaInput {
public:
    virtual ~SerialMediaInput() = default;
    [[nodiscard]] virtual ApiMediaAdapter& adapter() = 0;
    // Keys of the handles the input read (config sidecars, weights): the CLI refuses a --logits output that is one of
    // those files, before any device work.
    [[nodiscard]] virtual std::vector<FileKey> input_keys() const { return {}; }
    // Runs the language model load of `checkpoint`. An input that read weights from the checkpoint makes the load
    // read that same opened file (not a second lookup of the name) and refuses a load that did not.
    virtual void load_checkpoint(const std::string& checkpoint, const std::function<void()>& load) const {
        static_cast<void>(checkpoint);
        load();
    }
};

struct SerialGenerationFamily {
    std::string_view executable, diagnostic_name, checkpoint_argument;
    std::uint32_t input_vocabulary, output_vocabulary, max_context, eos;
    std::function<std::unique_ptr<SerialGenerationDecoder>(const SerialGenerationLoad&)> load;
    // A family opts into the native chunk control with a positive default and
    // into raw text by binding its tokenizer asset validator.
    std::uint32_t default_prefill_chunk = 0;
    bool supports_packed_decode = false;
    bool report_load_timing = false;
    std::shared_ptr<const BpeTokenizer> (*load_tokenizer)(const std::string&) = nullptr;
    bool packed_decode_default = false;
    std::string (*render_messages)(std::string_view) = nullptr;
    bool supports_speculation = false;
    // The family's verify target decides sampled rows (VerifyTarget::supports_row_rule(true)):
    // speculation then also runs with temperature, emitting the ids of serial sampled decode.
    bool sampled_speculation = false;
    // Speculation mode when --speculation is absent (family data). automatic is lossless (the ids of plain
    // decode, greedy or sampled) and falls back to serial steps when drafting does not pay.
    CliSpeculation default_speculation = CliSpeculation::off;
    // Optional image input of --messages (both set or neither). media opens the family's adapter for the
    // checkpoint; render_media_messages renders a body whose image parts the shared media layer has normalized
    // ({"type": "image", "media": k}), writing the adapter's placeholder once per part. Without them, a body
    // with images is rendered by render_messages, which refuses image parts.
    std::function<std::unique_ptr<SerialMediaInput>(const std::string& checkpoint)> media = {};
    std::string (*render_media_messages)(std::string_view) = nullptr;
    // Opt-in tail absorption for a family whose prefill bits do not depend on chunk boundaries: a prompt longer than
    // its chunk ends with one chunk that also takes a remainder of up to chunk / prefill_tail_divisor rows instead of
    // a short extra chunk (prefill_tail_rows). Zero = greedy chunks.
    std::uint32_t prefill_tail_divisor = 0;
    // Chunk the implicit default falls back to when the decoder fails to allocate it (never an explicit --prefill-chunk);
    // zero: no fallback. See prefill_chunk_fallback.hpp.
    std::uint32_t prefill_chunk_fallback = 0;
    // Optional intermediate pressure candidate. Both fallback schedules must consist of full chunks.
    std::uint32_t prefill_chunk_intermediate = 0;
    // The model TOML's [speculation.probe_loss] value for this build's backend (spec::resolve_probe_loss). Default:
    // the fixed re-probe interval unless STRIX_SPEC_PROBE_LOSS is set.
    double speculation_probe_loss = 0.0;
    // The model TOML's [drafter.policy] probe_drafts row (spec::ArmSelectorConfig::probe_drafts): a probe episode of the
    // several-drafter selector measures the probed arm drafting. Default: the recorded policy.
    bool speculation_probe_drafts = false;
    spec::AdaptiveDraftPolicy adaptive_draft{};
    // SCL defaults declared by the model (strix/quality/scl.hpp; off unless --scl / STRIX_SCL turns it on) and whether
    // this engine binds the SCL epilogue. An unbound engine reports the request as declined and decodes as with off.
    quality::scl::Params scl_defaults{};
    bool scl_bound = false;
    // Optional quality lever of the Q-gate runner (qgate_runner.hpp), built per loaded decoder. Unbound: --qgate refuses.
    std::function<std::unique_ptr<QualityLever>(SerialGenerationDecoder&, const SerialGenerationLoad&)> quality_lever = {};
};

// Tail rows for a prompt of prompt_size rows in chunks of `chunk` (already clamped to the prompt): the remainder after
// the full chunks when it is at most chunk / divisor, else 0. The decoder's chunk capacity grows only by an absorbed tail.
[[nodiscard]] constexpr std::uint32_t prefill_tail_rows(std::uint32_t prompt_size, std::uint32_t chunk,
                                                        std::uint32_t divisor) {
    if (divisor == 0U || chunk == 0U || prompt_size <= chunk) return 0U;
    const auto remainder = prompt_size % chunk;
    return remainder != 0U && remainder <= chunk / divisor ? remainder : 0U;
}

struct SerialGenerationOptions {
    std::vector<std::uint32_t> prompt;
    const char* text{};
    const char* messages{};
    const char* tokenizer{};
    const char* tokenize_file{};
    const char* logits{};
    std::uint32_t generate{}, prefill_chunk{};
    bool prefill_chunk_explicit{};
    bool packed_decode{};
    bool generate_requested{}, sampling_requested{};
    bool speculation_requested{};  // --speculation was given (an engine's resolved default applies otherwise)
    TokenSamplingPolicy sampling;
    TokenSamplerOptions sampler_options;
    CliSpeculation speculation = CliSpeculation::off;
    quality::scl::Params scl{};  // resolved --scl / STRIX_SCL (off by default)
    RepetitionMode loop_guard = RepetitionMode::off;
    QgateOptions qgate{};        // resolved --qgate* / STRIX_QGATE* (off unless a prompts file is named)
    spec::SamConfig dual_sam{};  // standalone loads the lookup target, hybrid admits the automatic model chain
};

// The Q-gate multi-prompt mode of run_serial_generation (qgate_runner.hpp); out receives the receipt line.
void run_qgate(const std::string& checkpoint, const SerialGenerationOptions&, const SerialGenerationFamily&,
               std::ostream& out);

using SerialCliOption = std::function<bool(std::string_view, const std::function<const char*()>&)>;

SerialGenerationOptions parse_serial_generation_cli(int argc, char** argv, const SerialGenerationFamily&,
                                                    const SerialCliOption& extra = {});
void run_serial_generation(const std::string& checkpoint, SerialGenerationOptions,
                           const SerialGenerationFamily&, std::ostream&,
                           const std::function<void()>& on_loaded = {});

// Owns common flags, context admission, sampling, stream output and timing.
int run_serial_generation_cli(int argc, char** argv, const SerialGenerationFamily& family,
                              std::ostream& out, std::ostream& error);

}  // namespace strix::serve
