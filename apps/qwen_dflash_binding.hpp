#pragma once
// --dflash DIR on Qwen: the shared block drafter (spec::dflash::PostMixDrafter) reads one H-wide row of the residual
// of each of the drafter's capture layers and the model's resident token embedding and output head in their
// checkpoint layout (Q8_0, Q5_1, Q4_K, Q6_K, BF16, F16 or F32 rows, read in place: no copy of either table). The
// target carries hc_count residual streams, so "the hidden state after layer L" has more than one H-wide reading;
// --dflash-tap names the one the plane stores (spec::TargetTapPoint):
//   stream0       stream 0 of the residual after layer L's MLP injection;
//   mean          the mean over the streams of that residual;
//   block-input   the collapsed row layer L + 1 feeds its first block (its attention input mix of that residual).
// Without the option the model's declared row is used ([drafter.policy] block_drafter_tap), stream0 for a model that
// declares none. Two arms:
//
// - speculation (--dflash-speculate; the default with --dflash under --profile fast / turbo on the MTP route): the
//   drafter is the external block proposal source of the MTP route's greedy cycles
//   (HipMtpGreedyRuntime::set_block_proposer). Before each cycle it proposes up to block - 1 ids after the pending
//   id; the route's verify window (HipMtpWindowVerifier: the same 2/4/8-row owners, deferred GDN rows, prefix
//   acceptance and checkpoint restore as MTP drafts) evaluates [pending, proposal...] in one target pass and commits
//   1 + accepted rows. Every emitted id is the target's own greedy selection, so the generated ids equal those of the
//   same command without --dflash. The taps of the target rows the drafter can read reach the plane: serial rows of
//   the target producer, every verify-window row and the rows of every tiled prompt block that a later anchor's
//   context reaches (spec::dflash::prefill_tap_rows); the plane commits by the target's frontier at each cycle, so
//   the next proposal reads the taps of the accepted tail. A cycle the drafter cannot serve (a plane whose held rows
//   do not cover the anchor's context yet, a sampled or constrained request) runs the route's own drafts.
// - acceptance (--dflash-score-only; the default otherwise): the serial route (--no-mtp). The drafter proposes at
//   every round anchor and the proposal is compared with the ids the target then commits by itself; no target row
//   reads a draft. Prompt rows a tiled prefill or a known-row window computes are tapped like the speculation arm's.
//
// The head of the proposal rows (--dflash-head auto|stored): the rot-lut image the target bound for its own output
// head when there is one (hip_rot_lut::DraftHead), otherwise the stored head in place. The model's shortlist head
// ([drafter.policy.block_shortlist]) scores the static ids, the control ids and the hot-rare slots of either instead:
// under the fast and turbo profiles on STRIX_DFLASH_SHORTLIST_HEAD=1, or unset when the model declares default_on
// (Qwen4-35B-A3B declares it off: the full head on every pass). Drafts only.
//
// The drafter runs on a device stream of this binding's own (detail::Held::stream), never on the default stream: the
// target's taps reach it in event order (PostMixState::order_producers) and its draft pass can be recorded and
// replayed (default on, STRIX_DFLASH_GRAPH=0 or --no-graph keeps every pass eager; the runtime records no graph on the
// default stream). --baseline and a YaRN run keep the eager incumbent unless the switch is set (resolve()).
//
// Model-specific content of this file: which serial step carries each tap row (the expanded-hidden write of
// mlp_inject; the hidden write of the next layer's attn_hyper_mix for block-input), the two tensor names, and the
// policy values of the model file (tap row, shortlist head, burst policy). Every kernel is shared.
#include "strix/spec/dflash/rot_lut_projector.hpp"
#include "hip_decode_options.hpp"
#include "qwen_dflash_taps.hpp"
#include "strix/dispatch_resources.hpp"
#include "strix/execution_runtime.hpp"
#include "strix/hip_check.hpp"
#include "strix/hip_known_prefix_window.hpp"
#include "strix/hip_launch_context.hpp"
#include "strix/hip_rot_lut_binding.hpp"
#include "strix/hip_rot_lut_draft_head.hpp"
#include "strix/levers.hpp"
#include "strix/model_contract.hpp"
#include "strix/model_data/qwen4_35b_a3b.hpp"
#include "strix/model_manifest.hpp"
#include "strix/model_runtime_binding.hpp"
#include "strix/profiles/qwen_drafter.hpp"
#include "strix/spec/dflash/dflash_drafter.hpp"
#include "strix/spec/dflash/post_mix_drafter.hpp"
#include "strix/spec/dflash/post_mix_ledger.hpp"
#include "strix/spec/mtp/hip_mtp_window_verifier.hpp"
#include "strix/spec/mtp/mtp_window_controller.hpp"

#include <algorithm>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <iostream>
#include <limits>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace strix::qwen_dflash {

enum class Arm : std::uint8_t { none, acceptance, speculation };

// The arm a command runs, from its options alone.
[[nodiscard]] inline Arm arm(const decode_cli::Options& o) {
    if (o.dflash_directory.empty()) return Arm::none;
    if (o.dflash_score_only) return Arm::acceptance;
    if (o.dflash_speculate) return Arm::speculation;
    using Tier = decltype(o.product_profile.profile);
    const auto tier = o.product_profile.profile;
    return (tier == Tier::fast || tier == Tier::turbo) && o.mtp.enabled ? Arm::speculation : Arm::acceptance;
}
[[nodiscard]] inline const char* arm_name(Arm a) noexcept {
    return a == Arm::speculation ? "speculation" : a == Arm::acceptance ? "acceptance" : "none";
}

// The row of a tapped layer the plane stores: --dflash-tap (the parser admits only these names), otherwise the row
// the model file declares, otherwise stream 0.
[[nodiscard]] inline spec::TargetTapPoint tap_point(const decode_cli::Options& o, std::string_view model_name) noexcept {
    std::string_view name = o.dflash_tap;
    if (name.empty() && model_name == model_data::qwen4_35b_a3b::name)
        name = model_data::qwen4_35b_a3b::drafter::policy::block_drafter_tap;
    if (name == "mean") return spec::TargetTapPoint::post_mix_stream_mean;
    if (name == "block-input") return spec::TargetTapPoint::block_input;
    return spec::TargetTapPoint::post_mix_stream0;
}

// Option settlement before the MTP route is validated and its owners are built: the speculation arm withdraws the
// default wide copy cycle (its wide forward runs on prompt-block owners outside the verify window, so its rows would
// reach the target without their drafter taps). An explicit --mtp-copy-wide-rows is refused by validate().
//
// The draft graph of the block drafter is on by default (STRIX_DFLASH_GRAPH). --baseline keeps the eager incumbent, and
// the graph was not audited for YaRN (apps/qwen_yarn_admission.inc admits only its 0): with the switch unset, both
// publish 0 before the drafter reads it. An explicit value is left as given.
inline void resolve(decode_cli::Options& o) {
    if (arm(o) == Arm::none) return;
    if (o.baseline || o.rotary.mode() == RotaryMode::yarn) {
        const char* const graph = levers::raw("STRIX_DFLASH_GRAPH");
        if ((graph == nullptr || graph[0] == 0) && !levers::publish_and_export("STRIX_DFLASH_GRAPH", "0"))
            throw std::runtime_error("--dflash: cannot publish the draft graph off control");
    }
    if (arm(o) != Arm::speculation) return;
    if (o.mtp.copy_wide_default || o.mtp.copy_wide_auto)
        decode_cli::withdraw_mtp_copy_wide(o, "--dflash speculation: the block drafter supplies the verify windows");
}

// Requests an arm cannot serve are refused by name before any device work.
inline void validate(const decode_cli::Options& o) {
    const auto a = arm(o);
    if (a == Arm::none) {
        if (!o.dflash_rot_lut_pack.empty()) throw std::invalid_argument("--dflash-rot-lut: requires --dflash DIR");
        if (o.dflash_speculate || o.dflash_score_only)
            throw std::invalid_argument("--dflash-speculate / --dflash-score-only: require --dflash DIR");
        if (!o.dflash_tap.empty()) throw std::invalid_argument("--dflash-tap: requires --dflash DIR");
        if (!o.dflash_head.empty()) throw std::invalid_argument("--dflash-head: requires --dflash DIR");
        return;
    }
    if (a == Arm::acceptance) {
        if (o.http_serve)
            throw std::invalid_argument("--dflash: the acceptance arm is a single-request command line route "
                                        "(--dflash-speculate serves HTTP on the MTP route)");
        if (o.mtp.enabled)
            throw std::invalid_argument("--dflash: the acceptance arm runs on the serial route: pass --no-mtp, or "
                                        "--dflash-speculate for the verify-window arm");
        if (o.execution.mode != DecodeExecutionMode::eager)
            throw std::invalid_argument("--dflash: eager execution only (a replayed graph carries no taps)");
        if (o.generate_tokens == 0U) throw std::invalid_argument("--dflash: requires --generate N");
        return;
    }
    if (!o.mtp.enabled)
        throw std::invalid_argument("--dflash-speculate: the verify window is the MTP route's (drop --no-mtp, or pass "
                                    "--dflash-score-only for the acceptance arm)");
    if (o.mtp.window_rows == 0U)
        throw std::invalid_argument("--dflash-speculate: the MTP route has no verify window (--mtp-window-rows)");
    if (decode_cli::mtp_sampling(o.mtp))
        throw std::invalid_argument("--dflash-speculate: greedy decoding only (sampled cycles keep the MTP drafts)");
    if (!o.mtp.copy_wide_rows.empty())
        throw std::invalid_argument("--dflash-speculate: drop --mtp-copy-wide-rows (wide rows carry no drafter taps)");
    if (!o.mtp.cohort.empty())
        throw std::invalid_argument("--dflash-speculate: --mtp-cohort lanes own their target producers; serve the "
                                    "cohort over HTTP with an explicit --http-batch N");
    if (!o.http_serve && o.generate_tokens == 0U) throw std::invalid_argument("--dflash: requires --generate N");
}

namespace detail {

// A [vocab][hidden] matrix of the pack as the drafter can read it.
struct Table {
    const void* original = nullptr;      // the tensor's resident address (the key of a bound image)
    const std::uint8_t* rows = nullptr;  // nullptr: not a layout the drafter reads in place (`refusal` says why)
    std::uint32_t ggml_type = 0U;
    std::string refusal;
};
[[nodiscard]] inline Table table(const ModelManifest& manifest, const ModelRuntimeBinding& residency,
                                 const ModelContract& model, std::string_view name) {
    for (std::size_t i = 0U; i < manifest.tensors.size(); ++i) {
        const auto& tensor = manifest.tensors[i];
        if (tensor.name != name) continue;
        const auto* bound = find_runtime_tensor_binding(residency, static_cast<std::uint32_t>(i));
        if (!bound || bound->address == 0U || bound->storage == RuntimeTensorStorage::remote)
            throw std::invalid_argument("--dflash: " + std::string(name) + " is not resident on this node");
        Table out;
        out.original = reinterpret_cast<const void*>(bound->address);
        out.ggml_type = tensor.ggml_type;
        const auto bytes = spec::dflash::post_mix_table_bytes(tensor.ggml_type, static_cast<std::uint32_t>(model.vocab_size),
                                                              static_cast<std::uint32_t>(model.hidden_size));
        // The resident bytes are the checkpoint's rows: a Q8_0 matrix in its native block order, any other type as
        // stored (a repacked image is another layout).
        const bool as_stored = tensor.ggml_type == 8U ? tensor.source_q8_layout == q8_decode::Layout::native
                                                      : bound->storage != RuntimeTensorStorage::repacked_cache;
        if (bytes == 0U)
            out.refusal = "its tensor type " + std::to_string(tensor.ggml_type) + " is not one the drafter reads in "
                          "place (Q8_0, Q5_1, Q4_K, Q6_K, BF16, F16, F32 rows of whole blocks)";
        else if (!as_stored) out.refusal = "its resident image is repacked";
        else if (bound->bytes < bytes) out.refusal = "its resident image is shorter than [vocab][hidden]";
        else out.rows = reinterpret_cast<const std::uint8_t*>(bound->address);
        return out;
    }
    throw std::invalid_argument("--dflash: the pack has no " + std::string(name));
}

// The drafter's own device stream (non-blocking). The default stream would serve an eager pass, but the runtime
// refuses to record a graph on it, so a requested draft graph would never be captured.
class DrafterStream {
public:
    DrafterStream() {
        hip_check(hipStreamCreateWithFlags(&stream_, hipStreamNonBlocking), "--dflash: create the drafter's stream");
    }
    ~DrafterStream() {
        if (stream_ == nullptr) return;
        (void)hipStreamSynchronize(stream_);  // nothing of the drafter is in flight when its stream goes
        (void)hipStreamDestroy(stream_);
    }
    DrafterStream(const DrafterStream&) = delete;
    DrafterStream& operator=(const DrafterStream&) = delete;
    [[nodiscard]] hipStream_t get() const noexcept { return stream_; }

private:
    hipStream_t stream_ = nullptr;
};

// What a drafter reads besides the model's tables; outlives the drafter.
struct Held {
    DrafterStream stream;                                   // first: destroyed after everything that ran on it
    std::unique_ptr<dflash_rot_lut::Projector> projector;  // --dflash-rot-lut: images of the drafter's projections
    std::unique_ptr<hip_rot_lut::DraftHead> head;          // the image the target bound for its own output head
    std::string embedding, head_name;                      // for the binding record
};

// The optional rot-lut images, admitted against the drafter's own config and checkpoint digest.
[[nodiscard]] inline std::unique_ptr<dflash_rot_lut::Projector> projector(const decode_cli::Options& o) {
    if (o.dflash_rot_lut_pack.empty()) return {};
    const std::filesystem::path directory(o.dflash_directory);
    return std::make_unique<dflash_rot_lut::Projector>(std::filesystem::path(o.dflash_rot_lut_pack),
                                                       directory / "model.safetensors",
                                                       spec::dflash::open_asset(directory).config);
}

// Verify launches of the MTP route a block proposal can take: the serial row and the window owners up to
// --mtp-window-rows (the planner's cost table buckets).
[[nodiscard]] inline spec::dflash::BurstDepthRoute proposal_route(const decode_cli::Options& o) {
    spec::dflash::BurstDepthRoute route;
    route.lanes = 1U;
    route.verify_widths.push_back(1U);
    for (std::uint32_t rows = 2U; rows <= o.mtp.window_rows; rows *= 2U) route.verify_widths.push_back(rows);
    return route;
}

[[nodiscard]] inline spec::dflash::PostMixDrafterBinding binding(const decode_cli::Options& o, const ModelContract& model,
    const ModelManifest& manifest, const ModelRuntimeBinding& residency, Held& held,
    spec::ParallelDrafter* parallel = nullptr, hipStream_t stream = nullptr, bool fixed_width = false) {
    constexpr auto limit = std::numeric_limits<std::uint32_t>::max();
    if (model.hidden_size > limit || model.hc_count > limit || model.hidden_layers > limit ||
        model.vocab_size > limit || o.context_tokens > limit)
        throw std::invalid_argument("--dflash: the model exceeds the drafter's ranges");
    spec::dflash::PostMixDrafterBinding b;
    b.directory = o.dflash_directory;
    b.stream = stream ? stream : held.stream.get();
    b.parallel = parallel;
    b.projector = held.projector.get();
    b.tier = o.product_profile.profile;
    b.schedule = profile::drafter::post_mix_schedule(b.tier, o.baseline);
    b.hidden = static_cast<std::uint32_t>(model.hidden_size);
    b.streams = static_cast<std::uint32_t>(model.hc_count);
    b.target_layers = static_cast<std::uint32_t>(model.hidden_layers);
    b.vocab = static_cast<std::uint32_t>(model.vocab_size);
    b.max_positions = static_cast<std::uint32_t>(o.context_tokens);
    b.tap_point = tap_point(o, model.name);

    const auto embed = table(manifest, residency, model, "token_embd.weight");
    if (!embed.rows) throw std::invalid_argument("--dflash: token_embd.weight cannot be read in place: " + embed.refusal);
    b.embed = embed.rows;
    b.embed_rows = b.vocab;
    b.embed_ggml_type = embed.ggml_type;
    held.embedding = std::string(spec::dflash::post_mix_table_name(embed.ggml_type)) + "-in-place";

    // The head: the image the target bound for its own head (a rot-lut pack), unless --dflash-head stored; otherwise
    // the stored rows.
    const auto head = table(manifest, residency, model, "output.weight");
    if (o.dflash_head != "stored" && hip_rot_lut::bound_count() != 0U)
        if (const auto bound = hip_rot_lut::find_bound(head.original, b.vocab, b.hidden);
            bound && bound->experts == 1U && bound->view.columns % 256U == 0U)
            held.head = std::make_unique<hip_rot_lut::DraftHead>(bound->view, std::static_pointer_cast<const void>(bound));
    if (!held.head && !head.rows)
        throw std::invalid_argument("--dflash: output.weight cannot be read in place and the target bound no head "
                                    "image: " + head.refusal);
    b.head = held.head.get();
    b.head_table = head.rows;
    b.head_ggml_type = head.rows ? head.ggml_type : 8U;
    held.head_name = held.head ? std::string(held.head->identity())
                               : std::string(spec::dflash::post_mix_table_name(head.ggml_type)) + "-in-place";

    // Policy of the model file; other models leave it unset.
    if (model.name == model_data::qwen4_35b_a3b::name) {
        namespace policy = model_data::qwen4_35b_a3b::drafter::policy::block_shortlist;
        b.shortlist.vocab = b.vocab;
        b.shortlist.static_rows = static_cast<std::uint32_t>(policy::static_rows);
        b.shortlist.dynamic_rows = static_cast<std::uint32_t>(policy::dynamic_rows);
        b.shortlist.control[0] = {static_cast<std::uint32_t>(policy::control_begin),
                                  static_cast<std::uint32_t>(policy::control_end)};
        b.shortlist.control_ranges = 1U;
        b.pressure = {static_cast<unsigned>(policy::miss_window), static_cast<unsigned>(policy::miss_trigger)};
        b.shortlist_default = policy::default_on;
    }
    // The width planner of the speculation arm: the model's burst policy on this route's verify launches. The plan
    // is recorded every round; it shortens the proposal only under the burst depth lever (STRIX_MTP_BURST_DEPTH).
    if (arm(o) == Arm::speculation && o.mtp.window_rows >= 2U)
        if (const auto policy = qwen::drafter::burst_depth_policy(model.name)) {
            b.width_planner = spec::dflash::burst_planner_config(*policy, proposal_route(o));
            b.pass_max_block = policy->max_block;
            b.width_cut = decode_cli::mtp_burst_depth_admission(o, true) == spec::dflash::BurstDepthAdmission::on;
        }
    // The adaptive width of the speculation arm (STRIX_DFLASH_WIDTH_ADAPT, default on; the same switch as the window
    // controller's width choice for these cycles): the gears of the policy above, recent acceptance and the
    // arbitration with the route's own drafts. Scheduling only: the target verifies every row.
    b.width_adapt = arm(o) == Arm::speculation && !o.baseline && mtp_external_width_adapt_default();
    // The block arm has already paid for its entire pass. Its own logistic width cut is automatic
    // with adaptation; an explicit burst control (including =0) still owns that decision.
    const char* const burst_control = levers::raw("STRIX_MTP_BURST_DEPTH");
    if (b.width_adapt && b.width_planner && burst_control == nullptr) b.width_cut = true;
    // Pass carry (STRIX_DFLASH_PASS_CARRY=1, opt-in): the B16 gear on a route whose widest verify window has 8 rows.
    // One pass drafts the gear's 15 ids; the window verifies 7 and, when it accepts them all and the target's next
    // id is the drafted one, the next window verifies the other 7 with no second pass. It needs the adaptive width
    // and the gears; an explicit STRIX_MTP_BURST_DEPTH=0 keeps every pass at one window, as does baseline.
    const bool burst_off = burst_control != nullptr && std::string_view(burst_control) == "0";
    b.pass_carry = b.width_adapt && b.width_planner.has_value() && !burst_off && mtp_external_pass_carry_default();
    if (fixed_width) b.width_adapt = b.width_cut = b.pass_carry = false;
    return b;
}

[[nodiscard]] inline std::string tap_layers(const spec::dflash::Config& c) {
    std::string layers;
    for (const auto layer : c.target_layers) layers += (layers.empty() ? "" : ",") + std::to_string(layer);
    return layers;
}

}  // namespace detail

// The tap site of a drafter (qwen_dflash_taps.hpp) and the store of one tap row: the row's first write, copied into
// the drafter's plane on the target's execution stream.
[[nodiscard]] inline TapSite tap_site(const spec::dflash::PostMixDrafter& drafter, std::uint64_t hidden,
                                      std::uint64_t streams) {
    return TapSite(drafter.tap_point(), [&drafter](std::uint32_t layer) { return drafter.taps(layer); }, hidden, streams);
}
struct TapStore {
    spec::dflash::PostMixDrafter* drafter;
    const TapSite* site;
    [[nodiscard]] const char* operator()(std::uint32_t layer, const ExecutionDispatchContext& c) const noexcept {
        try {
            const auto row = resolve_dispatch_write(c, 0);
            const auto element = site->element_bytes(row.bytes);
            if (element == 0U) return "a tap row is neither BF16 nor FP32";
            drafter->capture_step_row({layer, c.position, row.address, row.bytes, element,
                                       row.allocation_generation, hip_execution_stream()});
            return nullptr;
        } catch (const std::exception&) {
            return "a tap copy failed";
        }
    }
    [[nodiscard]] const char* finish_step() const noexcept {
        try {
            drafter->finish_step();
            return nullptr;
        } catch (const std::exception&) {
            return "a tap step failed";
        }
    }
};
using PlaneTaps = RowTaps<TapStore>;

// The tap after each tap-carrying step; every other step passes through untouched (acceptance arm).
class TapStage final : public EagerExecutionDispatcher {
public:
    TapStage(EagerExecutionDispatcher& next, spec::dflash::PostMixDrafter& drafter, std::uint64_t hidden,
             std::uint64_t streams)
        : next_(next), drafter_(drafter), site_(tap_site(drafter, hidden, streams)) {}

    void dispatch_kernel(const ExecutionDispatchContext& ctx) override {
        next_.dispatch_kernel(ctx);
        tap(ctx);
    }
    // The MLP injection is a kernel step (the incumbent tap); the input mix of block_input may be a runtime step.
    void dispatch_runtime_step(const ExecutionDispatchContext& ctx) override {
        next_.dispatch_runtime_step(ctx);
        if (site_.block_input()) tap(ctx);
    }
    // A folded pair may not materialise a step's row: a tap-carrying step runs as its own step.
    bool dispatch_kernel_pair(const ExecutionDispatchContext& a, const ExecutionDispatchContext& b) override {
        if (site_.capture_layer(a) || site_.capture_layer(b)) return false;
        return next_.dispatch_kernel_pair(a, b);
    }

    [[nodiscard]] const TapSite& site() const noexcept { return site_; }

private:
    void tap(const ExecutionDispatchContext& ctx) {
        const auto layer = site_.capture_layer(ctx);
        if (!layer) return;
        if (!site_.writes_tap_row(ctx))
            throw std::logic_error("--dflash: the tap-carrying step does not write one row of the tapped form");
        const auto row = resolve_dispatch_write(ctx, 0);
        const auto element = site_.element_bytes(row.bytes);
        if (element == 0U) throw std::logic_error("--dflash: the tap row is neither BF16 nor FP32");
        drafter_.capture(*layer, reinterpret_cast<const void*>(row.address), element, ctx.position,
                         hip_execution_stream());
    }

    EagerExecutionDispatcher& next_;
    spec::dflash::PostMixDrafter& drafter_;
    TapSite site_;
};

namespace detail {
inline void record(std::ostream& out, const char* arm, const spec::dflash::PostMixDrafter& drafter, const TapSite& site,
                   const Held& held, std::string_view route) {
    const auto& c = drafter.config();
    out << "strix-dflash-binding/v1 arm=" << arm << " layers=" << c.layers << " block=" << c.block
        << " max_candidates=" << c.block - 1U << " causal=" << (c.causal_block ? 1 : 0) << " taps=" << tap_layers(c)
        << " tap_point=" << site.name() << " context_rows=" << drafter.context_rows() << route
        << " embedding=" << held.embedding << " head=" << held.head_name << " projections="
        << (held.projector ? held.projector->identity() : std::string_view("bf16")) << '\n';
}
}  // namespace detail

// The acceptance arm on the serial route.
class Binding {
public:
    Binding(const decode_cli::Options& o, const ModelContract& model, const ModelManifest& manifest,
            const ModelRuntimeBinding& residency, EagerExecutionDispatcher& next)
        : prompt_rows_(o.tokens.size()), held_{{}, detail::projector(o), {}, {}, {}},
          drafter_(detail::binding(o, model, manifest, residency, held_)),
          stage_(next, drafter_, model.hidden_size, model.hc_count),
          taps_(stage_.site(), TapStore{&drafter_, &stage_.site()}, o.context_tokens, drafter_.context_rows()) {
        if (drafter_.tap_tail()) taps_.begin_prompt(prompt_rows_);
        else taps_.set_floor(prompt_rows_);
        // The prompt a tiled prefill computes in blocks never passes before_token(): its ids are the shortlist
        // head's context all the same.
        drafter_.context_tokens(o.tokens);
        detail::record(std::cerr, "acceptance", drafter_, stage_.site(), held_, " tap_rows=serial,prompt-block,prompt-window");
    }
    ~Binding() {
        try {
            std::cerr << "strix-dflash-shadow/v1 " << drafter_.stats().json() << '\n';
            std::cerr << "strix-dflash-head/v1 " << drafter_.head_json() << " block_rows_tapped=" << taps_.rows();
            if (!taps_.stopped().empty()) std::cerr << " taps_stopped=\"" << taps_.stopped() << '"';
            std::cerr << '\n';
        } catch (...) {
        }
    }
    Binding(const Binding&) = delete;
    Binding& operator=(const Binding&) = delete;

    [[nodiscard]] EagerExecutionDispatcher& dispatcher() noexcept { return stage_; }
    // A known-row owner of the serial route's prompt (the tiled prefill block, tail and group owners; a known-row
    // window owner): the rows it computes outside the serial dispatcher reach the plane. `plan` is the serial
    // execution the owner's steps index. The owner must be idle; the observer stays for the owner's lifetime.
    void observe(HipKnownPrefixWindow& owner, const CompiledSerialExecution& plan) {
        const auto rows = owner.logical_rows();
        if (!owner.supports_tiled_prefill()) {
            owner.set_window_step_observer([this, rows](std::size_t, const PlaneTaps::RowContext& row) {
                taps_.window(row, rows);
            });
            return;
        }
        auto steps = std::make_shared<const std::vector<std::size_t>>(stage_.site().steps(plan.execution.steps));
        owner.set_prefill_step_observer(
            [this, rows](std::size_t, const PlaneTaps::RowContext& row) { taps_.block(row, rows); },
            [steps](std::size_t step) { return std::binary_search(steps->begin(), steps->end(), step); });
    }
    // Around one native token: `position` is the row the target computes for `token`. Rows an owner computed below
    // it are committed by the target: the plane follows before the drafter looks at it.
    void before_token(std::uint32_t token, std::uint64_t position) {
        (void)drafter_.commit_through(position);
        drafter_.observe(token, position, position >= prompt_rows_);
    }
    void committed(std::uint64_t position) { drafter_.commit(position); }

private:
    std::size_t prompt_rows_;
    detail::Held held_;  // outlives the drafter that reads it
    spec::dflash::PostMixDrafter drafter_;
    TapStage stage_;
    PlaneTaps taps_;
};

// The speculation arm on the MTP route: the proposer of the request's greedy cycles and the taps of the target rows
// of the request's state (bind() hands them to the MTP bridge's parents).
class Speculation {
public:
    using RowContext = PlaneTaps::RowContext;

    Speculation(const decode_cli::Options& o, const ModelContract& model, const ModelManifest& manifest,
                const ModelRuntimeBinding& residency, const CompiledSerialExecution& compiled,
                spec::ParallelDrafter* parallel = nullptr, hipStream_t stream = nullptr, bool fixed_width = false)
        : held_{{}, detail::projector(o), {}, {}, {}},
          drafter_(detail::binding(o, model, manifest, residency, held_, parallel, stream, fixed_width)),
          proposer_(drafter_.block_proposer()), site_(tap_site(drafter_, model.hidden_size, model.hc_count)),
          taps_(site_, TapStore{&drafter_, &site_}, o.context_tokens, drafter_.context_rows()),
          tap_steps_(site_.steps(compiled.execution.steps)) {
        const auto& c = drafter_.config();
        if (tap_steps_.size() != c.target_layers.size())
            throw std::invalid_argument(site_.block_input()
                ? "--dflash: a capture layer has no following layer whose input mix carries its block-input row "
                  "(--dflash-tap stream0 or mean reads the layer's own residual)"
                : "--dflash: a capture layer has no MLP injection step in the serial plan");
        // The CLI knows its prompt here. A served lane receives the prompt length at admission.
        if (!o.http_serve) {
            if (drafter_.tap_tail()) taps_.begin_prompt(o.tokens.size());
            else taps_.set_floor(o.tokens.size());
            drafter_.context_tokens(o.tokens);
        }
        detail::record(std::cerr, "speculation", drafter_, site_, held_,
                       " tap_rows=serial,window,prompt-block verify=mtp-window");
    }
    ~Speculation() {
        try {
            std::cerr << "strix-dflash-speculation/v1 " << drafter_.block_stats().json();
            if (!taps_.stopped().empty()) std::cerr << " taps_stopped=\"" << taps_.stopped() << '"';
            std::cerr << '\n';
            std::cerr << "strix-dflash-head/v1 " << drafter_.head_json() << " block_rows_tapped=" << taps_.rows() << '\n';
        } catch (...) {
        }
    }
    Speculation(const Speculation&) = delete;
    Speculation& operator=(const Speculation&) = delete;

    // The MTP bridge's parents of this request's state (decode_cli::MtpDecodeTargetParents): the proposer, the
    // serial-row observer, the verify-window installer and the tiled prompt's block-row taps.
    template <class Parents>
    void bind(Parents& parents) {
        parents.block_draft.proposer = proposer_;
        if (drafter_.tap_tail())
            parents.block_draft.prompt_rows = [this](std::uint64_t rows) { taps_.begin_prompt(rows); };
        // The binding's decision (speculation arm, not --baseline, STRIX_DFLASH_WIDTH_ADAPT) as the proposer holds it.
        parents.block_draft.width_adapt = drafter_.block_stats().adaptive;
        parents.block_draft.serial = [this](const ExecutionDispatchContext& c) { taps_.tap(c); };
        parents.block_draft.windows = [this](HipMtpWindowVerifier& verifier) { observe(verifier); };
        parents.tiled.tap_steps = [this](std::size_t step) {
            return std::binary_search(tap_steps_.begin(), tap_steps_.end(), step);
        };
        parents.tiled.tap_rows = [this](std::size_t, const RowContext& row, std::uint32_t rows) {
            taps_.block(row, rows);
        };
    }

    [[nodiscard]] bool observes(std::size_t step) const {
        return std::binary_search(tap_steps_.begin(), tap_steps_.end(), step);
    }

    // Every owner of a verify-window verifier: each row of a tapped step (a cohort member's rows end where its
    // session's rows do).
    void observe(HipMtpWindowVerifier& verifier) {
        for (const auto& owner : verifier.window_owners()) {
            const auto rows = owner->logical_rows();
            owner->set_window_step_observer([this, rows](std::size_t, const RowContext& row) {
                taps_.window(row, rows);
            });
        }
    }

    [[nodiscard]] const spec::dflash::PostMixDrafter& drafter() const noexcept { return drafter_; }

private:
    detail::Held held_;  // outlives the drafter that reads it
    spec::dflash::PostMixDrafter drafter_;
    std::shared_ptr<spec::BlockProposer> proposer_;
    TapSite site_;
    PlaneTaps taps_;
    std::vector<std::size_t> tap_steps_;  // ascending serial step indices of the tap-carrying steps
};

}  // namespace strix::qwen_dflash
