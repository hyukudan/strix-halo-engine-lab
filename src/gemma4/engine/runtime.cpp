#include "runtime.hpp"
#include "cohort_decoder.hpp"
#include "strix/device/hip_gate.hpp"
#ifdef STRIX_GEMMA4_INTEL_BACKEND
#include "intel/core/reference.hpp"
#endif
#include "deployment.hpp"
#include "lookup.hpp"
#include "multipliers.hpp"
#include "rot_lut.hpp"
#include "gemma4/exl3/pack.hpp"
#include "gemma4/exl3/format.hpp"
#include "gemma4/features/features.hpp"
#include "strix/spec/draft/speculation_default.hpp"
#include "strix/model_data/nemotron_3_5_bolt_e4b.hpp"
#include "strix/spec/draft/drafter_source.hpp"
#include "strix/serve/sampling_cli.hpp"

#include <charconv>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string_view>
#include <vector>
#include "strix/env_flags.hpp"
#ifdef STRIX_GEMMA4_DEVICE_BACKEND
#include "device/hip_cost_identity.hpp"
#include "pair.hpp"
#endif

namespace strix::gemma4::engine {
#ifdef STRIX_GEMMA4_CUDA_BACKEND
LinearRecipe cuda_projection();
void bind_cuda_cli(int&, char**);
#endif

namespace {
struct MainSelection {
    std::string_view backend;
    bool inspect = false;
};
MainSelection main_selection(int argc, char** argv) {
    MainSelection selection;
    for (int i = 1; i < argc; ++i) {
        const std::string_view arg = argv[i];
        if (arg == "--backend" && i + 1 < argc) selection.backend = argv[++i];
        selection.inspect |= arg == "--help" || arg == "--print-effective-config" || arg == "--deploy-check";
    }
    return selection;
}
} // namespace

// Both executable shells share the backend selection at the device gate.
void bind_main_device(int& argc, char** argv) {
    const auto selection = main_selection(argc, argv);
    // The Intel reference binds the selected physical device when opened.
    // Leave its flags for parse_options, including on inspection-only paths.
    if (selection.backend == "intel") return;
    if (selection.backend != "cuda") {
        device::bind_hip_main(argc, argv);
        return;
    }
#ifdef STRIX_GEMMA4_CUDA_BACKEND
    if (!selection.inspect) {
        bind_cuda_cli(argc, argv);
        return;
    }
#endif
    (void)device::take_command_line(argc, argv);
}
namespace {
namespace draft_data = model_data::nemotron_3_5_bolt_e4b::drafter::policy;
std::uint64_t unsigned_number(const std::string& value) {
    std::uint64_t n = 0;
    const auto [end,error] = std::from_chars(value.data(),value.data()+value.size(),n);
    if (error != std::errc{} || end != value.data()+value.size()) throw std::invalid_argument("invalid unsigned option value");
    return n;
}
class MetadataBackend final : public Backend {
public:
    MetadataBackend(std::unique_ptr<Backend> backend, strix::serve::Json metadata)
        : backend_(std::move(backend)), metadata_(std::move(metadata)) {}
    bool uses_packed_serve() const override { return backend_->uses_packed_serve(); }
    std::unique_ptr<StreamState> create_stream() override { return backend_->create_stream(); }
    std::unique_ptr<StreamState> create_stream(std::uint32_t admitted) override { return backend_->create_stream(admitted); }
    ForwardResult forward_rows(std::span<const RowPlan> rows) override { return backend_->forward_rows(rows); }
    const ModelConfig& config() const override { return backend_->config(); }
    strix::serve::Json identity() const override {
        auto result = backend_->identity();
        for (const auto& [key,value] : metadata_.as_object()) result.set(key,value);
        return result;
    }
    LinearView resident_embedding(LinearView source) const override { return backend_->resident_embedding(source); }
    LinearView resident_head(LinearView source) const override { return backend_->resident_head(source); }
    std::size_t prefill_chunk_rows() const override { return backend_->prefill_chunk_rows(); }
    bool prefill_matches_decode() const override { return backend_->prefill_matches_decode(); }
    bool defer_prefill_draft_hidden() const override { return backend_->defer_prefill_draft_hidden(); }
    PrefillRows prefill_rows(KvTxn& transaction, std::span<const std::uint32_t> tokens, HiddenDemand hidden, spec::TapRequest taps) override {
        return backend_->prefill_rows(transaction,tokens,hidden,taps);
    }
    bool prefill_batch_supported() const override { return backend_->prefill_batch_supported(); }
    std::uint32_t prefill_batch_class(std::size_t rows, HiddenDemand hidden) const override {
        return backend_->prefill_batch_class(rows, hidden);
    }
    std::vector<PrefillRows> prefill_rows_batch(std::span<const PrefillItem> items, HiddenDemand hidden, spec::TapRequest taps) override {
        return backend_->prefill_rows_batch(items,hidden,taps);
    }
    bool head_logits(std::span<const float> hidden, std::vector<float>& logits) override {
        return backend_->head_logits(hidden,logits);
    }
private:
    std::unique_ptr<Backend> backend_;
    strix::serve::Json metadata_;
};
std::string file_hash(const std::filesystem::path& path) { const MappedFile f(path); return hash_bytes(f.data(),f.size()); }
// The decode regime of a one-prompt CLI run whose prompt length is known before the backend is built (--ids: the ids of
// the file; --prompt with --tokenizer: its tokenization). The decode attention format is a process property read when
// the device backend is built, so a TURBO band row can only decide here, once per process. Unknown length, a chat /
// fixture / deploy run, a non-device backend or an unknown device product: no regime (the startup resolution stands).
}  // namespace
// The regime of one decode run on this device: the single place the CLI (one prompt) and the server (one request,
// per admission) spell it, so both resolve the same band rows. Decode does not chunk: the chunk spells one row per
// step. The capacity is the prompt plus the generation. No regime off gfx1151 or without a device backend.
DecodeRegime decode_regime_of(std::string_view product, std::uint64_t tokens, std::uint64_t max_tokens, std::uint32_t lanes,
                              const strix::profile::PromotionScope& scope) {
    const strix::profile::LadderExecution run{"hip",product,
        {tokens,tokens + max_tokens,lanes,1U,0U,0U,0U,static_cast<std::uint32_t>(max_tokens)},"gemma4-cli,one-prompt-decode",
        scope.scope()};
    // The ordinary execution does not carry the scope (existing rows and receipts bind through it); the promotion
    // execution spells it (empty when the scope is unknown).
    return DecodeRegime{tokens, strix::profile::ladder_execution(run),
                        scope.known() ? strix::profile::ladder_promotion_execution(run) : std::string{}};
}
strix::profile::PromotionScope run_promotion_scope([[maybe_unused]] const Options& o, [[maybe_unused]] std::string_view route) {
#ifdef STRIX_GEMMA4_DEVICE_BACKEND
    const char* request = strix::profile::promotion_key_request();
    const bool wanted = profile::promotion_key_wanted(request != nullptr ? request : "");
    return strix::profile::promotion_scope(wanted, wanted ? strix::device::hip_cost_device_identity() : std::string{},
                                           o.model, std::string(route), 1U);
#else
    return {};
#endif
}
std::optional<DecodeRegime> device_decode_regime([[maybe_unused]] std::uint64_t tokens, [[maybe_unused]] std::uint64_t max_tokens,
                                                 [[maybe_unused]] std::uint32_t lanes) {
#ifdef STRIX_GEMMA4_DEVICE_BACKEND
    const auto product = strix::device::hip_cost_device_identity();
    if (product.rfind("gfx1151",0) != 0) return std::nullopt;
    return decode_regime_of(product,tokens,max_tokens,lanes,{});
#else
    return std::nullopt;
#endif
}
namespace {
std::optional<DecodeRegime> decode_regime(const Options& o) {
    if (o.backend != "device" || o.deploy_check || !o.chat.empty() || !o.fixtures.empty() || (o.ids.empty() == o.prompt.empty()))
        return std::nullopt;
    if (const char* list = strix::envcfg::text("STRIX_BITCALC_CASES"); list && *list) return std::nullopt;
    std::uint64_t tokens = 0;
    if (!o.ids.empty()) {
        auto text = read_text(o.ids);
        for (auto& ch : text) if (ch == ',') ch = ' ';
        std::istringstream input(text); std::string word;
        while (input >> word) ++tokens;
    } else if (!o.tokenizer.empty()) {
        tokens = gemma4::serve::Tokenizer::load(o.tokenizer)->encode(o.prompt).size();
    }
    if (!tokens) return std::nullopt;
#ifdef STRIX_GEMMA4_DEVICE_BACKEND
    // The promotion scope is read once for this process (only when the promotion key is wanted).
    const auto product = strix::device::hip_cost_device_identity();
    if (product.rfind("gfx1151",0) != 0) return std::nullopt;
    return decode_regime_of(product,tokens,o.request.max_tokens,o.streams,run_promotion_scope(o,"cli"));
#else
    return device_decode_regime(tokens,o.request.max_tokens,o.streams);
#endif
}
}  // namespace
bool mtp_q8_from_environment() {
    const auto* value = strix::envcfg::lookup_unrecorded("STRIX_G4_MTP_Q8");
    return !value || (std::string_view(value) != "0" && std::string_view(value) != "off");
}
// Server: the lever resolved once per request admission (Coordinator -> StreamState::bind_request) with the regime
// of that request, by the same profile::resolve call and the same regime the one-prompt CLI uses. Empty unless the
// startup resolution would have selected the bands: TURBO on the device backend with decode_attention neither set
// nor switched off explicitly (its startup value is then the builtin: no regime was known).
DecodeAttentionBands server_decode_bands(const Options& o, DecodeRegimeProvider regime_of) {
    if (o.profile.name != profile::Name::turbo || o.backend != "device") return {};
    if (!regime_of) {
        // The server's device regime: the promotion scope (route "serve") is read once, when this resolver is built.
        regime_of = [scope = std::make_shared<const strix::profile::PromotionScope>(run_promotion_scope(o,"serve"))](
                        std::uint64_t tokens, std::uint64_t max_tokens, std::uint32_t lanes) -> std::optional<DecodeRegime> {
#ifdef STRIX_GEMMA4_DEVICE_BACKEND
            const auto product = strix::device::hip_cost_device_identity();
            if (product.rfind("gfx1151",0) != 0) return std::nullopt;
            return decode_regime_of(product,tokens,max_tokens,lanes,*scope);
#else
            (void)scope; return device_decode_regime(tokens,max_tokens,lanes);
#endif
        };
    }
    const auto* entry = o.profile.find("decode_attention");
    if (!entry || entry->status == profile::Status::explicit_env || entry->status == profile::Status::explicit_cli ||
        entry->status == profile::Status::off || entry->value != entry->lever->builtin)
        return {};
    return [name = o.profile.name, app = o.profile.app, inputs = o.profile_inputs, regime_of = std::move(regime_of)](
               std::uint32_t prompt, std::uint32_t admitted, std::uint32_t lanes) -> std::int32_t {
        // admitted = prompt + max_tokens (Coordinator): the generation the CLI passes as its request's max_tokens.
        const auto regime = regime_of(prompt, admitted > prompt ? admitted - prompt : 0, lanes);
        if (!regime) return 0;
        auto request = inputs;
        // The startup resolution exported its own decode_attention value (exact) into the environment: not an explicit
        // user setting (the gate above saw none), so this lookup does not report it.
        request.env = [](const char* key) -> const char* {
            return std::string_view(key) == "STRIX_G4_DECODE_ATTN" ? nullptr : strix::envcfg::text(key);
        };
        request.regime = {strix::profile::Phase::decode,regime->prompt_tokens,lanes,"gfx1151",regime->execution};
        request.regime.promotion_execution = regime->promotion_execution;
        const auto resolved = profile::resolve(name,app,request);
        const auto* chosen = resolved.find("decode_attention");
        return chosen && chosen->value == profile::dattn_form_value ? 2 : 0;
    };
}
Options parse_options(int argc, char** argv, bool cohort) {
    Options o;
    std::vector<char*> arguments;
    if (main_selection(argc, argv).backend == "intel") {
        // prepare_serve still inspects the original argument list after parsing.
        arguments.assign(argv, argv + argc);
        o.device_selection = device::take_command_line(argc, arguments.data());
        argv = arguments.data();
    }
    strix::serve::SamplingCli sampling;
    auto selected = profile::Name::standard;
    session::kv_precision::Request kv_request;
    bool dflash_given = false, draft_off = false, allow_pending = false, no_mtp = false;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        const auto value = [&]() -> std::string { if (++i == argc) throw std::invalid_argument("missing value for "+arg); return argv[i]; };
        const auto number = [&](std::uint64_t maximum) { const auto n = unsigned_number(value()); if (n > maximum) throw std::invalid_argument("option outside range: "+arg); return n; };
        if (session::kv_precision::take(argc, argv, i, kv_request)) continue;
        if (arg == "--model") o.model = value();
        else if (arg == "--deploy") o.deploy = value();
        else if (arg == "--deploy-check") o.deploy_check = true;
        else if (arg == "--deploy-node") o.deploy_node = std::uint32_t(number(255));
        else if (arg == "--exl3-arm") o.exl3_arm = value();
        else if (arg == "--rope-tables") o.rope = value();
        else if (arg == "--tokenizer") o.tokenizer = value();
        else if (arg == "--draft") { o.draft = value(); if (o.draft == "off") { o.draft.clear(); draft_off = true; } }
        else if (arg == "--draft-rope") o.draft_rope = value();
        else if (arg == "--draft-eagle") o.draft_eagle = value();
        else if (arg == "--draft-mtp") o.draft_mtp = value();
        else if (strix::session::speculation_opt_out_argument(arg)) no_mtp = true;
        else if (arg == "--chat") o.chat = value();
        else if (arg == "--ids") o.ids = value();
        else if (arg == "--fixture") o.fixtures.emplace_back(value());
        else if (arg == "--prompt") o.prompt = value();
        else if (arg == "--output") o.output = value();
        else if (arg == "--backend") o.backend = value();
        else if (arg == "--bind") o.bind = value();
        else if (arg == "--port") o.port = std::uint16_t(number(65535));
        else if (arg == "--threads") o.threads = std::uint32_t(number(16));
        else if (arg == "--streams" || arg == "--slots") o.streams = std::uint32_t(number(cohort ? Gemma4CohortDecoder::kPassRows : coordinator_slots())); // --slots: the name every server takes
        else if (arg == "--context") {
            // The shared serving name for the context capacity: positions of KV one request may hold (the native limit when absent).
            o.deployment_context = std::uint32_t(number(UINT32_MAX));
            if (!o.deployment_context) throw std::invalid_argument("--context must be positive");
        }
        else if (arg == "--max-tokens" || arg == "--generate") o.request.max_tokens = std::size_t(number(65536));
        else if (sampling.read(arg, value)) {}
        else if (arg == "--draft-k") o.request.draft_k = std::uint32_t(number(7));
        else if (arg == "--ignore-eos") o.request.stop_ids.clear();
        else if (arg == "--profile") selected = profile::parse(value());
        else if (arg == "--allow-pending") allow_pending = true; // benchmarking only: receipts say unqualified
        else if (arg == "--dflash") {
            dflash_given = true;
            const auto v = value();
            if (v != "on" && v != "off" && v != "auto") throw std::invalid_argument("dflash must be on/off/auto");
            o.request.dflash = v == "on" ? DraftMode::on : v == "off" ? DraftMode::off : DraftMode::automatic;
        }
        else if (arg == "--print-effective-config") o.inspect = true;
        else if (arg == "--help") o.help = true;
        else if (!arg.starts_with("--") && o.model.empty()) o.model = arg;
        else throw std::invalid_argument("unknown option: "+arg);
    }
    if (o.help) return o;
    const bool device_kv = o.backend == "device" && std::string_view(Options::default_backend) == "device";
    o.kv = profile::resolve_kv(selected, kv_request, device_kv);
    validate_sampling_startup_environment();
    const auto sampling_policy = sampling.policy();
    o.request.sampling = {sampling_policy.temperature, sampling_policy.top_p, sampling_policy.top_k,
                          sampling_policy.seed, 0, sampling_policy.min_p};
    o.request.sampling.explicit_temperature = sampling.temperature_supplied();
    if (!o.threads || !o.streams || !o.request.max_tokens || o.model.empty() || (o.rope.empty() && !o.deploy_check)) throw std::invalid_argument("model, --rope-tables and positive limits required; use --help");
    if (o.output != "json" && o.output != "ids" && o.output != "text") throw std::invalid_argument("output must be json/ids/text");
    if (o.backend != "host" && o.backend != "device" && o.backend != "intel" && o.backend != "cuda")
        throw std::invalid_argument("backend must be host/device/intel/cuda");
    if (o.backend == "intel") {
        if (!o.draft.empty() || !o.draft_eagle.empty() || !o.draft_mtp.empty() || o.request.dflash == DraftMode::on)
            throw std::invalid_argument("Intel reference runs without a drafter");
        o.request.dflash = DraftMode::off;
        draft_off = true;
    }
    if (o.backend == "cuda") {
#ifndef STRIX_GEMMA4_CUDA_BACKEND
        throw std::invalid_argument("Gemma4 CUDA projection is not built");
#else
        if (!o.draft.empty() || !o.draft_eagle.empty())
            throw std::invalid_argument("Gemma4 CUDA projection accepts --draft-mtp DIR");
        if (o.draft_mtp.empty() && o.request.dflash == DraftMode::on && !draft_off && !no_mtp)
            throw std::invalid_argument("Gemma4 CUDA --dflash on requires --draft-mtp DIR");
        if (!o.deploy.empty() || o.deploy_check)
            throw std::invalid_argument("Gemma4 CUDA projection uses direct slot and context settings");
        if (selected != profile::Name::standard)
            throw std::invalid_argument("Gemma4 CUDA projection requires --profile exact");
        // Preserve the qualified plain route unless the CLI explicitly supplies the assistant.
        if (draft_off || o.draft_mtp.empty()) {
            o.request.dflash = DraftMode::off;
            o.draft_mtp.clear();
            draft_off = true;
        }
#endif
    }
    const auto* explicit_profile_draft = strix::envcfg::lookup_unrecorded("STRIX_G4_DRAFT");
    const bool all_draft_off = no_mtp || strix::session::speculation_environment_requested_off();
    if (all_draft_off) {
        draft_off = true;
        o.request.dflash = DraftMode::off;
        o.draft.clear();
        o.draft_eagle.clear();
        o.draft_mtp.clear();
    }
    // Explicit options win over the profile; `--draft off` wins over every drafter path.
    profile::Inputs inputs;
    inputs.allow_pending = allow_pending;
    if (kv_request.given())
        inputs.cli.emplace_back("decode_attention", profile::kv_decode_form(o.kv.precision));
    if (!o.exl3_arm.empty()) inputs.cli.emplace_back("exl3_route",o.exl3_arm.generic_string());
    for (const auto* path : {&o.draft, &o.draft_eagle, &o.draft_mtp}) if (!path->empty()) inputs.cli.emplace_back("draft",path->generic_string());
    if (draft_off) inputs.cli.emplace_back("draft","off");
    if (dflash_given) inputs.cli.emplace_back("draft_mode",o.request.dflash == DraftMode::on ? "on" : o.request.dflash == DraftMode::off ? "off" : "auto");
    // Probe the same package entry the loader needs. An empty sidecar directory is not an asset.
    std::error_code error;
    const auto root = std::filesystem::is_directory(o.model, error) ? o.model : o.model.parent_path();
    const auto drafter = root / draft_data::assistant;
    if (std::filesystem::is_regular_file(drafter / "model.safetensors", error))
        inputs.assets.emplace_back("draft",drafter.generic_string());
    const bool discover_block = o.backend != "cuda" && !draft_off && o.request.dflash != DraftMode::off &&
        dflash::enabled_from_environment() &&
        o.draft.empty() && o.draft_eagle.empty() && o.draft_mtp.empty() && !explicit_profile_draft;
    if (discover_block) {
        const spec::DrafterRequest automatic{.speculating = true};
        const auto weights = spec::resolve_drafter_file(automatic, root / o.model.filename(), draft_data::block_weights);
        const auto rope = spec::resolve_drafter_file(automatic, root / o.model.filename(), draft_data::block_rope);
        if (weights.enabled() && rope.enabled()) {
            o.default_block_draft = weights.path;
            o.default_block_rope = rope.path;
        }
    }
    // One resolution carries the decode regime when the CLI knows it (never the server: prepare_serve does not set one).
    const auto regime = decode_regime(o);
    if (regime) inputs.regime = {strix::profile::Phase::decode,regime->prompt_tokens,o.streams,"gfx1151",regime->execution};
    if (regime) inputs.regime.promotion_execution = regime->promotion_execution;
    o.profile_inputs = inputs;
    o.profile = profile::resolve(selected,profile::App::engine,inputs);
    if (device_kv) profile::observe_kv(o.kv, o.profile);
    profile::apply(o.profile);
    if (const auto* draft = o.profile.find("draft")) {
        if (draft->status == profile::Status::off) { o.draft.clear(); o.draft_eagle.clear(); o.draft_mtp.clear(); }
        else if (o.draft.empty() && o.draft_eagle.empty() && o.draft_mtp.empty() &&
                 (draft->status == profile::Status::set || draft->status == profile::Status::explicit_env)) o.draft_mtp = draft->value;
    }
    return o;
}
std::string read_text(const std::filesystem::path& path) {
    if (path == "-") return {std::istreambuf_iterator<char>(std::cin),std::istreambuf_iterator<char>()};
    std::ifstream f(path,std::ios::binary);
    if (!f) throw std::runtime_error("cannot read input file");
    return {std::istreambuf_iterator<char>(f),std::istreambuf_iterator<char>()};
}
Runtime::Runtime(const Options& o) {
    const auto* low_bit_entry = o.profile.find(prefill::low_bit_lever);
    const auto low_bit = low_bit_entry ? prefill::parse_low_bit(low_bit_entry->value) : prefill::LowBit::off;
    const bool packed_ple = o.profile.active(profile::packed_ple_lever);
    if (packed_ple && (o.backend != "device" || low_bit != prefill::LowBit::off))
        throw std::invalid_argument("Gemma4 packed PLE requires HIP v1 prefill with low-bit overrides off");
    if (low_bit != prefill::LowBit::off && o.backend != "device")
        throw std::invalid_argument("Gemma4 low-bit prefill requires the HIP device backend");
#ifdef STRIX_GEMMA4_DEVICE_BACKEND
    if (low_bit != prefill::LowBit::off && pair_enabled())
        throw std::invalid_argument("Gemma4 low-bit prefill measurement requires single-device execution");
#endif
#ifdef STRIX_GEMMA4_INTEL_BACKEND
    std::unique_ptr<core::DenseReference> reference;
#endif
    const bool intel_selected = o.backend == "intel";
    if (intel_selected) {
#ifdef STRIX_GEMMA4_INTEL_BACKEND
        if (!o.exl3_arm.empty() || o.model.extension() != ".gguf")
            throw std::invalid_argument("Intel reference requires the Gemma E4B Q8_0 GGUF contract");
        if (!o.draft.empty() || !o.draft_eagle.empty() || !o.draft_mtp.empty() || o.request.dflash == DraftMode::on)
            throw std::invalid_argument("Intel reference runs without a drafter");
        if (!o.inspect) reference = intel::open_reference(intel::reference_options(o.device_selection));
#else
        throw std::invalid_argument("Intel reference backend is not built");
#endif
    }
    // EXL3 core identity: fixed once for this session from the pack and --streams
    // (STRIX_G4_EXL3_IDENTITY forces it); recorded below and in the model identity.
    if (!o.exl3_arm.empty()) (void)exl3::configure_identity(exl3::pack_arm(o.exl3_arm), o.streams);
    manifest = !o.exl3_arm.empty() ? exl3::load_arm(o.exl3_arm, o.model) :
        o.model.extension() == ".gguf" ? load_gguf_model(o.model) : load_safetensors_model(o.model);
    rope = load_rope_tables(o.rope); manifest.rope_hash = rope.view.hash;
    // The CLI and HTTP share admission and device residency. Inspection never opens a pack or initializes HIP.
    std::shared_ptr<const weight::rot_lut::family::Binding> rot_lut;
    if (rot_lut_requested(rot_lut_family::pack_from_environment())) {
        if (o.backend != "device" || pair_route_selected())
            throw std::invalid_argument("STRIX_ROT_LUT_PACK: Gemma4 requires the single-device HIP backend");
        if (!o.inspect)
            rot_lut = std::make_shared<const rot_lut_family::Binding>(
                bind_rot_lut_pack(o.model, !o.exl3_arm.empty(), o.profile.name, std::cerr));
    }
    if (o.deployment_context) {
        if (o.deployment_context > manifest.config.max_positions) throw std::invalid_argument("context exceeds native limit");
        manifest.config.max_positions = o.deployment_context;
    }
    if (o.backend == "host") backend = std::make_unique<HostBackend>(manifest,rope.view,o.threads);
    else if (o.backend == "cuda") {
#ifdef STRIX_GEMMA4_CUDA_BACKEND
        backend = std::make_unique<HostBackend>(manifest, rope.view, o.threads, nullptr, "cuda-projection-reference",
                                                o.inspect ? LinearRecipe{} : cuda_projection(), true);
#else
        throw std::invalid_argument("Gemma4 CUDA projection is not built");
#endif
    }
#ifdef STRIX_GEMMA4_INTEL_BACKEND
    else if (intel_selected) {
        for (const auto& tensor_record : manifest.tensors) {
            const auto view = tensor_record.view;
            if (tensor_record.shape.size() == 2) {
                if (view.format != WeightFormat::q8_0)
                    throw std::invalid_argument("Intel reference requires a Q8_0 matrix: " + tensor_record.name);
                (void)intel::q8_weight_grid_bytes({view.data, view.outputs, view.inputs, view.row_bytes});
            } else if (view.format != WeightFormat::f32 && view.format != WeightFormat::bf16) {
                throw std::invalid_argument("Intel reference requires an F32 or BF16 vector: " + tensor_record.name);
            }
        }
        manifest.identity = "g4-intel-q8-f32-reference-v1";
        backend = std::make_unique<HostBackend>(manifest,rope.view,1U,std::move(reference),"intel-reference");
    }
#endif
    else {
#ifdef STRIX_GEMMA4_DEVICE_BACKEND
        backend = make_device_backend(manifest,rope.view,o.inspect,NativeInputContinuation::off,o.decode_bands,low_bit,packed_ple,rot_lut);
#else
        throw std::invalid_argument("device backend is not built");
#endif
    }
    auto metadata = strix::serve::Json::object();
    if (o.inspect && rot_lut_requested(rot_lut_family::pack_from_environment()))
        metadata.set("rot_lut_admission","pending-inspection; pack unopened, no device work");
    if (!o.exl3_arm.empty()) {
        metadata.set("exl3_identity", exl3::active_identity());
        metadata.set("exl3_identity_selection", exl3::forced_version() ? "forced" : "auto");
        metadata.set("exl3_max_streams", std::uint64_t(o.streams));
    }
    if (!o.tokenizer.empty()) {
        tokenizer = gemma4::serve::Tokenizer::load(o.tokenizer);
        metadata.set("tokenizer_hash",file_hash(o.tokenizer));
        metadata.set("template_identity","gemma4-native-template-v1");
        const auto* setting = strix::envcfg::lookup_unrecorded("STRIX_G4_TOKENIZER_HEAP");
        const auto identity = backend->identity();
        auto switches = identity.find("off_switches") ?
            strix::serve::Json(identity.find("off_switches")->as_object()) : strix::serve::Json::object();
        switches.set("STRIX_G4_TOKENIZER_HEAP",!setting || std::string(setting) != "0");
        metadata.set("off_switches",switches);
    }
    const auto* kind = strix::envcfg::lookup_unrecorded("STRIX_G4_DRAFT_KIND");
    const bool mtp_kind = !o.draft_mtp.empty() || (!o.draft.empty() && kind && std::string(kind) == "mtp");
    std::filesystem::path mtp_file;
    if (mtp_kind) {
        // MTP assistant: target sliding/global RoPE tables, committed layer 22/23 KV (A6), final hidden row (A1),
        // target token_embd. The assistant matrices are repacked to Q8_0 (profile lever mtp_q8: drafts only, the target
        // verifies every emitted token); STRIX_G4_MTP_Q8=0 (or off) keeps the checkpoint's BF16 matrices.
        const auto path = o.draft_mtp.empty() ? o.draft : o.draft_mtp;
        const bool q8_on = mtp_q8_from_environment();
        mtp_draft = std::make_unique<eagle::mtp::Weights>(eagle::mtp::Weights::load(path, q8_on ? WeightFormat::q8_0 : WeightFormat::bf16));
        const auto weights = bind_host_weights(manifest);
        const eagle::mtp::Tables tables{rope.view.sliding, rope.view.global, rope.view.positions};
        if (o.backend == "host" || o.backend == "cuda")
            drafts = eagle::mtp::host_drafts(*mtp_draft,tables,weights.embedding,manifest.config);
#ifdef STRIX_GEMMA4_DEVICE_BACKEND
        else drafts = eagle::mtp::device_drafts(*mtp_draft,tables,weights.embedding,backend.get(),
            !o.inspect && dflash::enabled_from_environment());
#endif
        metadata.set("draft_kind","mtp-assistant");
        mtp_file = eagle::mtp::resolve_drafter(path) / "model.safetensors";
        metadata.set("draft_backend",o.backend == "device" ? "resident-device" : "host-reference");
        metadata.set("draft_identity",eagle::mtp::arithmetic_id); metadata.set("draft_hash",mtp_draft->source);
        metadata.set("draft_matrices",q8_on ? "q8_0" : "bf16");
        metadata.set("draft_topk",std::uint64_t(mtp_draft->config.top_k)); // STRIX_G4_MTP_TOPK, default 64
    }
    const bool eagle_kind = !mtp_kind && (!o.draft_eagle.empty() ||
        (!o.draft.empty() && eagle::kind_from_environment() == eagle::Kind::eagle));
    if (eagle_kind) {
        // e4b-eagle: target-feature AR drafter; RoPE = the target's own sliding tables, embedding = target table.
        if (!o.draft.empty() && !o.draft_eagle.empty()) throw std::invalid_argument("use either --draft or --draft-eagle");
        const auto path = o.draft_eagle.empty() ? o.draft : o.draft_eagle;
        eagle_draft = std::make_unique<eagle::Weights>(eagle::Weights::load(path));
        if (eagle_draft->config.target_hidden != manifest.config.hidden || eagle_draft->config.target_vocab != manifest.config.vocab)
            throw std::invalid_argument("e4b-eagle drafter does not match the target width/vocabulary");
        const auto weights = bind_host_weights(manifest);
        const eagle::RopeView table{rope.view.sliding, rope.view.positions};
        if (o.backend == "host") drafts = eagle::host_drafts(*eagle_draft,table,weights.embedding);
#ifdef STRIX_GEMMA4_DEVICE_BACKEND
        else drafts = eagle::device_drafts(*eagle_draft,table,weights.embedding,backend.get(),
            !o.inspect && dflash::enabled_from_environment() && eagle::enabled_from_environment());
#endif
        metadata.set("draft_kind","eagle");
        metadata.set("draft_backend",o.backend == "device" ? "resident-device" : "host-reference");
        metadata.set("draft_identity",eagle::arithmetic_id); metadata.set("draft_hash",file_hash(path));
    }
    const bool explicit_block = !mtp_kind && !eagle_kind && !o.draft.empty();
    const auto& block_path = explicit_block ? o.draft : o.default_block_draft;
    const auto& block_rope = explicit_block ? o.draft_rope : o.default_block_rope;
    DraftFactory block;
    if (!block_path.empty()) {
        if (block_rope.empty()) throw std::invalid_argument("--draft requires frozen --draft-rope tables");
        try {
            draft = std::make_unique<dflash::DraftFile>(dflash::DraftFile::open(block_path));
            draft_rope = dflash::RopeFile::open(block_rope);
        } catch (const std::runtime_error& error) {
            if (explicit_block) throw;
            draft.reset();
            metadata.set("draft_block_unavailable", error.what());
        }
    }
    if (draft) {
        const auto weights = bind_host_weights(manifest);
        if (o.backend == "device") {
            const auto enabled = [](const char* name) {
                const auto* v = strix::envcfg::lookup_unrecorded(name);
                return !v || std::string(v) != "0";
            };
            metadata.set("draft_model_shared",enabled("STRIX_G4_DRAFT_MODEL"));
            metadata.set("draft_session_reuse",enabled("STRIX_G4_DRAFT_REUSE"));
            metadata.set("draft_head_source",enabled("STRIX_G4_DRAFT_HEAD_SHARE") && backend->resident_head(weights.head.data ? weights.head : weights.embedding).data ?
                "target-resident-original-bytes" : o.inspect ? "deferred-inspection" : "immutable-copy");
            const auto identity = backend->identity();
            auto switches = metadata.find("off_switches") ? strix::serve::Json(metadata.find("off_switches")->as_object()) :
                strix::serve::Json(identity.find("off_switches")->as_object());
            for (const auto* name : {"STRIX_G4_DRAFT_MODEL","STRIX_G4_DRAFT_REUSE","STRIX_G4_DRAFT_HEAD_SHARE"}) switches.set(name,enabled(name));
            metadata.set("off_switches",switches);
        }
        if (o.backend == "host") block = host_drafts(draft->weights(),draft_rope.view(),weights.embedding,weights.head.data ? weights.head : weights.embedding);
#ifdef STRIX_GEMMA4_DEVICE_BACKEND
        else block = device_drafts(draft->weights(),draft_rope.view(),weights.embedding,backend.get(),
            !o.inspect && dflash::enabled_from_environment(),weights.head);
#endif
        metadata.set("draft_block_hash", file_hash(block_path));
        metadata.set("draft_block_rope_hash", file_hash(block_rope));
        if (!drafts) {
            metadata.set("draft_backend",o.backend == "device" ? "resident-device" : "host-reference");
            metadata.set("draft_identity",dflash::arithmetic_id); metadata.set("draft_hash",file_hash(block_path));
            metadata.set("draft_rope_hash",file_hash(block_rope));
            metadata.set("draft_kind","dflash");
            drafts = std::move(block);
            block = {};
        }
    }
    // The shared engine multipliers (multipliers.hpp), all opt-in: with the switches unset nothing is resolved, wrapped
    // or recorded. STRIX_PAGED_KV_MODE is refused by name (no decode attention launcher reads the shared pages);
    // STRIX_BLOCK_DRAFT_BURST / STRIX_PAGED_TRIGRAM_LOOKUP wrap each loaded draft arm's bounded seven-token proposal.
    if (!o.inspect) static_cast<void>(multipliers::require_paged_kv(o.profile.name));
    if (!o.inspect) multipliers::require_unbound_levers(o.profile.name, std::cerr,
        family_unbound::process_env(), bool(rot_lut));
    if (auto asked = multipliers::request(o.profile.name, o.backend);
        asked.burst != strix::spec::multipliers::BurstMode::off || asked.lookup != strix::lookup::PagedLookupMode::off) {
        if (!drafts && !block) asked.drafter_block = 0U;
        const auto plan = multipliers::resolve(asked, std::cerr);
        if ((drafts || block) && plan.active()) {
            if (drafts) drafts = multipliers::multiplier_factory(std::move(drafts), plan);
            if (block) block = multipliers::multiplier_factory(std::move(block), plan);
            strix::serve::Json admitted;
            admitted.set("burst", plan.burst);
            admitted.set("paged_lookup", plan.lookup);
            metadata.set("draft_multipliers", admitted);
        }
    }
    // The same request-owned copy arm is available to the CLI, server and pair decode.
    const bool drafting_off = intel_selected || o.request.dflash == DraftMode::off || !dflash::enabled_from_environment();
    auto lookup = lookup::LookupConfig::from_environment();
    lookup.enabled = o.backend != "cuda" && lookup::wraps(lookup, drafting_off);
    if (o.backend == "cuda" && drafts) metadata.set("serve_scheduler", "fixed-kv-mtp");
    if (lookup.enabled || block) {
        std::vector<lookup::DraftArm> arms;
        const auto* kind_name = metadata.find("draft_kind");
        if (drafts) arms.push_back({kind_name ? kind_name->as_string() : "model", std::move(drafts)});
        if (block) arms.push_back({"dflash", std::move(block)});
        drafts = lookup::arm_factory(std::move(arms), lookup);
        if (lookup.enabled) metadata.set("prompt_lookup",lookup.json());
        if (!metadata.find("draft_kind")) metadata.set("draft_kind","prompt-lookup");
    }
    if (!o.inspect) {
        if (!mtp_file.empty())
            std::cerr << "gemma4 decode: MTP " << mtp_file.generic_string() << '\n';
        else if (const auto* draft_kind = metadata.find("draft_kind"))
            std::cerr << "gemma4 decode: " << draft_kind->as_string() << '\n';
        else
            std::cerr << "gemma4 decode: plain\n";
    }
    if (!o.kv.engine.empty()) {
        session::kv_precision::emit_receipt(o.kv);
        metadata.set("kv", strix::serve::parse_json_unique(o.kv.json()));
    }
    metadata.set("profile",strix::serve::parse_json_unique(o.profile.json()));
    metadata.set("qualification",intel_selected ? "PENDING-HARDWARE" : o.profile.qualification());
    if (backend->exact_prompt_state(backend->identity()))
        metadata.set("feature_identity",features::freeze(manifest,
            o.tokenizer.empty() ? std::string{} : metadata.find("tokenizer_hash")->as_string()).json());
    backend = std::make_unique<MetadataBackend>(std::move(backend),std::move(metadata));
}
ServePreparation prepare_serve(int argc,char** argv,bool cohort) {
        ServePreparation prepared;
        auto& options=prepared.options; options=parse_options(argc,argv,cohort);
        options.decode_bands=server_decode_bands(options);
        // Cohort lanes (including restored ones) use fixed startup arithmetic.
        // Never install a one-lane resolver merely because the route came from the environment.
        if (cohort && options.decode_bands) {
            options.decode_bands={};
            prepared.notices.emplace_back("cohort declines decode_bands; using fixed decode attention");
            std::cerr << prepared.notices.back() << '\n';
        } else if (options.decode_bands) {
            options.kv.note += "; global decode mirror resolved per request";
            auto line=std::string("g4-dattn-f2: resolved per request with the CLI band rows (")+std::string(profile::dattn_band_text)+")";
            std::cerr<<line<<'\n';
            prepared.notices.push_back(std::move(line));
        }
        std::ostringstream report;
        // Automatic HTTP capacity belongs to the scheduler. The shared runtime keeps the CLI stream
        // setting for arithmetic selection (EXL3), including its default of one stream.
        bool streams_given = false;
        for (int i = 1; i < argc; ++i) streams_given |= std::string_view(argv[i]) == "--streams" || std::string_view(argv[i]) == "--slots";
        for (int i = 1; i < argc; ++i) {
            prepared.bind_given |= std::string_view(argv[i]) == "--bind";
            prepared.port_given |= std::string_view(argv[i]) == "--port";
        }
        if (streams_given) prepared.deployment_slots = options.streams;
        else if (options.backend == "cuda" && !strix::envcfg::lookup_unrecorded("STRIX_G4_SERVE_SLOTS"))
            prepared.deployment_slots = 1;  // explicit opt-in for unmeasured packed widths
        if (cohort && !options.help) {
            const auto width=cohort_serve_slots(prepared.deployment_slots);
            prepared.deployment_slots=static_cast<std::uint32_t>(width);
            if (options.backend=="cuda" || !options.exl3_arm.empty()) options.streams=prepared.deployment_slots;
        } else if (options.backend == "cuda") options.streams = static_cast<std::uint32_t>(serve_slots(prepared.deployment_slots, true));
        if (options.help) {
            report << "strix-gemma4-serve MODEL --rope-tables TABLE_DIR --tokenizer tokenizer.json [--backend host|device|intel|cuda] [--bind 127.0.0.1 --port 8080] [--dflash on|off|auto] [--draft-mtp DIR | --draft DRAFT.gguf --draft-rope TABLE.g4dr | --draft-eagle FILE] [--threads 1..16]\n"
                "drafters: --draft-mtp DIR (Gemma-4-E4B-it MTP assistant: a drafter-mtp/ package or a model dir containing one; recommended),\n"
                "  --draft DRAFT.gguf --draft-rope TABLE.g4dr (DFlash), --draft-eagle EAGLE.gguf (e4b-eagle fallback)\n"
                "  CUDA EXACT: --draft-mtp DIR enables the host MTP assistant with CUDA target projection\n"
                "env: STRIX_G4_DRAFT_KIND=dflash|mtp|eagle (how --draft is read), STRIX_G4_MTP_TOPK=1..64 (clusters, default 64),\n"
                "  STRIX_G4_MTP_Q8=0 (BF16 assistant matrices; default Q8_0), STRIX_G4_MTP_GRAPHS=0 (no HIP graph replay), STRIX_G4_DFLASH=0 (no drafting)\n"
                "  STRIX_G4_PREFILL_PACKED_PLE=1 (FAST/TURBO, device backend: packed Q4_K/Q6_K PLE in v1 WMMA prefill, as the CLI)\n"
                "profiles: --profile exact|fast|turbo|quality (default: exact; explicit options and env win); the MTP drafter is found at\n"
                "  <model dir>/drafter-mtp unless --draft-mtp DIR is given; --draft off or STRIX_G4_DRAFT=0 disables it\n"
                "common: --slots N (alias of --streams), --context N (context capacity in positions, default the native limit)\n"
                "  up to 8 serving slots; STRIX_G4_LANE_SPEC=1 allows up to 64 for non-packed requests without input continuation\n"
                "deployment: --deploy FILE|auto [--deploy-check] [--deploy-node INDEX for replica inventory]\n"
                "  a spec pinning topology pipeline|disaggregated runs the two-node prompt pipeline: --rank 0|1 --peer HOST\n"
                "  [--transport usb4auto|usb4gpu|tcp]; rank 1 serves (one slot), rank 0 runs the prompt stage\n";
            prepared.exit_code=0;prepared.output=report.str();return prepared;
        }
        std::shared_ptr<const strix::deploy::Plan> deployment_plan;
        auto& deployment=prepared.deployment;
        if (options.deploy_check && options.deploy.empty()) options.deploy = "auto";
        if (options.deploy.empty() && pair_route_selected())
            throw std::invalid_argument("served Gemma pair route needs --deploy FILE pinning topology pipeline|disaggregated");
        PairRoute pair_route;
        if (!options.deploy.empty()) {
            auto spec = strix::deploy::load_spec(options.deploy);
            if (!options.exl3_arm.empty() || !options.draft.empty() || !options.draft_mtp.empty() || !options.draft_eagle.empty())
                throw std::invalid_argument("deployment Q4_K_M target only: disable drafts with --draft off");
            // The two-node route (pair.hpp) only when the spec pins a staged topology; STRIX_G4_PAIR alone never
            // turns another topology into it.
            if (strix::deploy::staged_topology(spec.topology) != pair_route_selected())
                throw std::invalid_argument("STRIX_G4_PAIR needs a deploy spec pinning topology pipeline|disaggregated");
#ifdef STRIX_GEMMA4_DEVICE_BACKEND
            if (pair_route_selected()) {
                pair_route.chunk_rows = pair_max_chunk_rows;
                // Each rank replaces its own entry of the declared inventory with its probe.
                const char* rank = strix::envcfg::lookup_unrecorded("STRIX_G4_PAIR_RANK");
                if (!options.deploy_check && (!rank || (std::string_view(rank) != "0" && std::string_view(rank) != "1")))
                    throw std::invalid_argument("served Gemma pair route requires --rank 0|1");
                if (rank && *rank == '1') options.deploy_node = 1;
            }
#else
            if (pair_route_selected()) throw std::invalid_argument("Gemma pair route is not present in this build");
#endif
            if (spec.profile != "auto" && spec.profile != strix::profile::name(options.profile.name))
                throw std::invalid_argument("deployment profile differs from active --profile");
            for (const auto& entry : options.profile.entries)
                if (entry.status == strix::gemma4::profile::Status::unqualified)
                    throw std::invalid_argument("deployment pending profile execution is not admitted");
            if (!strix::deploy::pinned(spec,"slots")) {
                if (cohort && (streams_given || strix::envcfg::lookup_unrecorded("STRIX_G4_SERVE_SLOTS")))
                    spec.slots = prepared.deployment_slots;
                else if (streams_given) spec.slots = options.streams;
            }
            const auto model = deployment_model(options.model);
            // --context (options.deployment_context before the plan replaces it) pins the context like --streams pins the slots.
            if (!strix::deploy::pinned(spec,"context")) spec.context = options.deployment_context ? options.deployment_context : model.max_context;
            // Replicas are independent launches. The spec supplies measured peer
            // facts; each process (and its inspection) replaces its own indexed observation.
            const auto facts = strix::deploy::inspection_devices(spec,options.deploy_node,strix::deploy::probe_device());
            std::uint64_t prefix_bytes = 4ULL<<30;
            if (const auto* mb = strix::envcfg::lookup_unrecorded("STRIX_G4_SERVE_PREFIX_MB")) {
                std::size_t end = 0; const auto n = std::stoull(mb,&end);
                if (end != std::string_view(mb).size() || n > (1ULL<<20)) throw std::invalid_argument("deployment invalid prefix cache cap");
                prefix_bytes = n<<20;
            }
            if (const auto* on = strix::envcfg::lookup_unrecorded("STRIX_G4_SERVE_PREFIX"); on && std::string_view(on) == "0") prefix_bytes = 0;
            if (const auto* batch = strix::envcfg::lookup_unrecorded("STRIX_G4_SERVE_BATCH"); batch && std::string_view(batch) == "0") {
                prefix_bytes = 0;
                if (spec.slots > 1) throw std::invalid_argument("deployment slots conflict with STRIX_G4_SERVE_BATCH=0");
                spec.slots = 1;
            }
            const auto* prefill = strix::envcfg::lookup_unrecorded("STRIX_G4_PREFILL_IDENTITY");
            const auto* identity = strix::envcfg::lookup_unrecorded("STRIX_G4_IDENTITY");
            const bool prepared_prefill = (prefill && std::string_view(prefill) != "exact") ||
                (identity && std::string_view(identity) == "g4-a8-v1");
            if (pair_route.chunk_rows) pair_route.cut = pair_cut(model.layers, model.sliding_producers + model.global_producers);
            auto plan = strix::deploy::resolve(spec,facts,FootprintProvider(model,facts.size()>1,prefix_bytes,prepared_prefill,pair_route));
            if (options.deploy_check) { report << plan.to_json() << '\n'; prepared.exit_code=plan.refused?2:0;prepared.output=report.str();return prepared; }
            strix::deploy::require_plan(plan);
            options.deployment_context = plan.chosen.context;
            prepared.deployment_slots = plan.chosen.slots;
            deployment_plan = std::make_shared<const strix::deploy::Plan>(std::move(plan));
            deployment.deployment_json = [deployment_plan] { return deployment_plan->to_json(); };
            deployment.deployment_id = [deployment_plan] { return deployment_plan->hash(); };
        }

    return prepared;
}
} // namespace strix::gemma4::engine
