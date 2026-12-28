// strix::decode_cli::parse_options: the command-line parser of the Qwen HIP decode entry points (declared in
// hip_decode_options.hpp). The body is the one that header carried inline, moved verbatim except for its two raw
// environment reads, which stay in the header (parse_options_speculation_environment and
// parse_options_prefix_cache_environment). This is the only translation unit that compiles it. It is built once per
// capability set (cmake/StrixQwenServe.cmake); the inline namespace below names that set, so a caller and a parser
// built with different capabilities do not link.

#include "hip_decode_options.hpp"
#include "strix/qwen_model_description.hpp"

namespace strix::decode_cli {
inline namespace STRIX_DECODE_CLI_BUILD {

Options parse_options(
    int argc,
    char** argv, bool defer_qpf2k_defaults, std::string bundle_path,
    DecodeAssets assets, std::string_view device_class, std::string_view device_product) {
    if (bundle_path.empty()) {  // --serve-config FILE: validated and expanded before anything is read or loaded
        auto file = strix::serve::config_file::expand(argc, argv, hip_serve_config_options());
        if (file.print) { std::cout << file.effective << std::flush; std::exit(0); }
        if (file.used) {
            std::vector<char*> pointers;
            for (auto& arg : file.argv) pointers.push_back(arg.data());
            return parse_options(static_cast<int>(pointers.size()), pointers.data(), defer_qpf2k_defaults, bundle_path, assets, device_class, device_product);
        }
    }
    const auto pair_form = pair_form_option(argc, argv);
    std::optional<pair::StartupMode> pair_mode;
    for (int i = 2; i < argc; ++i) {
        const std::string_view arg(argv[i]);
        if (pair::is_mode_option(arg))
            pair::take_mode(pair_mode, arg, [&] {
                return i + 1 < argc ? std::string_view(argv[++i]) : std::string_view{};
            });
    }
    // The turbo preset's model file replaces the given model before anything reads it (drafter discovery below hashes
    // argv[1]); the parse loop sees the option again, finds the file already given and keeps it.
    for (int i = 2; i < argc; ++i) {
        const std::string_view arg = argv[i];
        const auto key = arg.substr(0, arg.find('='));
        if (key != strix::profile::turbo::kProfileModelOption) continue;
        const std::string_view name = arg.size() > key.size() ? arg.substr(key.size() + 1U) :
            (i + 1 < argc ? std::string_view(argv[i + 1]) : std::string_view{});
        if (name.empty() || name.starts_with("--")) break;  // the parse loop refuses it
        const auto resolved = strix::profile::turbo::resolve_profile_model(argv[1], name);
        if (!resolved.applied) break;
        std::string path = resolved.path;
        std::vector<char*> pointers(argv, argv + argc);
        pointers[1] = path.data();
        return parse_options(argc, pointers.data(), defer_qpf2k_defaults, std::move(bundle_path), assets, device_class,
                             device_product);
    }
    if (argc>=2 && bundle_path.empty()) {
        std::string bundle;
        const char* inherited_yarn=::strix::levers::raw("STRIX_QWEN_ROPE_YARN");
        bool explicit_mtp=false, explicit_history=false, yarn=inherited_yarn && std::string_view(inherited_yarn)!="off";
        const char* inherited_baseline=::strix::levers::raw("STRIX_BASELINE");
        bool baseline=inherited_baseline && std::string_view(inherited_baseline)=="1";
        std::vector<std::string> expanded;
        // The plain production command: MODEL, prompt tokens, a generation budget and nothing that owns a route.
        bool no_mtp=false, plain=true, value_next=false, http_serve=false, prompt_ids_file=false, leading=true;
        std::size_t prompt_tokens=0, leading_tokens=0;
        std::string prompt_ids_path;
        std::uint64_t generate=0;
        const auto* acceptance=envcfg::lookup_unrecorded("STRIX_MTP_SAMPLED_ACCEPT");
        for (int i=0;i<argc;++i) {
            const std::string arg=argv[i];
            const auto eq=arg.find('=');
            const auto flag=std::string_view(arg).substr(0,eq);
            const bool sample_flag=serve::SamplingCli::matches(flag) || flag=="--mtp-sample-speculation";
            const bool draft_policy_flag=mtp_native_history_option(arg,acceptance) || arg.starts_with("--mtp-confidence-cut=");
            if (strix::session::speculation_opt_out_argument(arg)) {no_mtp=true;continue;}
            if (i >= 2 && strix::profile::moe_expansion::is_option(arg)) {
                expanded.push_back(arg);
                if (eq == std::string::npos) {
                    if (++i >= argc) throw std::invalid_argument(arg + " requires a value");
                    expanded.emplace_back(argv[i]);
                }
                continue;
            }
            if (i >= 2 && (flag == "--pair-form" || flag == pair::mode_option)) {
                expanded.push_back(arg);
                if (eq == std::string::npos) expanded.emplace_back(argv[++i]);
                continue;
            }
            if (i>=2) {
                if (value_next) {
                    value_next=false;
                    if (argv[i-1]==std::string_view("--generate")) generate=std::strtoull(arg.c_str(),nullptr,10);
                    else if (argv[i-1]==std::string_view("--prompt-ids")) prompt_ids_path=arg;
                } else if ((sample_flag && eq==std::string::npos) || arg=="--generate" || arg=="--context" || arg=="--prefill-moe-route-bf16" ||
                           arg=="--dflash" || arg=="--dflash-rot-lut" || arg=="--dflash-tap" || arg=="--dflash-head" ||
                           strix::session::speculation_neutral_value_option(arg) ||
                           strix::onfly_i4::weight_format_value_option(arg) || strix::rot_lut_manifest::value_option(arg)) {
                    value_next=true;
                    if (arg!="--generate" && arg!="--context") leading=false;
                    prompt_ids_file |= arg=="--prompt-ids";
                }
                else if (arg.starts_with("--generate=")) generate=std::strtoull(arg.c_str()+11,nullptr,10);
                else if (arg.starts_with("--")) {
                    leading=false;
                    http_serve |= arg=="--http-serve";
                    plain &= sample_flag || draft_policy_flag || arg.starts_with("--context=") || arg=="--unqualified-context" ||
                        arg=="--dflash-speculate" || arg=="--no-graph" ||
                        strix::session::speculation_neutral_inline_option(arg) || strix::onfly_i4::weight_format_inline_option(arg) ||
                        strix::rot_lut_manifest::inline_option(arg) ||
                        arg=="--print-effective-config" || arg=="--mtp-bundle" || arg.starts_with("--mtp-bundle=");
                } else {
                    ++prompt_tokens;
                    if (leading) ++leading_tokens;
                }
            }
            if (arg=="--mtp-bundle" || arg.starts_with("--mtp-bundle=")) {
                if (!bundle.empty()) throw std::invalid_argument("duplicate --mtp-bundle");
                if (arg=="--mtp-bundle") {
                    if (++i>=argc) throw std::invalid_argument("--mtp-bundle requires FILE");
                    bundle=argv[i];
                } else bundle=arg.substr(13);
                if (bundle.empty()) throw std::invalid_argument("--mtp-bundle requires FILE");
                continue;
            }
            explicit_mtp |= !sample_flag && !draft_policy_flag && (arg=="--mtp" || arg.starts_with("--mtp-"));
            explicit_history |= arg=="--mtp-window-history-intervals" || arg.starts_with("--mtp-window-history-intervals=");
            if (arg=="--baseline") baseline=true;
            if (arg=="--rope-yarn" && i+1<argc) yarn=std::string_view(argv[i+1])!="off";
            if (arg.starts_with("--rope-yarn=")) yarn=arg.substr(12)!="off";
            expanded.push_back(arg);
        }
        // A prompt read from --prompt-ids FILE counts like positional ids (the route needs 17); the full file is
        // validated later by the option parser.
        if (!prompt_ids_path.empty()) {
            std::ifstream ids(prompt_ids_path);
            std::string word;
            while (prompt_tokens<17U && ids>>word) ++prompt_tokens;
        }
        yarn &= !baseline;
        if (!bundle.empty() && explicit_mtp) throw std::invalid_argument("explicit MTP flags and bundle are mutually exclusive");
        const char* env=::strix::levers::raw("STRIX_QWEN_YARN_MTP");
        // Shared default resolution; this engine declares an exact, faster path that needs a drafter bundle.
        constexpr strix::session::SpeculationCapability capability{"qwen",true,true,true,true};
        strix::session::SpeculationRequest speculation;
        // The serial pair HTTP executors (resident layer pair, HTTP --pair-mode=disaggregate) decode target-only.
        const bool pair_owns_route = (pair_form && deploy::resident::split_state(*pair_form)) ||
            (http_serve && pair_mode == pair::StartupMode::disaggregate);
        if (pair_owns_route && (explicit_mtp || !bundle.empty()))
            throw std::invalid_argument(std::string(pair_form ? "resident pair" : "--pair-mode=disaggregate") +
                                        " currently requires target-only generation");
        speculation.cli_opt_out=no_mtp || pair_owns_route;
        speculation.environment=parse_options_speculation_environment();
        speculation.baseline=baseline;
        speculation.explicit_speculation=explicit_mtp || !bundle.empty();
        // 16 calibration rows and the first generated row need 17 prompt tokens. The HTTP server's command line
        // may carry the calibration prompt as its leading ids or --prompt-ids FILE; when neither is supplied, HTTP
        // MTP synthesizes a deterministic calibration sequence automatically (explicit <17 ids still own the route).
        speculation.explicit_route=!yarn && (http_serve ? (leading_tokens>0U && leading_tokens<17U && !prompt_ids_file)
            : (!plain || prompt_tokens<17U || generate<2U));
        const bool bundle_explicit=!bundle.empty();
        const std::string discovered=std::string(argv[1])+".mtp-bundle.json";
        const bool bundle_json_present=std::filesystem::exists(discovered);
        // Third source: a registry drafter whose sidecar sits under the model directory (shared discovery).
        std::vector<std::string> rejected_drafters;
        std::optional<strix::session::DrafterDiscovery> profile_drafter;
        bool qwen4_missing_draft=false;
        // The known single HTTP runner uses the CLI window policy.
        const bool http_known_single=http_route_known_single(http_route_options(argc,argv));
        // The YaRN route keeps its own contract: only an explicit or adjacent bundle selects MTP there.
        if (bundle.empty() && !bundle_json_present && !explicit_mtp && !speculation.cli_opt_out && !yarn) {
            // Placement alone does not bind a draft: the model must declare the draft's target identity.
            const std::filesystem::path model_path(argv[1]);
            const auto shape=strix::session::mtp_target_shape(model_path);
            const auto candidates=strix::session::mtp_drafter_candidates(model_path,shape,&rejected_drafters);
            profile_drafter=strix::session::discover_drafter_sidecar(model_path,candidates,
                mtp_recommended_draft_profile,&rejected_drafters);
            qwen4_missing_draft=!profile_drafter && strix::session::mtp_draft_matches_shape(mtp_qwen4_draft_profile,shape);
            // The shared resolver takes a drafter by default only on a faster path: without the target's batched
            // verify window every drafted row costs a serial forward. Such a draft binds only on request
            // (STRIX_MTP=1 or on; its bundle then carries no window options).
            if (profile_drafter) {
                const auto* profile=find_mtp_draft_profile(profile_drafter->name);
                const std::string_view requested=speculation.environment ? speculation.environment : "";
                if (profile && !profile->target.batched_verify && requested!="1" && requested!="on") {
                    rejected_drafters.push_back("draft "+std::string(profile->name)+" at "+profile_drafter->path.string()+
                        " binds only on request (STRIX_MTP=1): this target has no batched verify window, so every"
                        " drafted row would cost a serial forward");
                    profile_drafter.reset();
                }
            }
        }
        speculation.assets_found=!bundle.empty() || bundle_json_present || profile_drafter.has_value();
        auto decision=strix::session::resolve_speculation_default(capability,speculation);
        if (qwen4_missing_draft && decision.source=="assets-missing") {
            auto reason=strix::session::required_qwen4_drafter();
            for (const auto& note:rejected_drafters) reason+="; "+note;
            throw strix::session::Qwen4DrafterRefusal(reason+"; supply the sidecar or pass --no-mtp");
        }
        const bool off=yarn_bundle_serial_retry || (yarn && env && std::string_view(env)=="0") ||
            decision.source=="cli-opt-out" || decision.source=="env-opt-out";
        std::optional<MtpBundleArguments> profile_bundle;
        bool profile_bundle_made=false;
        std::string synthesized_text;
        std::string fallback_detail="no drafter bundle at "+discovered;
        if (!explicit_mtp && bundle.empty() && !off && decision.source=="default") {
            if (bundle_json_present) bundle=discovered;
            else if (profile_drafter) {
                // The target's pins are its own content hashes (persistent cache: one full read per file); a
                // discovered drafter therefore pins the draft exactly and trusts the target file it sits beside.
                try {
                    const auto target=hash_single_model_content_file({"model",argv[1]},FileHashPolicy::cached);
                    const auto directory=std::filesystem::path(argv[1]).parent_path();
                    MtpProfileBundleInputs inputs;
                    inputs.sidecar=profile_drafter->path;
                    inputs.target_sha256=model_content_identity_hex(target.file_sha256);
                    inputs.target_content=model_content_identity_hex(target.content_identity);
                    if (std::filesystem::is_directory(directory/"draft-vocab")) inputs.vocabulary_dir=directory/"draft-vocab";
                    // The single-request HTTP route takes the CLI's draft depth; batched serving keeps the 2/4/8 windows.
                    inputs.served=http_serve && !http_known_single;
                    profile_bundle=profile_mtp_bundle_arguments(*find_mtp_draft_profile(profile_drafter->name),inputs);
                    bundle=(directory/("mtp-profile-"+profile_drafter->name+".bundle")).string();
                    profile_bundle_made=true;
                } catch (const std::exception& error) {
                    fallback_detail="drafter "+profile_drafter->path.string()+" found but the target cannot be pinned: "+error.what();
                    decision={false,"assets-missing",true};
                }
            }
        }
        speculation_default_note()=decision.enabled ? std::string{} : std::string(decision.source);
        if (decision.source=="assets-missing") speculation_default_note()+=": "+fallback_detail;
        if (!yarn && !yarn_bundle_serial_retry && decision.report_fallback) {
            if (!profile_drafter && !bundle_json_present) {
                fallback_detail+=" and no registry drafter beside the model (MTP/"+std::string(mtp_draft_profiles[0].logical_name)+")";
                for (const auto& note:rejected_drafters) fallback_detail+="; "+note;
            }
            std::cerr << strix::session::speculation_fallback_line(capability,fallback_detail) << '\n';
        }
        if (yarn && !explicit_mtp && !off && bundle.empty() && env && std::string_view(env)=="1")
            throw std::invalid_argument("STRIX_QWEN_YARN_MTP=1 requires an MTP bundle");
        if ((!bundle.empty() || yarn_bundle_serial_retry) && !explicit_mtp) {
            try {
                if (!off) {
                    auto loaded=profile_bundle ? std::move(*profile_bundle) : read_mtp_bundle(bundle);
                    if (profile_bundle_made) for (const auto& argument:loaded.argv) synthesized_text+=argument+"\n";
                    // One line names the drafter that was taken and how it was found (once per process).
                    std::string sidecar_file=bundle;
                    for (std::size_t k=0;k+1<loaded.argv.size();++k) if (loaded.argv[k]=="--mtp-sidecar") sidecar_file=loaded.argv[k+1];
                    const std::string how=bundle_explicit ? "bundle given by --mtp-bundle "+bundle
                        : profile_drafter && bundle!=discovered ? profile_drafter->how
                        : "bundle "+discovered+" beside the model";
                    const auto line=strix::session::drafter_discovery_line(sidecar_file,how);
                    if (!yarn_bundle_serial_retry && strix::session::announce_drafter_once(line)) std::cerr << line << '\n';
                    expanded.insert(expanded.end(),loaded.argv.begin(),loaded.argv.end());
                    // The native tiled prompt qualifies the predictor on its first rows.
                    if (!yarn && std::find(loaded.argv.begin(),loaded.argv.end(),"--mtp-calibration-rows")==loaded.argv.end())
                        expanded.insert(expanded.end(),{"--mtp-calibration-rows","16"});
                }
                std::vector<char*> pointers;
                for (auto& arg:expanded) pointers.push_back(arg.data());
                auto result=parse_options(static_cast<int>(pointers.size()),pointers.data(),defer_qpf2k_defaults,
                    off?"serial-retry":bundle, assets, device_class, device_product);
                if (!off && profile_bundle_made && profile_drafter && !result.mtp.window_rows_set.empty())
                    if (const auto fast_min_p=mtp_profile_tier_min_probability(*find_mtp_draft_profile(profile_drafter->name),
                            result.product_profile.profile,!http_serve || http_known_single,
                            !mtp_sampling(result.mtp),envcfg::lookup_unrecorded("STRIX_MTP_PROFILE_MIN_P")!=nullptr)) {
                        char text[32];std::snprintf(text,sizeof text,"%.6g",static_cast<double>(*fast_min_p));
                        result.mtp.spec_min_p=*fast_min_p;synthesized_text+=std::string("--mtp-spec-min-p-fast\n")+text+"\n";
                    }
                result.mtp.runtime_automatic = !off && decision.source=="default";
                // Bundle history is context scaled; a command-line --mtp-window-history-intervals is a ceiling.
                result.mtp.history_automatic = !off && !explicit_history;
                if (!off) result.mtp_bundle_synthesized=synthesized_text;
                if (off) {result.mtp_bundle_path.clear();result.yarn_decode_source="env";}
                else if (assets == DecodeAssets::verify && result.mtp.sidecar_sha256 != mtp_qwen4_draft_profile.sidecar_sha256)
                    verify_mtp_bundle_sidecar(result.mtp.sidecar,result.mtp.sidecar_sha256,result.mtp.sidecar_bytes);
                return result;
            } catch(const strix::session::Qwen4DrafterRefusal&) {
                throw;
            } catch(const std::exception& error) {
                if(off) throw;
                throw YarnBundleCalibrationFailure(error.what());
            }
        }
        if (yarn && !explicit_mtp && !off && bundle.empty())
            std::cerr << "YaRN: no MTP bundle found; using serial decode\n";
    }
    validate_release_manifest_arguments(argc, argv);
    // The executable resolves injected schedule defaults after reading the manifest.
    const strix::qpf2k::ModelScope defaults_scope(defer_qpf2k_defaults || strix::qpf2k::gsq_model);
    if (argc < 2) {
        throw std::invalid_argument(
            "usage: strix-hip-decode-token MODEL.gguf [TOKEN_ID ...] "
            "[--mtp-bundle FILE] "
            "[--mtp --mtp-sidecar FILE --mtp-sidecar-sha256 HEX (--mtp-golden FILE --mtp-golden-sha256 HEX | --mtp-golden-dump FILE) [--mtp-window-expert-union --mtp-window-expert-union-bytes N] [--mtp-window-hyper-mix] [--mtp-window-qsa-rows] [--mtp-window-prefix] [--mtp-draft-chain [--mtp-draft-vocab FILE[,FILE...]|auto:DIR] [--mtp-draft-context-vocab N] [--mtp-draft-exact] [--mtp-draft-q4] [--mtp-ngram-draft[=on|off|auto|ctx|copy|wide|first]] [--mtp-confidence-cut=P]] [--mtp-draft-profile base|distill-d|distill-g|qwen4-1207] (explicit source/conversion/cast/budget options required)] "
            "[--profile exact|fast|turbo|quality] [--moe-topk off|N] [--moe-norm-scale none|eq4] (Qwen4 target expansion to 10/12/16 with or without MTP) [--allow-pending] [--optimization-profile auto|manual] [--prefill-moe-route-bf16 on|off] [--baseline] [--print-effective-config] [--prefill-exact-fp16] [--prefill-disable NAME[,NAME...]] [--config FILE] [--execution-inventory] [--host-dispatch-telemetry] [--execution-telemetry-trace] [--device-queue-trace] "
            "[--numerical-profile exact-v5|hc-splitk-f32-v1|q51-a8-down-v1|hc-splitk-f32+q51-a8-down-v1|q51-q80-a8-down-v1|hc-splitk-f32+q51-q80-a8-down-v1|hc-splitk-f32+q51-q80-a8-down+q5k-a8-gateup-v1|hc-deferred-norm-f32+q51-q80-a8-down-v1|hc-deferred-norm-f32+q51-q80-a8-down+q5k-a8-gateup-v1|hc-splitk-f32+q51-q80-a8-down+q5k-a8-gateup+dense-a8-v1|hc-deferred-norm-f32+q51-q80-a8-down+q5k-a8-gateup+dense-a8-v1] [--prefill-numerical-profile NAME] "
            "[--teacher-forced-score[=prompt] --generate 1 [--teacher-logits-file PATH [--teacher-logits-rows PATH]]] [--dense-q6p-pack PATH] [--dense-trellis-pack PATH] [--rot-lut-pack PACK [--rot-lut-source CHECKPOINT]] "
            "[--gpu-greedy-token] [--logprob-token ID ...] [--offline-tuning-cache FILE [--offline-compile-provenance FILE]] [--gdn-recurrent-layout baseline|stride32|stride33|transposed] [--gdn-recurrent-storage key-value|value-key] [--kv-ram-gib N] [--kv-disk-dir DIR] [--kv native|bf16|int8 (= legacy --attention-kv-storage bf16|kv-int8-tok-v1)] [--known-prefix-window --known-prefix-rows 2|4|8 --known-prefix-expert-union] [--known-window-router-rows] [--known-prefix-prefill-rows 16..32768 --known-prefix-workspace-budget-bytes N --known-prefix-host-metadata-budget-bytes N --known-prefix-uma-budget-bytes N --known-prefix-host-headroom-bytes N] [--prompt-lookup [--prompt-lookup-depth 0|1|2 | --prompt-lookup-adaptive] [--prompt-lookup-snapshot occupied-kv-v1 --prompt-lookup-snapshot-bytes N]] [--serve-prefix-u32le FILE ... --serve-concurrency 1|2|4 [--serve-tensor-cohort-rows 2|4 | --serve-prefill-rows 2|4|8|16..2048 --serve-prefill-workspace-budget-bytes N --serve-prefill-host-metadata-budget-bytes N] --serve-memory-budget-bytes N --serve-request-budget-bytes N --serve-headroom-bytes N] [--gdn-islands] [--qsa-hierarchical-selection] [--qsa-gqa-heads-per-block 1|2|4] [--prepared-eager] [--moe-shared-overlap [--moe-token-cost-policy]] [--moe-overlap-arena-budget-bytes N] [--batched-moe-activation] [--validation-final-state DIR] [--validation-final-state-max-bytes N] [--reference FILE] [--max-logit-error X] "
            "[--context N [--unqualified-context]] [--residency register|copy] [--coalesce-gap BYTES] [--model-copy-tier none|normalization|hot_nonexpert|experts --model-copy-payload-bytes N --model-retained-budget N --model-setup-peak-budget N] "
            "[--planned-ple-io] [--ple-cpu-helper-threads 1..8] [--ple-cache-rows N --ple-cache-budget-bytes N] [--ple-max-rows-per-io N] [--ple-max-inflight-ios N] "
            "[--generate N] [--eos-token TOKEN_ID] [--prefix-cache-roundtrip] "
            "[--prefix-cache on|off] [--prefix-cache-inflight on|off] [--prefix-cache-disk on|off] [--prefix-cache-durable on|off] [--prefix-cache-retention fair|lru] [--prefix-cache-host-bytes N [--prefix-cache-dir DIR [--prefix-cache-disk-bytes N]] [--prefix-cache-every N] [--prefix-cache-then-prompt FILE ...]] "
            "[--parallel-moe-router] [--ranked-moe-router-topk | --wave-moe-router-topk] "
            "[--prefetch-q8-qsa-input] [--prefetch-q8-shared-expert] [--prefetch-q8-lm-head [--wave8-q8-lm-head]] [--wave8-q8-gdn-input] [--wave8-q8-gdn-output] [--wave8-q8-qsa-output] [--virtual-q8-lm-head] [--virtual-q8-gdn-input [--prefetch-q8-gdn-input]] [--q4k-a8g32-gate-up [--grouped-exact-q51-down]] [--deferred-moe-status] "
            "[--parallel-hyper-mix [--staged-hyper-projections [--fused-staged-hyper-mix [--typed-fused-hyper-projections [--prefetch-typed-hyper-rows] [--prefetch-q8-hyper-output [--lane-chain-hyper-output]]]]]]");
    }

    Options options;
    session::KvVirtualCli virtual_kv;
    bool graph_disabled = false;
    options.pair_form = pair_form;
    options.pair_mode = pair_mode;
    if (const char* value = ::strix::levers::raw("STRIX_PRINT_MODEL_GRAPH")) options.print_model_graph = std::string_view(value) == "1";
    if (const char* value = ::strix::levers::raw("STRIX_PRINT_EXEC_PLAN")) options.print_plan = std::string_view(value) == "1";
    if (bundle_path!="serial-retry") options.mtp_bundle_path=std::move(bundle_path);
    if (!options.mtp_bundle_path.empty()) options.yarn_decode_source=options.mtp_bundle_path;
    else if (yarn_bundle_serial_retry || (::strix::levers::raw("STRIX_QWEN_YARN_MTP") &&
        std::string_view(::strix::levers::raw("STRIX_QWEN_YARN_MTP"))=="0")) options.yarn_decode_source="env";
    std::optional<std::string> yarn_env, yarn_cli;
    if (const char* value = ::strix::levers::raw("STRIX_QWEN_ROPE_YARN"))
        yarn_env = value;
    if (const char* value = ::strix::levers::raw("STRIX_BASELINE")) options.baseline = std::string_view(value) == "1";
    options.model_path =
        argv[1];
    std::set<std::string_view> execution_option_names;
    std::set<std::string> mtp_option_names;
    serve::SamplingCli sampling;
    bool standard_sampling = false;

    for (int index = 2;
         index < argc;
         ++index) {
        const std::string_view argument =
            argv[index];
        if (argument.starts_with("--")) options.supplied_options.emplace(argument.substr(0, argument.find('=')));
        const auto equals = argument.find('=');
        if (virtual_kv.consume(argc, argv, index)) continue;
        if (options.moe_request.take(argument, [&]() -> std::string_view {
            if (++index >= argc) throw std::invalid_argument(std::string(argument) + " requires a value");
            return argv[index];
        })) continue;
        if (sampling.read(argument.substr(0, equals), [&]() -> std::string_view {
            if (equals != std::string_view::npos) return argument.substr(equals + 1U);
            if (index + 1 >= argc) throw std::invalid_argument(std::string(argument) + " needs a value");
            return argv[++index];
        })) {
            standard_sampling = true;
            continue;
        }
        if (strix::qwen::profile::take_option(argc, argv, index,
                options.product_profile_requested, options.product_profile_inputs)) continue;
        if (argument == "--q8-decode-layout" || argument.starts_with("--q8-decode-layout=")) {
            const auto value = equals != std::string_view::npos ? argument.substr(equals + 1U) :
                (index + 1 < argc ? std::string_view(argv[++index]) : std::string_view{});
            if (value.empty()) throw std::invalid_argument("--q8-decode-layout requires native or planes4");
            const auto layout = q8_weight_projection_organization::resolve_decode_layout(value);
            options.product_profile_inputs.cli.emplace_back("q8_decode_layout",
                q8_weight_projection_organization::decode_layout_name(layout));
            continue;
        }
        // These switches alter arithmetic only; they must not claim an explicit
        // organization route or prevent automatic prefill admission.
        if (argument == "--no-early-setup") { options.early_setup = false; continue; }
        if (argument == "--no-eager-code-load") { options.eager_code_load = false; continue; }
        if (argument == "--prefill-exact-fp16") { options.prefill_exact_fp16 = true; continue; }
        if (argument == "--prefill-disable" || argument.starts_with("--prefill-disable=") ||
            argument == "--config" || argument.starts_with("--config=")) {
            const auto equal = argument.find('=');
            const auto key = argument.substr(0, equal);
            const auto value = equal != std::string_view::npos ? argument.substr(equal + 1U) :
                (index + 1 < argc ? std::string_view(argv[++index]) : std::string_view{});
            if (value.empty() || value.starts_with("--")) throw std::invalid_argument(std::string(key) + " requires a value");
            if (key == "--config") load_prefill_config(std::string(value), options.prefill_exact_fp16, options.prefill_disabled, &options.early_setup, &options.eager_code_load);
            else options.prefill_disabled |= strix::parse_prefill_option_list(value);
            continue;
        }
        if (argument == "--baseline") { options.baseline = true; continue; }
        if (strix::session::speculation_opt_out_argument(argument)) {
            options.target_only_requested = true;
            continue;
        }
        if (argument == "--rope-yarn" || argument.starts_with("--rope-yarn=")) {
            if (yarn_cli) throw std::invalid_argument("duplicate --rope-yarn");
            const auto equal = argument.find('=');
            const auto value = equal != std::string_view::npos ? argument.substr(equal + 1) :
                (index + 1 < argc ? std::string_view(argv[++index]) : std::string_view{});
            yarn_cli = value;
            continue;
        }
        if (argument == "--image-rows") {
            if (index + 1 >= argc || std::string_view(argv[index + 1]).empty()) throw std::invalid_argument("missing --image-rows value");
            options.image_rows.emplace_back(argv[++index]);
            continue;
        }
        if (argument == "--block-drafter-file") {
            if (!options.mtp.block_drafter.empty() || index + 1 >= argc || std::string_view(argv[index + 1]).empty())
                throw std::invalid_argument("duplicate or missing --block-drafter-file value");
            options.mtp.block_drafter = argv[++index];
            continue;
        }
        if (argument == "--dflash") {
            if (!options.dflash_directory.empty() || index + 1 >= argc || std::string_view(argv[index + 1]).empty())
                throw std::invalid_argument("duplicate or missing --dflash value");
            options.dflash_directory = argv[++index];
            continue;
        }
        if (argument == "--dflash-speculate" || argument == "--dflash-score-only") {
            if (options.dflash_speculate || options.dflash_score_only)
                throw std::invalid_argument("duplicate or conflicting --dflash-speculate / --dflash-score-only");
            (argument == "--dflash-speculate" ? options.dflash_speculate : options.dflash_score_only) = true;
            continue;
        }
        if (argument == "--dflash-tap") {
            const std::string_view value = index + 1 < argc ? std::string_view(argv[index + 1]) : std::string_view{};
            if (!options.dflash_tap.empty() || (value != "stream0" && value != "mean" && value != "block-input"))
                throw std::invalid_argument("duplicate --dflash-tap, or a value that is not stream0, mean or block-input");
            options.dflash_tap = argv[++index];
            continue;
        }
        if (argument == "--dflash-head") {
            const std::string_view value = index + 1 < argc ? std::string_view(argv[index + 1]) : std::string_view();
            if (!options.dflash_head.empty() || (value != "auto" && value != "stored"))
                throw std::invalid_argument("duplicate --dflash-head, or a value that is not auto or stored");
            options.dflash_head = argv[++index];
            continue;
        }
        if (argument == "--dflash-rot-lut") {
            if (!options.dflash_rot_lut_pack.empty() || index + 1 >= argc || std::string_view(argv[index + 1]).empty())
                throw std::invalid_argument("duplicate or missing --dflash-rot-lut value");
            options.dflash_rot_lut_pack = argv[++index];
            continue;
        }
        if (argument == "--vision") {
            if (!options.vision_projector.empty() || index + 1 >= argc || std::string_view(argv[index + 1]).empty())
                throw std::invalid_argument("duplicate or missing --vision value");
            options.vision_projector = argv[++index];
            continue;
        }
        if (argument == "--rtx-state-import-file") {
            if (options.rtx_state_import || index + 1 >= argc || std::string_view(argv[index + 1]).starts_with("--"))
                throw std::invalid_argument("duplicate or missing --rtx-state-import-file value");
            options.rtx_state_import_file = argv[++index];
            if (options.rtx_state_import_file.empty()) throw std::invalid_argument("empty --rtx-state-import-file");
            options.rtx_state_import = true;
            continue;
        }
        if (argument == "--prompt-ids") {
            if (index + 1 >= argc || !options.tokens.empty())
                throw std::invalid_argument("--prompt-ids requires one text file without positional token IDs");
            std::ifstream input(argv[++index]);
            if (!input) throw std::invalid_argument("--prompt-ids cannot read text file");
            std::string token;
            while (input >> token) {
                if (options.tokens.size() == 1048576U || token.size() > 10U)
                    throw std::invalid_argument("--prompt-ids exceeds bounded token capacity");
                const auto value = parse_u64(token,"prompt token id");
                if (value > UINT32_MAX) throw std::invalid_argument("prompt token id exceeds uint32");
                options.tokens.push_back(static_cast<std::uint32_t>(value));
            }
            if (!input.eof() || options.tokens.empty()) throw std::invalid_argument("--prompt-ids invalid or empty text file");
            continue;
        }
        if (argument == "--print-cache-family") { options.print_cache_family = true; continue; }
        if (argument == "--print-model-graph") { options.print_model_graph = true; continue; }
        if (argument == "--print-plan") { options.print_plan = true; continue; }
        if (argument == "--print-effective-config") { options.print_effective_config = true; continue; }
        if (argument == "--pair-form" || argument.starts_with("--pair-form=") || pair::is_mode_option(argument)) {
            if (argument == "--pair-form" || argument == pair::mode_option) ++index;
            continue;
        }
        // The HTTP shell validates a copy of argv before native startup can
        // bind the declared pair flags and export the link settings.
        if (pair_mode && assets == DecodeAssets::defer &&
            (argument == "--rank" || argument == "--transport" || argument == "--peer")) {
            if (++index >= argc) throw std::invalid_argument(std::string(argument) + " needs a value");
            continue;
        }
        if (argument == "--deploy") {
            if (!options.deploy_file.empty() || index + 1 >= argc) throw std::invalid_argument("--deploy requires one FILE|auto");
            options.deploy_file = argv[++index];
            continue;
        }
        if (argument == "--deploy-check") { options.deploy_check = true; options.print_effective_config = true; continue; }
        if (argument == "--known-prefix-window=0" || argument == "--known-prefix-full-rows=0" ||
            argument == "--known-prefix-expert-union=0" || argument == "--known-window-router-rows=0" ||
            argument == "--known-prefix-prefill-rows=0") {
            const auto key = argument.substr(0, argument.size() - 2U);
            options.disabled_prefill_features.emplace(key);
            if (key == "--known-prefix-window") options.known_prefix_window = false;
            else if (key == "--known-prefix-full-rows") options.known_prefix_full_rows = options.known_prefix_full_rows_explicit = false;
            else if (key == "--known-prefix-expert-union") options.known_prefix_expert_union = false;
            else if (key == "--known-window-router-rows") options.known_window_router_rows = false;
            else options.known_prefix_prefill_rows = 0U;
            continue;
        }
        // A supplied controller or organization owns its route, including values
        // equal to the incumbent defaults. Arithmetic alone can select a prompt pair.
        // The opt-in route-dot storage candidate is a product arithmetic switch.
        // TURBO+ weight source (strix/onfly_i4.hpp): a weight-format switch, not a route-owning option.
        {
            using Req = strix::onfly_i4::Request;
            bool turbo_flag = false;
            for (const auto& [flag, field] : {std::pair<std::string_view, std::string Req::*>{"--turbo-onfly-groups", &Req::groups},
                                              {"--turbo-onfly-scale-rule", &Req::scale_rule},
                                              {"--turbo-onfly-keep-layers", &Req::keep_layers}}) {
                if (argument != flag && !(argument.starts_with(flag) && argument.size() > flag.size() && argument[flag.size()] == '=')) continue;
                const auto value = argument == flag ? (index + 1 < argc ? std::string_view(argv[++index]) : std::string_view{})
                                                    : argument.substr(flag.size() + 1U);
                if (value.empty() || value.starts_with("--")) throw std::invalid_argument(std::string(flag) + " requires a value");
                if (!(options.turbo_request.*field).empty()) throw std::invalid_argument("duplicate " + std::string(flag));
                options.turbo_request.*field = std::string(value);
                turbo_flag = true;
                break;
            }
            if (turbo_flag) continue;
        }
        // rot-lut pack (strix/rot_lut_manifest_plan.hpp): a weight-format switch like the one above, not a route.
        {
            using Req = strix::rot_lut_manifest::Request;
            bool rot_lut_flag = false;
            for (const auto& [flag, field] : {std::pair<std::string_view, std::string Req::*>{strix::rot_lut_manifest::kPackOption, &Req::pack},
                                              {strix::rot_lut_manifest::kSourceOption, &Req::source}}) {
                if (argument != flag && !(argument.starts_with(flag) && argument.size() > flag.size() && argument[flag.size()] == '=')) continue;
                const auto value = argument == flag ? (index + 1 < argc ? std::string_view(argv[++index]) : std::string_view{})
                                                    : argument.substr(flag.size() + 1U);
                if (value.empty() || value.starts_with("--")) throw std::invalid_argument(std::string(flag) + " requires a value");
                if (!(options.rot_lut_request.*field).empty()) throw std::invalid_argument("duplicate " + std::string(flag));
                options.rot_lut_request.*field = std::string(value);
                rot_lut_flag = true;
                break;
            }
            if (rot_lut_flag) continue;
        }
        // --kv is the shared KV precision toggle (strix/session/kv_precision.hpp), not a route: it keeps the automatic
        // organization (the TURBO 8-bit tier default resolves the same run without the flag).
        if (argument.starts_with("--") && argument != "--generate" && !argument.starts_with("--generate=") &&
            argument != "--kv" && !argument.starts_with("--kv=") && argument != "--no-graph" &&
            argument != "--context" && !argument.starts_with("--context=") && argument != "--unqualified-context" &&
            !argument.starts_with("--optimization-profile") && argument != "--prefill-moe-route-bf16" &&
            !argument.starts_with("--numerical-profile") &&
            !argument.starts_with("--prefill-numerical-profile") && !argument.starts_with("--execution-mode") &&
            !argument.starts_with("--residency") && argument != "--teacher-forced-score=prompt" &&
            argument != "--teacher-logits-file" && !argument.starts_with("--teacher-logits-file=") &&
            argument != "--teacher-logits-rows" && !argument.starts_with("--teacher-logits-rows=") &&
            !operational_session_option(argument)) {
            options.graph_budget_only = (!options.route_owned || options.graph_budget_only) &&
                (argument == "--graph-workspace-bytes" || argument == "--graph-executable-bytes" ||
                 argument == "--graph-capture-peak-bytes" || argument == "--graph-budget-bytes");
            options.route_owned = true;
            // The documented MTP window organization owns the MTP route itself; any other option owns a route of
            // its own.
            // A bundle's own calibration rows belong to the bundle route.
            if (!mtp_window_organization_option(argument) &&
                (options.mtp_bundle_path.empty() || argument != "--mtp-calibration-rows")) {
                options.route_owned_beyond_mtp = true;
                if (!argument.starts_with("--http-")) options.route_owned_beyond_serve = true;
            }
        }

        options.any_low_level_flag = options.any_low_level_flag ||
            is_low_level_optimization_option(argument);
        if (argument == "--model-copy-tier" || argument.starts_with("--model-copy-tier=") ||
            argument == "--model-copy-payload-bytes" || argument.starts_with("--model-copy-payload-bytes=") ||
            argument == "--model-retained-budget" || argument.starts_with("--model-retained-budget=") ||
            argument == "--model-setup-peak-budget" || argument.starts_with("--model-setup-peak-budget=")) {
            const auto equal = argument.find('=');
            const auto key = argument.substr(0, equal);
            const auto value = equal != std::string_view::npos ? argument.substr(equal + 1) :
                (index + 1 < argc ? std::string_view(argv[++index]) : std::string_view{});
            if (value.empty() || value.starts_with("--"))
                throw std::invalid_argument("model copy option requires a value");
            if (key == "--model-copy-tier") {
                if (options.model_copy_tier_explicit) throw std::invalid_argument("duplicate model copy tier option");
                options.model_copy_tier_explicit = true;
                if (value == "none") options.model_copy_tier = strix::HipModelCopyTier::none;
                else if (value == "normalization") options.model_copy_tier = strix::HipModelCopyTier::normalization;
                else if (value == "hot_nonexpert") options.model_copy_tier = strix::HipModelCopyTier::hot_nonexpert;
                else if (value == "experts") options.model_copy_tier = strix::HipModelCopyTier::experts;
                else throw std::invalid_argument("model copy tier must be none, normalization, hot_nonexpert or experts");
            } else {
                auto* target = key == "--model-copy-payload-bytes" ? &options.model_copy_payload_bytes :
                    key == "--model-retained-budget" ? &options.model_retained_budget : &options.model_setup_peak_budget;
                if (*target) throw std::invalid_argument("duplicate model copy budget option");
                const auto bytes = parse_u64(value, "model copy budget");
                if (!bytes) throw std::invalid_argument("model copy budgets must be positive");
                *target = bytes;
            }
            continue;
        }
        if (argument == "--dense-q6p-pack" || argument.starts_with("--dense-q6p-pack=")) {
            if (!options.dense_q6p_pack_path.empty())
                throw std::invalid_argument("duplicate dense Q6P32 pack option");
            const auto value = argument == "--dense-q6p-pack" ?
                (index + 1 < argc ? std::string_view(argv[++index]) : std::string_view{}) :
                argument.substr(std::string_view("--dense-q6p-pack=").size());
            if (value.empty() || value.starts_with("--"))
                throw std::invalid_argument("dense Q6P32 pack requires a nonempty path");
            options.dense_q6p_pack_path = value;
            options.product_profile_inputs.cli.emplace_back("dense_q6p_pack", "selected");
            continue;
        }
        if (argument == "--dense-trellis-pack" || argument.starts_with("--dense-trellis-pack=")) {
            if (!options.dense_trellis_pack_path.empty()) throw std::invalid_argument("duplicate dense trellis pack option");
            const auto value = argument == "--dense-trellis-pack" ?
                (index + 1 < argc ? std::string_view(argv[++index]) : std::string_view{}) : argument.substr(std::string_view("--dense-trellis-pack=").size());
            if (value.empty() || value.starts_with("--")) throw std::invalid_argument("dense trellis pack requires a nonempty path");
            options.dense_trellis_pack_path = value;
            options.product_profile_inputs.cli.emplace_back("dense_trellis_pack", "selected");
            continue;
        }
        if (const auto key = argument.substr(0, equals);
            key == strix::profile::turbo::kProfileModelOption || key == strix::profile::turbo::kProfileModelPackOption) {
            const bool file = key == strix::profile::turbo::kProfileModelOption;
            auto& slot = file ? options.turbo_profile_model : options.turbo_profile_model_pack;
            if (!slot.empty()) throw std::invalid_argument("duplicate " + std::string(key) + " option");
            const auto value = equals == std::string_view::npos ?
                (index + 1 < argc ? std::string_view(argv[++index]) : std::string_view{}) : argument.substr(equals + 1U);
            if (value.empty() || value.starts_with("--")) throw std::invalid_argument(std::string(key) + " requires a value");
            slot = value;
            if (file) {  // every later use of model_path (sidecars, drafter discovery, hashes) sees the preset's file
                const auto resolved = strix::profile::turbo::resolve_profile_model(options.model_path, value);
                options.model_path = resolved.path;
                options.turbo_profile_model_note = resolved.note;
            }
            continue;
        }
        if (argument == "--teacher-logits-file" || argument.starts_with("--teacher-logits-file=")) {
            if (!options.teacher_logits_path.empty())
                throw std::invalid_argument("duplicate teacher logits file option");
            const auto value = argument == "--teacher-logits-file" ?
                (index + 1 < argc ? std::string_view(argv[++index]) : std::string_view{}) :
                argument.substr(std::string_view("--teacher-logits-file=").size());
            if (value.empty() || value.starts_with("--"))
                throw std::invalid_argument("teacher logits file requires a nonempty path");
            options.teacher_logits_path = value;
            continue;
        }
        if (argument == "--teacher-logits-rows" || argument.starts_with("--teacher-logits-rows=")) {
            if (options.teacher_logits_rows_supplied)
                throw std::invalid_argument("duplicate teacher logits rows option");
            const auto value = argument == "--teacher-logits-rows" ?
                (index + 1 < argc ? std::string_view(argv[++index]) : std::string_view{}) :
                argument.substr(std::string_view("--teacher-logits-rows=").size());
            if (value.empty() || value.starts_with("--"))
                throw std::invalid_argument("teacher logits rows requires a nonempty path");
            std::ifstream rows_file{std::string(value)};
            if (!rows_file) throw std::invalid_argument("cannot read teacher logits rows file");
            options.teacher_logits_rows = read_teacher_logits_rows(rows_file);
            options.teacher_logits_rows_supplied = true;
            continue;
        }
        if (argument == "--teacher-forced-score" || argument == "--teacher-forced-score=prompt") {
            if (options.teacher_forced_score)
                throw std::invalid_argument("duplicate teacher-forced score option");
            options.teacher_forced_score = true;
            options.teacher_prompt_route = argument == "--teacher-forced-score=prompt";
            continue;
        }
        if (argument == "--numerical-profile" || argument.starts_with("--numerical-profile=")) {
            if (options.numerical_profile_explicit)
                throw std::invalid_argument("duplicate numerical profile option");
            std::string_view value;
            if (argument == "--numerical-profile") {
                if (index + 1 >= argc)
                    throw std::invalid_argument("--numerical-profile requires a supported numerical recipe");
                value = argv[++index];
            } else value = argument.substr(std::string_view("--numerical-profile=").size());
            const auto parsed = strix::parse_decode_numerical_profile(value);
            if (!parsed)
                throw std::invalid_argument("--numerical-profile requires a supported numerical recipe");
            options.numerical_profile = *parsed;
            options.numerical_profile_explicit = true;
            options.product_profile_inputs.cli.emplace_back("decode_numerical_profile", value);
            continue;
        }
        if (argument == "--prefill-numerical-profile" || argument.starts_with("--prefill-numerical-profile=")) {
            if (options.prefill_numerical_profile)
                throw std::invalid_argument("duplicate prefill numerical profile option");
            std::string_view value;
            if (argument == "--prefill-numerical-profile") {
                if (index + 1 >= argc)
                    throw std::invalid_argument("--prefill-numerical-profile requires a supported numerical recipe");
                value = argv[++index];
            } else value = argument.substr(std::string_view("--prefill-numerical-profile=").size());
            const auto parsed = strix::parse_decode_numerical_profile(value == "dense-a8" ?
                "hc-splitk-f32+q51-q80-a8-down+q5k-a8-gateup+dense-a8-v1" : value);
            if (!parsed)
                throw std::invalid_argument("--prefill-numerical-profile requires a supported numerical recipe");
            options.prefill_numerical_profile = *parsed;
            options.prefill_profile_deferred = value == "dense-a8";
            continue;
        }
        if (argument == "--prefill-moe-route-bf16") {
            if (options.prefill_moe_route_bf16_requested || index + 1 >= argc)
                throw std::invalid_argument("--prefill-moe-route-bf16 requires on or off once");
            const std::string_view value = argv[++index];
            if (value != "on" && value != "off" && value != "1" && value != "0")
                throw std::invalid_argument("--prefill-moe-route-bf16 requires on or off");
            options.prefill_moe_route_bf16_requested = value == "on" || value == "1";
            options.product_profile_inputs.cli.emplace_back("moe_route_bf16",
                *options.prefill_moe_route_bf16_requested ? "1" : "0");
            continue;
        }
        if (argument == "--prefill-fast-components") {
            if (options.prefill_fast_components || index + 1 >= argc)
                throw std::invalid_argument("--prefill-fast-components requires one list of hc, dense, moe, qsa, router, dense8");
            std::string_view list = argv[++index];
            std::uint32_t mask = 0;
            while (!list.empty()) {
                const auto comma = list.find(',');
                const auto item = list.substr(0, comma);
                const std::uint32_t bit = item == "hc" ? strix::kFastPrefillHc : item == "dense" ? strix::kFastPrefillDense
                    : item == "moe" ? strix::kFastPrefillMoe : item == "qsa" ? strix::kFastPrefillQsa
                    : item == "router" ? strix::kFastPrefillRouter : item == "dense8" ? strix::kFastPrefillDense8 : 0U;
                if (!bit || (mask & bit)) throw std::invalid_argument("--prefill-fast-components accepts hc, dense, moe, qsa, router, dense8 once each");
                mask |= bit;
                list = comma == std::string_view::npos ? std::string_view{} : list.substr(comma + 1U);
            }
            if (!mask) throw std::invalid_argument("--prefill-fast-components requires at least one component");
            options.prefill_fast_components = mask;
            continue;
        }
        if(argument=="--mtp") {
            if(options.mtp.enabled)throw std::invalid_argument("duplicate MTP route option");
            options.mtp.enabled=true;continue;
        }
        if(argument=="--mtp-window-expert-union") {
            if(!mtp_option_names.insert(std::string(argument)).second)throw std::invalid_argument("duplicate MTP option");
            options.mtp.supplied=true;options.mtp.window_expert_union=true;continue;
        }
        if(argument=="--mtp-window-hyper-mix") {
            if(!mtp_option_names.insert(std::string(argument)).second)throw std::invalid_argument("duplicate MTP option");
            options.mtp.supplied=true;options.mtp.window_hyper_mix=true;continue;
        }
        if(argument=="--mtp-window-qsa-rows" || argument=="--mtp-window-prefix") {
            if(!mtp_option_names.insert(std::string(argument)).second)throw std::invalid_argument("duplicate MTP option");
            options.mtp.supplied=true;
            (argument=="--mtp-window-prefix" ? options.mtp.window_prefix : options.mtp.window_qsa_rows)=true;continue;
        }
        if(argument=="--mtp-draft-chain") {
            if(!mtp_option_names.insert(std::string(argument)).second)throw std::invalid_argument("duplicate MTP option");
            options.mtp.supplied=true;options.mtp.draft_chain=true;continue;
        }
        if(argument=="--mtp-ngram-draft" || argument.starts_with("--mtp-ngram-draft=")) {
            if(!mtp_option_names.insert("--mtp-ngram-draft").second)throw std::invalid_argument("duplicate MTP option");
            const auto mode=argument=="--mtp-ngram-draft"?std::string_view("on"):argument.substr(18);
            if(mode!="on" && mode!="off" && mode!="auto" && mode!="ctx" && mode!="copy" && mode!="wide" && mode!="first")
                throw std::invalid_argument("--mtp-ngram-draft is on, off, auto, ctx, copy, wide or first");
            options.mtp.supplied=true;options.mtp.ngram_mode_explicit=true;options.mtp.ngram_off=mode=="off";
            options.mtp.ngram_lookup_first=mode=="first";
            options.mtp.ngram_context=mode=="ctx" || mode=="copy" || mode=="wide" || mode=="first";
            options.mtp.ngram_copy_edit=mode=="copy" || mode=="wide";options.mtp.ngram_wide_only=mode=="wide";
            options.mtp.ngram_draft=mode=="on" || options.mtp.ngram_context;continue;
        }
        if(argument.starts_with("--mtp-confidence-cut=")) {
            if(!mtp_option_names.insert("--mtp-confidence-cut").second)throw std::invalid_argument("duplicate MTP option");
            options.mtp.supplied=true;
            options.mtp.confidence_cut=parse_double(argument.substr(std::string_view("--mtp-confidence-cut=").size()),"MTP confidence threshold");
            continue;
        }
        if(argument=="--mtp-draft-q4") {
            if(!mtp_option_names.insert(std::string(argument)).second)throw std::invalid_argument("duplicate MTP option");
            options.mtp.supplied=true;options.mtp.draft_q4=true;continue;
        }
        if(argument=="--mtp-draft-exact") {
            if(!mtp_option_names.insert(std::string(argument)).second)throw std::invalid_argument("duplicate MTP option");
            options.mtp.supplied=true;options.mtp.draft_exact=true;continue;
        }
        if(argument.starts_with("--mtp-draft-exact="))
            throw std::invalid_argument("MTP draft exact is a flag without a value");
        if(argument.starts_with("--mtp-draft-chain="))
            throw std::invalid_argument("MTP draft chain is a flag without a value");
        if(argument.starts_with("--mtp-window-expert-union="))
            throw std::invalid_argument("MTP window expert union is a flag without a value");
        if(argument=="--mtp-cohort-request") {
            // TOKENS_FILE,GOLDEN_FILE,GOLDEN_SHA256 (repeatable): decimal token IDs separated by commas or whitespace.
            // On the tiled prompt TOKENS_FILE alone (no golden: the calibration replay qualifies every request).
            if(index+1>=argc)throw std::invalid_argument("MTP cohort request requires a value");
            const std::string value=argv[++index];
            const auto a=value.find(','),b=a==std::string::npos?std::string::npos:value.find(',',a+1U);
            if((a==std::string::npos)!=(b==std::string::npos) || (b!=std::string::npos && value.find(',',b+1U)!=std::string::npos))
                throw std::invalid_argument("MTP cohort request is TOKENS_FILE[,GOLDEN_FILE,GOLDEN_SHA256]");
            MtpCliOptions::CohortRequest request;
            if(a!=std::string::npos){request.golden=value.substr(a+1U,b-a-1U);request.golden_sha256=value.substr(b+1U);}
            std::ifstream file(value.substr(0,a));
            if(!file)throw std::invalid_argument("MTP cohort request token file cannot be read");
            std::string text((std::istreambuf_iterator<char>(file)),std::istreambuf_iterator<char>());
            for(auto& ch:text)if(ch==',')ch=' ';
            std::istringstream words(text);std::string word;
            while(words>>word)request.tokens.push_back(static_cast<std::uint32_t>(std::min<std::uint64_t>(
                parse_u64(word,"MTP cohort request token"),UINT32_MAX)));
            options.mtp.supplied=true;options.mtp.cohort.push_back(std::move(request));continue;
        }
        if(argument=="--mtp-cohort-mode") {
            if(index+1>=argc || !options.mtp.cohort_mode.empty())throw std::invalid_argument("MTP cohort mode requires one value");
            options.mtp.cohort_mode=argv[++index];
            if(options.mtp.cohort_mode!="lockstep" && options.mtp.cohort_mode!="sequential")
                throw std::invalid_argument("MTP cohort mode is lockstep or sequential");
            options.mtp.supplied=true;continue;
        }
        if(argument.starts_with("--mtp-")) {
            const auto equal=argument.find('=');const auto key=argument.substr(0,equal);
            if(!mtp_option_names.insert(std::string(key)).second)throw std::invalid_argument("duplicate MTP option");
            std::string value;
            if(equal!=std::string_view::npos)value=argument.substr(equal+1U);
            else {if(index+1>=argc)throw std::invalid_argument("MTP option requires a value");value=argv[++index];}
            if(value.empty())throw std::invalid_argument("MTP option value is empty");
            auto& m=options.mtp;m.supplied=true;
            if(key=="--mtp-sidecar")m.sidecar=value;
            else if(key=="--mtp-sidecar-logical-name")m.sidecar_logical_name=value;
            else if(key=="--mtp-sidecar-sha256")m.sidecar_sha256=value;
            else if(key=="--mtp-target-sha256")m.target_sha256=value;
            else if(key=="--mtp-target-content")m.target_content=value;
            else if(key=="--mtp-golden")m.golden=value;
            else if(key=="--mtp-golden-sha256")m.golden_sha256=value;
            else if(key=="--mtp-golden-dump")m.golden_dump=value;
            else if(key=="--mtp-source-repository")m.repository=value;
            else if(key=="--mtp-source-revision")m.revision=value;
            else if(key=="--mtp-source-path")m.source_path=value;
            else if(key=="--mtp-converter-sha256")m.converter_sha256=value;
            else if(key=="--mtp-norm-converter-sha256")m.norm_converter_sha256=value;
            else if(key=="--mtp-converter-revision")m.converter_revision=value;
            else if(key=="--mtp-conversion")m.conversion=value;
            else if(key=="--mtp-normalized-rounding")m.normalized_rounding=value;
            else if(key=="--mtp-projection-rounding")m.projection_rounding=value;
            else if(key=="--mtp-sidecar-residency")m.sidecar_residency=value;
            else if(key=="--mtp-draft-vocab")m.draft_vocab=value;
            else if(key=="--mtp-draft-profile")m.draft_profile=value;
            else if(key=="--mtp-max-hidden-error")m.max_hidden_error=parse_double(value,"MTP hidden policy");
            else if(key=="--mtp-max-logit-error")m.max_logit_error=parse_double(value,"MTP logit policy");
            else if(key=="--mtp-spec-min-p")m.spec_min_p=parse_double(value,"MTP draft minimum probability");
            else if(key=="--mtp-sample-temperature"){m.sample_options=true;m.sample_temperature=parse_double(value,"MTP sampling temperature");}
            else if(key=="--mtp-sample-top-p"){m.sample_options=true;m.sample_top_p=parse_double(value,"MTP sampling top-p");}
            else if(key=="--mtp-sample-min-p"){m.sample_options=true;m.sample_min_p=parse_double(value,"MTP sampling min-p");}
            else if(key=="--mtp-sample-speculation"){
                if(value!="on" && value!="off")throw std::invalid_argument("MTP sample speculation is on or off");
                m.sample_options=true;m.sample_speculation=value=="on";
            }
            else if(key=="--mtp-sample-schedule"){
                if(value!="fixed" && value!="adaptive")throw std::invalid_argument("MTP sample schedule is fixed or adaptive");
                m.sample_options=true;m.sample_timing_schedule=value=="adaptive";
            }
            else if(key=="--mtp-copy-wide-rows") {
                // 0 alone = off; auto = the shared rule over the measured table; otherwise a descending list of
                // distinct sizes from {32, 16}.
                m.copy_wide_explicit=true;
                if(value=="auto") {m.copy_wide_auto=true;m.copy_wide_rows=strix::spec::wide_window_sizes(hip_qwen_wide_copy_table(),&m.copy_wide_reason);}
                else if(value!="0") for(std::size_t begin=0;begin<=value.size();) {
                    const auto end=std::min(value.find(',',begin),value.size());
                    const auto rows=parse_u64(value.substr(begin,end-begin),"MTP copy wide rows");
                    if((rows!=16U && rows!=32U) || (!m.copy_wide_rows.empty() && rows>=m.copy_wide_rows.back()))
                        throw std::invalid_argument("MTP copy wide rows must be 0 or a descending list of distinct 32/16");
                    m.copy_wide_rows.push_back(static_cast<std::uint32_t>(rows));begin=end+1U;
                }
            }
            else if(key=="--mtp-target-window-rows-set") {
                for(std::size_t begin=0;begin<=value.size();) {
                    const auto end=std::min(value.find(',',begin),value.size());
                    const auto rows=parse_u64(value.substr(begin,end-begin),"MTP window row set");
                    if((rows!=2U && rows!=4U && rows!=8U) || (!m.window_rows_set.empty() && rows<=m.window_rows_set.back()))
                        throw std::invalid_argument("MTP window row set must list ascending distinct 2/4/8");
                    m.window_rows_set.push_back(static_cast<std::uint32_t>(rows));begin=end+1U;
                }
                if(!m.window_rows)m.window_rows=m.window_rows_set.back();
            }
            else {
                const auto n=parse_u64(value,"MTP option");
                if(key=="--mtp-metadata-only"){
                    if(n!=1U)throw std::invalid_argument("MTP metadata-only requires value1");
                    m.metadata_only=true;
                }
                else if(key=="--mtp-sidecar-bytes")m.sidecar_bytes=n;
                else if(key=="--mtp-header-bytes")m.header_bytes=n;
                else if(key=="--mtp-sidecar-retained-bytes")m.sidecar_retained_bytes=n;
                else if(key=="--mtp-sidecar-setup-bytes")m.sidecar_setup_bytes=n;
                else if(key=="--mtp-golden-max-bytes")m.golden_max_bytes=n;
                else if(key=="--mtp-replay-host-bytes")m.replay_host_bytes=n;
                else if(key=="--mtp-runtime-bytes")m.runtime_bytes=n;
                else if(key=="--mtp-target-capture-bytes")m.target_capture_bytes=n;
                else if(key=="--mtp-calibration-rows"){
                    if(n<2U || n>4096U)throw std::invalid_argument("MTP calibration rows must be 2..4096");
                    m.calibration_rows=static_cast<std::uint32_t>(n);
                }
                else if(key=="--mtp-policy-id")m.policy_identity=n;
                else if(key=="--mtp-sample-seed"){m.sample_options=true;m.sample_seed=n;}
                else if(key=="--mtp-sample-top-k" || key=="--mtp-sample-repeats"){
                    if(n>UINT32_MAX)throw std::invalid_argument("MTP sampling top-k/repeats exceeds uint32");
                    m.sample_options=true;(key=="--mtp-sample-top-k"?m.sample_top_k:m.sample_repeats)=static_cast<std::uint32_t>(n);
                }
                else if(key=="--mtp-window-arena-bytes")m.window_arena_bytes=n;
                else if(key=="--mtp-window-capture-bytes")m.window_capture_bytes=n;
                else if(key=="--mtp-window-checkpoint-bytes")m.window_checkpoint_bytes=n;
                else if(key=="--mtp-window-total-bytes")m.window_total_bytes=n;
                else if(key=="--mtp-window-history-intervals")m.window_history_intervals=n;
                else if(key=="--mtp-window-expert-union-bytes"){m.window_expert_union_bytes=n;m.window_expert_union_bytes_explicit=true;}
                else if(key=="--mtp-draft-context-vocab"){
                    if(n>UINT32_MAX)throw std::invalid_argument("MTP draft context vocabulary cap must be 0..uint32");
                    m.draft_context_vocab=static_cast<std::uint32_t>(n);
                    m.draft_context_vocab_explicit=true;
                }
                else if(key=="--mtp-candidate-depth" || key=="--mtp-target-window-rows") {
                    if(n>UINT32_MAX)throw std::invalid_argument("MTP depth/rows exceeds uint32");
                    if(key=="--mtp-candidate-depth")m.candidate_depth=static_cast<std::uint32_t>(n);else m.window_rows=static_cast<std::uint32_t>(n);
                } else throw std::invalid_argument("unknown MTP option: "+std::string(key));
            }
            continue;
        }
        if (argument == "--prefetch-hc-projection-next-tile") {
            if (options.prefetch_hc_projection_next_tile)
                throw std::invalid_argument("duplicate HC next-tile prefetch option");
            options.prefetch_hc_projection_next_tile = true;
            continue;
        }
        if (argument == "--prefetch-q8-lm-head" || argument == "--wave8-q8-lm-head" ||
            argument == "--wave8-q8-gdn-input" || argument == "--wave8-q8-gdn-output" ||
            argument == "--wave8-q8-qsa-output") {
            auto& enabled = argument == "--prefetch-q8-lm-head" ? options.prefetch_q8_lm_head
                : argument == "--wave8-q8-lm-head" ? options.wave8_q8_lm_head
                : argument == "--wave8-q8-gdn-input" ? options.wave8_q8_gdn_input
                : argument == "--wave8-q8-gdn-output" ? options.wave8_q8_gdn_output
                : options.wave8_q8_qsa_output;
            if (enabled) throw std::invalid_argument("duplicate Q8 projection organization option");
            enabled = true;
            continue;
        }
        if (argument.starts_with("--session-") && !operational_session_option(argument)) options.session_options_requested = true;
        if (argument == "--session-cache" || argument == "--session-disk") {
            if (index + 1 >= argc) throw std::invalid_argument("session option requires a value");
            const std::string_view value = argv[++index];
            if (value != "on" && value != "off") throw std::invalid_argument("session switch expects on|off");
            (argument == "--session-cache" ? options.session_cache : options.session_disk) = value == "on";
            continue;
        }
        if (argument == "--session-disk-bytes") {
            if (index + 1 >= argc) throw std::invalid_argument("session option requires a value");
            options.session_disk_bytes = parse_u64(argv[++index], "session disk bytes");
            continue;
        }
        if (argument == "--session-tiled-suffix" || argument == "--session-mtp-fixed") {
            options.session_options_requested = true;
            (argument == "--session-tiled-suffix" ? options.session_tiled_suffix : options.session_mtp_fixed) = true;
            continue;
        }
        if (argument == "--session-live-control" || argument == "--session-validate-only") {
            (argument == "--session-live-control" ? options.session_live_control : options.session_validate_only) = true;
            continue;
        }
        if (argument == "--session-first-generate" || argument == "--session-capture-host-bytes") {
            if (index + 1 >= argc) throw std::invalid_argument("session option requires a value");
            const auto value = parse_u64(argv[++index], "session count/budget");
            if (!value) throw std::invalid_argument("session count/budget must be positive");
            (argument == "--session-first-generate" ? options.session_first_generate : options.session_capture_host_bytes) = value;
            continue;
        }
        if (argument == "--session-dir" || argument == "--session-ram-bytes" || argument == "--session-max-parked") {
            if (index + 1 >= argc) throw std::invalid_argument("session option requires a value");
            const std::string_view value = argv[++index];
            if (argument == "--session-dir") options.session_dir = value;
            else if (argument == "--session-ram-bytes") options.session_ram_bytes = parse_u64(value, "session RAM bytes");
            else options.session_max_parked = parse_u64(value, "session max parked");
            continue;
        }
        if (argument == "--session-save" || argument == "--session-load" || argument == "--session-then-prompt" || argument == "--session-logits") {
            if (index + 1 >= argc) throw std::invalid_argument("session option requires a value");
            auto& target = argument == "--session-save" ? options.session_save : argument == "--session-load" ? options.session_load :
                argument == "--session-then-prompt" ? options.session_then_prompt : options.session_logits;
            if (!target.empty()) throw std::invalid_argument("duplicate session option");
            target = argv[++index];
            continue;
        }
        if (argument == "--prefix-cache" || argument == "--prefix-cache-retention" ||
            argument == "--prefix-cache-inflight" || argument == "--prefix-cache-disk" || argument == "--prefix-cache-durable") {
            if (++index >= argc) throw std::invalid_argument("missing prefix cache option value");
            const std::string value = argv[index];
            if (argument == "--prefix-cache") {
                if (value != "on" && value != "off" && value != "contract")
                    throw std::invalid_argument("--prefix-cache requires on|off|contract");
                options.prefix_cache_contract = value == "contract";
                options.prefix_cache = value != "off";
            } else if(argument=="--prefix-cache-retention") {
                if (value != "fair" && value != "lru") throw std::invalid_argument("--prefix-cache-retention requires fair|lru");
                options.prefix_cache_retention = value;
            } else {
                if(value!="on" && value!="off") throw std::invalid_argument(std::string(argument)+" requires on|off");
                if(argument=="--prefix-cache-inflight") {options.prefix_cache_inflight=value=="on";options.prefix_cache_inflight_source="cli";}
                if(argument=="--prefix-cache-disk") options.prefix_cache_disk=value=="on";
                if(argument=="--prefix-cache-durable") options.prefix_cache_durable=value=="on";
            }
            continue;
        }
        if (argument == "--prefix-batch-cert" || argument == "--prefix-cache-staging-bytes" || argument == "--prefix-cache-host-bytes" || argument == "--prefix-cache-disk-bytes" ||
            argument == "--prefix-cache-every" || argument == "--prefix-cache-dir" ||
            argument == "--prefix-cache-then-prompt" || argument == "--prefix-cache-block-rows") {
            if (index + 1 >= argc || std::string_view(argv[index + 1]).starts_with("--"))
                throw std::invalid_argument(std::string(argument) + " requires a value");
            const std::string_view value = argv[++index];
            if (argument == "--prefix-cache-dir") {
                if (!options.prefix_cache_dir.empty()) throw std::invalid_argument("duplicate --prefix-cache-dir");
                options.prefix_cache_dir = value;
            } else if (argument == "--prefix-cache-then-prompt") {
                options.prefix_cache_then_prompts.emplace_back(value);
            } else if (argument == "--prefix-cache-block-rows") {
                if (options.prefix_cache_block_rows_explicit) throw std::invalid_argument("duplicate --prefix-cache-block-rows");
                options.prefix_cache_block_rows_explicit = true;
                options.prefix_cache_block_rows = parse_u64(value, "prefix cache block rows");
            } else if (argument == "--prefix-batch-cert") {
                if(value=="0" || value=="off") options.prefix_batch_cert=0;
                else if(value=="1" || value=="l0") options.prefix_batch_cert=1;
                else if(value=="capture") options.prefix_batch_cert=2;
                else if(value=="l1") options.prefix_batch_cert=3;
                else throw std::invalid_argument("--prefix-batch-cert requires 0|1|capture|l0|l1");
            } else if (argument == "--prefix-cache-staging-bytes") {
                options.prefix_cache_staging_bytes=parse_u64(value,"prefix cache staging bytes");
            } else if (argument == "--prefix-cache-host-bytes") {
                if (options.prefix_cache_host_bytes) throw std::invalid_argument("duplicate --prefix-cache-host-bytes");
                options.prefix_cache_host_bytes = parse_u64(value, "prefix cache host bytes");
                if (!options.prefix_cache_host_bytes) throw std::invalid_argument("--prefix-cache-host-bytes must be positive");
            } else if (argument == "--prefix-cache-disk-bytes") {
                if (options.prefix_cache_disk_bytes_explicit) throw std::invalid_argument("duplicate --prefix-cache-disk-bytes");
                options.prefix_cache_disk_bytes_explicit = true;
                options.prefix_cache_disk_bytes = parse_u64(value, "prefix cache disk bytes");
            } else {
                if (options.prefix_cache_every_explicit) throw std::invalid_argument("duplicate --prefix-cache-every");
                options.prefix_cache_every_explicit = true;
                options.prefix_cache_every = parse_u64(value, "prefix cache interval");
            }
            continue;
        }
        if (argument == "--http-serve") {
            if (options.http_serve) throw std::invalid_argument("duplicate --http-serve");
            options.http_serve = true;
            continue;
        }
        if (argument == "--rtx-state-import") {
            if (options.rtx_state_import && options.rtx_prefill_url.empty()) throw std::invalid_argument("duplicate --rtx-state-import");
            options.rtx_state_import = true;
            continue;
        }
        if (argument == "--http-port" || argument == "--http-bind" || argument == "--http-model-id" ||
            argument == "--http-selection-mtp" || argument == "--http-selection-fast" || argument == "--http-logprobs" || argument == "--http-logit-transforms" || argument == "--http-thinking-budget" || argument == "--http-anthropic-thinking-budget" || argument == "--http-constraints" || argument == "--http-responses" || argument == "--http-capabilities" || argument == "--http-stream-receipts" ||
            argument == "--http-sse-progress-interval" || argument == "--http-sse-keepalive" || argument == "--release-manifest" || argument == "--http-api-key-file" || argument == "--http-sampling" || argument == "--http-default-max-tokens" ||
            argument == "--http-default-temperature" || argument == "--http-default-top-k" ||
            argument == "--http-default-top-p" || argument == "--http-default-min-p" ||
            argument == "--http-max-queue" || argument == "--http-max-connections" || argument == "--http-batch" ||
            argument == "--http-slot-build" || argument == "--serve-route" || argument == "--rtx-state-import-decode-threads" ||
            argument == "--rtx-prefill" || argument == "--rtx-prefill-handoff" || argument == "--rtx-prefill-min-tokens") {
            if (index + 1 >= argc || std::string_view(argv[index + 1]).starts_with("--"))
                throw std::invalid_argument(std::string(argument) + " requires a value");
            const std::string_view value = argv[++index];
            const auto u32 = [&](const char* what) {
                const auto parsed = parse_u64(value, what);
                if (parsed > UINT32_MAX) throw std::invalid_argument(std::string(what) + " exceeds uint32");
                return static_cast<std::uint32_t>(parsed);
            };
            const auto on_off = [&] {
                if (value != "on" && value != "off") throw std::invalid_argument(std::string(argument) + " requires on|off");
                return value == "on";
            };
            if (argument == "--http-selection-mtp") options.http_selection_mtp = on_off();
            else if (argument == "--http-selection-fast") options.http_selection_fast = on_off();
            else if (argument == "--http-logprobs") options.http_logprobs = on_off();
            else if (argument == "--http-logit-transforms") options.http_logit_transforms = on_off();
            else if (argument == "--http-thinking-budget") options.http_thinking_budget = on_off();
            else if (argument == "--http-anthropic-thinking-budget") {
                if (value != "enforce" && value != "note") throw std::invalid_argument("--http-anthropic-thinking-budget requires enforce|note");
                options.http_anthropic_thinking_budget_enforce = value == "enforce";
            }
            else if (argument == "--http-constraints") options.http_constraints = on_off();
            else if (argument == "--http-responses") options.http_responses = on_off();
            else if (argument == "--http-capabilities") options.http_capabilities = on_off();
            else if (argument == "--http-stream-receipts") options.http_stream_receipts = on_off();
            else if (argument == "--http-sse-progress-interval") {
                options.http_sse_progress_interval = parse_double(value, "HTTP SSE progress interval");
                if (options.http_sse_progress_interval < 0.0) throw std::invalid_argument("HTTP SSE progress interval must be >= 0");
            }
            else if (argument == "--http-sse-keepalive") {
                options.http_sse_keepalive = parse_double(value, "HTTP SSE keepalive");
                if (options.http_sse_keepalive < 0.0) throw std::invalid_argument("HTTP SSE keepalive must be >= 0");
            } else if (argument == "--http-port") options.http_port = u32("HTTP port");
            else if (argument == "--http-bind") options.http_bind = value;
            else if (argument == "--http-model-id") { options.http_model_id = value; options.http_model_id_explicit = true; }
            else if (argument == "--release-manifest") options.release_manifest = value;
            else if (argument == "--http-api-key-file") options.http_api_key_file = value;
            else if (argument == "--http-sampling") options.http_sampling = value;
            else if (argument == "--http-default-temperature" || argument == "--http-default-top-k" ||
                     argument == "--http-default-top-p" || argument == "--http-default-min-p")
                throw std::invalid_argument(std::string(argument) + " is retired: a server-only sampling default would make the HTTP "
                    "stream differ from the command line for the same levers; send the value in the request");
            else if (argument == "--http-default-max-tokens") options.http_default_max_tokens = u32("HTTP default max tokens");
            else if (argument == "--http-max-queue") options.http_max_queue = u32("HTTP queue");
            else if (argument == "--http-batch") {
                options.http_batch = options.http_batch_cap = u32("HTTP batch");
                options.http_batch_explicit = true;
            }
            else if (argument == "--serve-route") {
                if (value != "private" && value != "cohort" && value != "auto")
                    throw std::invalid_argument("--serve-route requires auto|private|cohort");
                options.serve_route = value == "cohort" ? "cohort" : value == "auto" ? "auto" : "private";
            }
            else if (argument == "--http-slot-build") {
                if (value != "admission" && value != "on-demand")
                    throw std::invalid_argument("--http-slot-build requires on-demand|admission");
                options.http_build_slots_at_admission = value == "admission";
            }
            else if (argument == "--rtx-state-import-decode-threads") options.rtx_state_import_decode_threads = u32("rtx import decode threads");
            else if (argument == "--rtx-prefill") {
                if (!options.rtx_prefill_url.empty()) throw std::invalid_argument("duplicate --rtx-prefill");
                options.rtx_prefill_url = value;
                options.rtx_state_import = true;
            } else if (argument == "--rtx-prefill-handoff") {
                if (!options.rtx_prefill_handoff.empty()) throw std::invalid_argument("duplicate --rtx-prefill-handoff");
                options.rtx_prefill_handoff = value;
            } else if (argument == "--rtx-prefill-min-tokens") {
                options.rtx_prefill_min_tokens = u32("rtx prefill min tokens");
            } else options.http_max_connections = u32("HTTP connections");
            continue;
        }
        if (argument == "--serve-prefix-u32le") {
            if (index + 1 >= argc || options.serving_prefix_files.size() >= 64)
                throw std::invalid_argument("serving prefix requires a file and at most64 requests");
            options.serving_prefix_files.emplace_back(argv[++index]);
            continue;
        }
        if (argument == "--serve-prefix-cache-entries" || argument == "--serve-prefix-cache-snapshot-bytes" ||
            argument == "--serve-prefix-cache-capture-peak-bytes" || argument == "--serve-prefix-cache-max-tokens") {
            if (index + 1 >= argc) throw std::invalid_argument("serving prefix cache option requires a value");
            const auto value = parse_u64(argv[++index], "serving prefix cache");
            bool* supplied = argument == "--serve-prefix-cache-entries" ? &options.serving_cache_entries_explicit :
                argument == "--serve-prefix-cache-snapshot-bytes" ? &options.serving_cache_snapshot_explicit :
                argument == "--serve-prefix-cache-capture-peak-bytes" ? &options.serving_cache_peak_explicit :
                &options.serving_cache_tokens_explicit;
            if (*supplied) throw std::invalid_argument("duplicate serving prefix cache option");
            if (!value) throw std::invalid_argument("serving prefix cache limits must be positive");
            *supplied = true;
            if (argument == "--serve-prefix-cache-entries") options.serving_cache_entries = value;
            else if (argument == "--serve-prefix-cache-snapshot-bytes") options.serving_cache_snapshot_bytes = value;
            else if (argument == "--serve-prefix-cache-capture-peak-bytes") options.serving_cache_capture_peak_bytes = value;
            else options.serving_cache_max_prefix_tokens = value;
            continue;
        }
        if (argument == "--serve-prefill-rows" || argument.starts_with("--serve-prefill-rows=") ||
            argument == "--serve-prefill-workspace-budget-bytes" || argument == "--serve-prefill-host-metadata-budget-bytes") {
            std::string_view value;
            const bool row_option=argument=="--serve-prefill-rows" || argument.starts_with("--serve-prefill-rows=");
            bool* supplied=row_option?&options.serving_prefill_explicit:
                argument=="--serve-prefill-workspace-budget-bytes"?&options.serving_prefill_workspace_explicit:&options.serving_prefill_metadata_explicit;
            if(*supplied) throw std::invalid_argument("duplicate serving prefill option");
            if(argument.starts_with("--serve-prefill-rows=")) value=argument.substr(std::string_view("--serve-prefill-rows=").size());
            else {if(index+1>=argc) throw std::invalid_argument("serving prefill option requires a value");value=argv[++index];}
            const auto number=parse_u64(value,"serving prefill");
            if(!number) throw std::invalid_argument("serving prefill values must be positive");
            *supplied=true;
            if(row_option) {
                if(number!=2U && number!=4U && number!=8U && (number<16U || number>2048U))
                    throw std::invalid_argument("serving prefill rows must be2/4/8 or16..8192");
                options.serving_prefill_rows=static_cast<std::uint32_t>(number);
            } else if(argument=="--serve-prefill-workspace-budget-bytes") options.serving_prefill_workspace_budget=number;
            else options.serving_prefill_metadata_budget=number;
            continue;
        }
        if (argument == "--serve-tensor-cohort-rows" || argument.starts_with("--serve-tensor-cohort-rows=")) {
            if (options.serving_tensor_cohort_explicit) throw std::invalid_argument("duplicate serving tensor cohort selector");
            options.serving_tensor_cohort_explicit = true;
            std::string_view value;
            if (argument == "--serve-tensor-cohort-rows") {
                if (index + 1 >= argc) throw std::invalid_argument("serving tensor cohort requires rows2or4");
                value = argv[++index];
            } else value = argument.substr(std::string_view("--serve-tensor-cohort-rows=").size());
            const auto rows = parse_u64(value, "serving tensor cohort rows");
            if (rows != 2 && rows != 4) throw std::invalid_argument("serving tensor cohort rows must be2or4");
            options.serving_tensor_cohort_rows = static_cast<std::uint32_t>(rows);
            continue;
        }
        if (argument == "--serve-concurrency" || argument == "--serve-memory-budget-bytes" ||
            argument == "--serve-request-budget-bytes" || argument == "--serve-headroom-bytes") {
            if (index + 1 >= argc) throw std::invalid_argument("serving option requires a value");
            const auto value = parse_u64(argv[++index], "serving option");
            bool* explicit_value = argument == "--serve-concurrency" ? &options.serving_concurrency_explicit :
                argument == "--serve-memory-budget-bytes" ? &options.serving_memory_explicit :
                argument == "--serve-request-budget-bytes" ? &options.serving_request_explicit : &options.serving_headroom_explicit;
            if (*explicit_value) throw std::invalid_argument("duplicate serving option");
            *explicit_value = true;
            if (argument == "--serve-concurrency") {
                if (value != 1 && value != 2 && value != 4) throw std::invalid_argument("serving concurrency must be1,2or4");
                options.serving_concurrency = static_cast<std::uint32_t>(value);
            } else if (argument == "--serve-memory-budget-bytes") options.serving_memory_budget = value;
            else if (argument == "--serve-request-budget-bytes") options.serving_request_budget = value;
            else options.serving_headroom = value;
            continue;
        }
        if (argument == "--prompt-lookup") {
            if (options.prompt_lookup) throw std::invalid_argument("duplicate prompt lookup option");
            options.prompt_lookup = true;
            continue;
        }
        if (argument == "--device-queue-trace") {
            if (options.device_queue_trace) throw std::invalid_argument("duplicate device queue trace option");
            options.device_queue_trace = true;
            continue;
        }
        if (argument == "--prompt-lookup-snapshot" || argument.starts_with("--prompt-lookup-snapshot=")) {
            if (options.prompt_lookup_snapshot_explicit) throw std::invalid_argument("duplicate prompt lookup snapshot policy");
            options.prompt_lookup_snapshot_explicit = true;
            std::string_view value;
            if (argument == "--prompt-lookup-snapshot") {
                if (index + 1 >= argc) throw std::invalid_argument("snapshot policy requires a value");
                value = argv[++index];
            } else value = argument.substr(std::string_view("--prompt-lookup-snapshot=").size());
            if (value == "full-components") options.prompt_lookup_snapshot = strix::SessionSnapshotPolicy::full_components;
            else if (value == "occupied-kv-v1") options.prompt_lookup_snapshot = strix::SessionSnapshotPolicy::occupied_kv_v1;
            else throw std::invalid_argument("snapshot policy must be full-components or occupied-kv-v1");
            continue;
        }
        if (argument == "--prompt-lookup-snapshot-bytes") {
            if (options.prompt_lookup_snapshot_bytes_explicit || index + 1 >= argc)
                throw std::invalid_argument("snapshot payload budget requires exactly one positive value");
            options.prompt_lookup_snapshot_bytes_explicit = true;
            options.prompt_lookup_snapshot_bytes = parse_u64(argv[++index], "snapshot payload budget");
            if (!options.prompt_lookup_snapshot_bytes) throw std::invalid_argument("snapshot payload budget must be positive");
            continue;
        }
        if (argument == "--prompt-lookup-adaptive") {
            if (options.prompt_lookup_adaptive) throw std::invalid_argument("duplicate prompt lookup adaptive option");
            options.prompt_lookup_adaptive = true;
            continue;
        }
        if (argument == "--prompt-lookup-depth") {
            if (options.prompt_lookup_depth_explicit || index + 1 >= argc)
                throw std::invalid_argument("prompt lookup depth requires one value zero, one or two");
            const auto value = parse_u64(argv[++index], "prompt lookup depth");
            if (value > 2) throw std::invalid_argument("prompt lookup depth must be zero, one or two");
            options.prompt_lookup_depth = static_cast<std::uint32_t>(value);
            options.prompt_lookup_depth_explicit = true;
            continue;
        }
        if (argument == "--offline-compile-provenance") {
            if (!options.offline_compile_provenance_path.empty()) throw std::invalid_argument("duplicate offline compile provenance option");
            if (index + 1 >= argc || !*argv[index+1]) throw std::invalid_argument("offline compile provenance requires a file");
            options.offline_compile_provenance_path = argv[++index];
            continue;
        }
        if (argument == "--offline-tuning-cache") {
            if (!options.offline_tuning_cache_path.empty()) throw std::invalid_argument("duplicate offline tuning cache option");
            if (index + 1 >= argc || !*argv[index + 1]) throw std::invalid_argument("offline tuning cache requires a file");
            options.offline_tuning_cache_path = argv[++index];
            continue;
        }
        if (argument == "--logprob-token") {
            if (index + 1 >= argc) throw std::invalid_argument("logprob token requires an ID");
            if (options.logprob_token_ids.size() == 64U) throw std::invalid_argument("requested logprob ID list exceeds 64 entries");
            const auto id = parse_u64(argv[++index], "logprob token");
            if (id > std::numeric_limits<std::uint32_t>::max()) throw std::invalid_argument("logprob token exceeds uint32");
            options.logprob_token_ids.push_back(static_cast<std::uint32_t>(id));
            continue;
        }
        if (argument == "--known-prefix-tail-rows") {
            if (!options.known_prefix_tail_rows.empty() || options.known_prefix_tail_rows_off || index + 1 >= argc)
                throw std::invalid_argument("--known-prefix-tail-rows requires one value");
            const std::string_view value = argv[++index];
            if (value == "none") { options.known_prefix_tail_rows_off = true; continue; }
            for (std::size_t begin = 0; begin <= value.size();) {
                const auto end = std::min(value.find(',', begin), value.size());
                const auto rows = parse_u64(value.substr(begin, end - begin), "known prefill tail rows");
                if (rows < 16U || rows > 1024U || rows % 8U ||
                    (!options.known_prefix_tail_rows.empty() && rows >= options.known_prefix_tail_rows.back()))
                    throw std::invalid_argument("known prefill tail rows must be descending multiples of 8 from 16 through 1024");
                options.known_prefix_tail_rows.push_back(static_cast<std::uint32_t>(rows));
                begin = end + 1U;
            }
            continue;
        }
        if (argument == "--known-prefix-prefill-rows" || argument.starts_with("--known-prefix-prefill-rows=")) {
            if (options.known_prefix_prefill_explicit) throw std::invalid_argument("duplicate known prefill rows option");
            std::string_view value;
            if (argument == "--known-prefix-prefill-rows") {
                if (index + 1 >= argc) throw std::invalid_argument("known prefill rows require a value");
                value = argv[++index];
            } else value = argument.substr(std::string_view("--known-prefix-prefill-rows=").size());
            const auto rows = parse_u64(value,"known prefill rows");
            if (rows < 16U || rows > strix::known_prefill_max_rows)
                throw std::invalid_argument("known prefill rows must be 16 through " + std::to_string(strix::known_prefill_max_rows));
            options.known_prefix_prefill_rows = static_cast<std::uint32_t>(rows);
            options.known_prefix_prefill_explicit = true;
            continue;
        }
        if (argument == "--known-prefix-workspace-budget-bytes" || argument == "--known-prefix-host-metadata-budget-bytes" ||
            argument == "--known-prefix-uma-budget-bytes" || argument == "--known-prefix-host-headroom-bytes") {
            if (index + 1 >= argc) throw std::invalid_argument("known prefill budget requires a value");
            bool* supplied = argument == "--known-prefix-workspace-budget-bytes" ? &options.known_prefill_workspace_explicit :
                argument == "--known-prefix-host-metadata-budget-bytes" ? &options.known_prefill_metadata_explicit :
                argument == "--known-prefix-uma-budget-bytes" ? &options.known_prefill_uma_explicit : &options.known_prefill_headroom_explicit;
            if (*supplied) throw std::invalid_argument("duplicate known prefill budget");
            const auto value = parse_u64(argv[++index],"known prefill budget");
            if (!value && argument != "--known-prefix-host-headroom-bytes") throw std::invalid_argument("known prefill budgets must be positive");
            *supplied = true;
            if (argument == "--known-prefix-workspace-budget-bytes") options.known_prefill_workspace_budget = value;
            else if (argument == "--known-prefix-host-metadata-budget-bytes") options.known_prefill_metadata_budget = value;
            else if (argument == "--known-prefix-uma-budget-bytes") options.known_prefill_uma_budget = value;
            else options.known_prefill_host_headroom = value;
            continue;
        }
        if (argument == "--known-prefix-output-policy" || argument.starts_with("--known-prefix-output-policy=")) {
            if (options.known_prefix_output_policy_explicit) throw std::invalid_argument("duplicate known-prefix output policy");
            std::string_view value;
            if (argument == "--known-prefix-output-policy") {
                if (index + 1 >= argc) throw std::invalid_argument("known-prefix output policy requires a value");
                value = argv[++index];
            } else value = argument.substr(std::string_view("--known-prefix-output-policy=").size());
            if (value == "all-rows") options.known_prefix_output_policy = strix::KnownWindowOutputPolicy::all_rows;
            else if (value == "terminal-row") options.known_prefix_output_policy = strix::KnownWindowOutputPolicy::terminal_row;
            else if (value == "state-only") options.known_prefix_output_policy = strix::KnownWindowOutputPolicy::state_only;
            else throw std::invalid_argument("known-prefix output policy must be all-rows, terminal-row or state-only");
            options.known_prefix_output_policy_explicit = true;
            continue;
        }
        if (argument == "--known-prefix-rows" || argument.starts_with("--known-prefix-rows=")) {
            if (options.known_prefix_rows_explicit) throw std::invalid_argument("duplicate known-prefix rows option");
            std::string_view value;
            if (argument == "--known-prefix-rows") {
                if (index + 1 >= argc) throw std::invalid_argument("known-prefix rows require a value");
                value = argv[++index];
            } else value = argument.substr(std::string_view("--known-prefix-rows=").size());
            const auto rows = parse_u64(value, "known-prefix rows");
            if (rows != 2 && rows != 4 && rows != 8) throw std::invalid_argument("known-prefix rows must be 2, 4 or 8");
            options.known_prefix_rows = static_cast<std::uint32_t>(rows);
            options.known_prefix_rows_explicit = true;
            continue;
        }
        if (argument == "--known-prefix-full-rows") {
            if (options.known_prefix_full_rows) throw std::invalid_argument("duplicate known-prefix full rows option");
            options.known_prefix_full_rows = options.known_prefix_full_rows_explicit = true;
            continue;
        }
        if (argument == "--known-window-router-rows") {
            if (options.known_window_router_rows) throw std::invalid_argument("duplicate known-window router rows option");
            options.known_window_router_rows = true;
            continue;
        }
        if (argument == "--known-prefix-expert-union") {
            if (options.known_prefix_expert_union) throw std::invalid_argument("duplicate known-prefix expert union option");
            options.known_prefix_expert_union = true;
            continue;
        }
        if (argument == "--known-prefix-window") {
            if (options.known_prefix_window) throw std::invalid_argument("duplicate known-prefix window option");
            options.known_prefix_window = true;
            continue;
        }
        if (strix::session::kv_precision::take(argc, argv, index, options.kv_request)) {
            if (options.attention_kv_storage_explicit) throw std::invalid_argument("duplicate attention KV storage option");
            options.attention_kv_storage_explicit = true;
            continue;
        }
        if (argument == "--attention-kv-storage" || argument.starts_with("--attention-kv-storage=")) {
            if (options.attention_kv_storage_explicit) throw std::invalid_argument("duplicate attention KV storage option");
            std::string_view value;
            if (argument == "--attention-kv-storage") {
                if (index + 1 >= argc) throw std::invalid_argument("attention KV storage requires a value");
                value = argv[++index];
            } else value = argument.substr(std::string_view("--attention-kv-storage=").size());
            if (value == "bf16") options.attention_kv_storage = strix::AttentionKvStorage::bf16;
            else if (value == "kv-int8-tok-v1") options.attention_kv_storage = strix::AttentionKvStorage::int8_token;
            else throw std::invalid_argument("attention KV storage must be bf16 or kv-int8-tok-v1");
            strix::session::kv_precision::set(options.kv_request,
                options.attention_kv_storage == strix::AttentionKvStorage::bf16 ? "bf16" : "int8", "--attention-kv-storage");
            options.attention_kv_storage_explicit = true;
            continue;
        }
        if (argument == "--gdn-recurrent-storage" || argument.starts_with("--gdn-recurrent-storage=")) {
            if (options.gdn_recurrent_storage_explicit) throw std::invalid_argument("duplicate GDN recurrent storage option");
            std::string_view value;
            if (argument == "--gdn-recurrent-storage") {
                if (index + 1 >= argc) throw std::invalid_argument("GDN recurrent storage requires a value");
                value = argv[++index];
            } else value = argument.substr(std::string_view("--gdn-recurrent-storage=").size());
            if (value == "key-value") options.gdn_recurrent_storage = strix::GdnRecurrentStorage::key_value;
            else if (value == "value-key") options.gdn_recurrent_storage = strix::GdnRecurrentStorage::value_key;
            else throw std::invalid_argument("GDN recurrent storage must be key-value or value-key");
            options.gdn_recurrent_storage_explicit = true;
            continue;
        }
        if (argument == "--gdn-recurrent-layout" || argument.starts_with("--gdn-recurrent-layout=")) {
            if (options.gdn_recurrent_layout_explicit) throw std::invalid_argument("duplicate GDN recurrent layout option");
            std::string_view value;
            if (argument == "--gdn-recurrent-layout") {
                if (index + 1 >= argc) throw std::invalid_argument("GDN recurrent layout requires a value");
                value = argv[++index];
            } else value = argument.substr(std::string_view("--gdn-recurrent-layout=").size());
            if (value == "baseline") options.gdn_recurrent_layout = strix::HipGdnRecurrentLayout::baseline;
            else if (value == "stride32") options.gdn_recurrent_layout = strix::HipGdnRecurrentLayout::stride32;
            else if (value == "stride33") options.gdn_recurrent_layout = strix::HipGdnRecurrentLayout::stride33;
            else if (value == "transposed") options.gdn_recurrent_layout = strix::HipGdnRecurrentLayout::transposed;
            else throw std::invalid_argument("GDN recurrent layout must be baseline, stride32, stride33 or transposed");
            options.gdn_recurrent_layout_explicit = true;
            continue;
        }
        if (argument == "--qsa-gqa-heads-per-block") {
            if (options.qsa_gqa_explicit || index + 1 >= argc)
                throw std::invalid_argument("QSA heads per block requires one value");
            const std::string_view value = argv[++index];
            if (value == "1") options.qsa_gqa_heads_per_block = 1;
            else if (value == "2") options.qsa_gqa_heads_per_block = 2;
            else if (value == "4") options.qsa_gqa_heads_per_block = 4;
            else throw std::invalid_argument("QSA heads per block must be 1, 2 or 4");
            options.qsa_gqa_explicit = true;
            continue;
        }
        if (argument == "--qsa-hierarchical-selection") {
#ifndef STRIX_HAS_EXPERIMENTAL_Q4K_A8_RUNTIME
            throw std::invalid_argument("--qsa-hierarchical-selection requires the experimental runtime build capability");
#else
            strix::require_q4k_a8_runtime("--qsa-hierarchical-selection requires the experimental runtime build capability");
            if (options.qsa_hierarchical_selection) throw std::invalid_argument("duplicate hierarchical QSA option");
            options.qsa_hierarchical_selection = true;
            continue;
#endif
        }
        if (argument == "--gdn-islands") {
#ifndef STRIX_HAS_EXPERIMENTAL_Q4K_A8_RUNTIME
            throw std::invalid_argument("--gdn-islands requires the experimental runtime build capability");
#else
            strix::require_q4k_a8_runtime("--gdn-islands requires the experimental runtime build capability");
            if (options.gdn_islands) throw std::invalid_argument("duplicate GDN islands option");
            options.gdn_islands = true;
            continue;
#endif
        }
        if (argument == "--batched-moe-activation") {
#ifndef STRIX_HAS_EXPERIMENTAL_Q4K_A8_RUNTIME
            throw std::invalid_argument("--batched-moe-activation requires the experimental runtime build capability");
#else
            strix::require_q4k_a8_runtime("--batched-moe-activation requires the experimental runtime build capability");
            if (options.batched_moe_activation)
                throw std::invalid_argument("duplicate batched MoE activation option");
            options.batched_moe_activation = true;
            continue;
#endif
        }
        if (argument == "--moe-token-cost-policy") {
            if (options.moe_token_cost_policy) throw std::invalid_argument("duplicate observed MoE token policy");
            options.moe_token_cost_policy = true;
            continue;
        }
        if (argument == "--moe-shared-overlap") {
            if (options.moe_shared_overlap)
                throw std::invalid_argument("duplicate MoE shared overlap option");
            options.moe_shared_overlap = true;
            continue;
        }
        if (argument == "--moe-overlap-arena-budget-bytes") {
            if (options.moe_overlap_budget_explicit || index + 1 >= argc)
                throw std::invalid_argument("MoE overlap arena budget requires one byte value");
            options.moe_overlap_budget_explicit = true;
            options.moe_overlap_arena_budget_bytes = parse_u64(argv[++index], "MoE overlap arena budget");
            continue;
        }
        if (argument == "--prepared-eager") {
            if (options.prepared_eager)
                throw std::invalid_argument("duplicate prepared eager option");
            options.prepared_eager = true;
            continue;
        }
        if (argument == "--gpu-greedy-token") {
            if (options.gpu_greedy_token)
                throw std::invalid_argument("duplicate GPU greedy token option");
            options.gpu_greedy_token = true;
            continue;
        }
        if (argument == "--execution-inventory") {
            if (options.execution_inventory)
                throw std::invalid_argument("duplicate execution inventory option");
            options.execution_inventory = true;
            continue;
        }
        if (argument == "--execution-telemetry-trace") {
            if (options.execution_telemetry_trace) throw std::invalid_argument("duplicate execution telemetry trace option");
            options.execution_telemetry_trace = true;
            continue;
        }
        if (argument == "--host-dispatch-telemetry") {
            if (options.host_dispatch_telemetry)
                throw std::invalid_argument("duplicate host dispatch telemetry option");
            options.host_dispatch_telemetry = true;
            continue;
        }
        if (argument == "--optimization-profile") {
            if (!execution_option_names.insert(argument).second)
                throw std::invalid_argument("duplicate optimization profile option");
            if (index + 1 >= argc)
                throw std::invalid_argument("--optimization-profile requires auto or manual");
            options.optimization_profile = parse_optimization_profile(argv[++index]);
            options.profile_explicit = true;
            continue;
        }
        if (argument == "--q51-slot-parallel-down") {
            if (options.q51_slot_parallel_down) throw std::invalid_argument("duplicate slot-parallel Q5_1 down option");
            options.q51_slot_parallel_down = true;
            continue;
        }
        if (argument == "--grouped-exact-q51-down") {
#ifndef STRIX_HAS_EXPERIMENTAL_Q4K_A8_RUNTIME
            throw std::invalid_argument("--grouped-exact-q51-down requires the experimental runtime build capability");
#else
            strix::require_q4k_a8_runtime("--grouped-exact-q51-down requires the experimental runtime build capability");
            if(options.grouped_exact_q51_down) throw std::invalid_argument("duplicate grouped exact Q5_1 down option");
            options.grouped_exact_q51_down=true;
            continue;
#endif
        }
        if (argument == "--q4k-a8g32-gate-up") {
#ifndef STRIX_HAS_EXPERIMENTAL_Q4K_A8_RUNTIME
            throw std::invalid_argument("--q4k-a8g32-gate-up requires the experimental runtime build capability");
#else
            strix::require_q4k_a8_runtime("--q4k-a8g32-gate-up requires the experimental runtime build capability");
            if (options.q4k_a8g32_gate_up) throw std::invalid_argument("duplicate Q4K A8G32 gate/up option");
            options.q4k_a8g32_gate_up = true;
            continue;
#endif
        }
        if (argument == "--staged-moe-router-logits") {
            if (options.staged_moe_router_logits) throw std::invalid_argument("duplicate staged MoE router logits option");
            options.staged_moe_router_logits = true;
            continue;
        }
        if (argument == "--wave-moe-router-topk") {
            if (options.wave_moe_router_topk) throw std::invalid_argument("duplicate wave MoE router top-k option");
            options.wave_moe_router_topk = true;
            continue;
        }
        if (argument == "--deferred-moe-status") {
            if (options.deferred_moe_status) throw std::invalid_argument("duplicate deferred MoE status option");
            options.deferred_moe_status = true; continue;
        }
        if (argument == "--ranked-moe-router-topk") {
            if (options.ranked_moe_router_topk) throw std::invalid_argument("duplicate ranked MoE router top-k option");
            options.ranked_moe_router_topk = true;
            continue;
        }
        if (argument == "--parallel-moe-router") {
            if (options.parallel_moe_router) throw std::invalid_argument("duplicate parallel MoE router option");
            options.parallel_moe_router = true;
            continue;
        }
        if(argument=="--virtual-q8-gdn-output") {
            if(options.virtual_q8_gdn_output) throw std::invalid_argument("duplicate virtual Q8 GDN output option");
            options.virtual_q8_gdn_output=true;continue;
        }
        if(argument=="--lane-chain-hyper-output"){
            if(options.lane_chain_hyper_output)throw std::invalid_argument("duplicate lane-chain HC output option");
            options.lane_chain_hyper_output=true;continue;
        }
        if (argument == "--prefetch-q8-hyper-output") {
            if (options.prefetch_q8_hyper_output) throw std::invalid_argument("duplicate Q8 hyper output prefetch option");
            options.prefetch_q8_hyper_output = true;
            continue;
        }
        if (argument == "--prefetch-typed-hyper-rows") {
            if (options.prefetch_typed_hyper_rows) throw std::invalid_argument("duplicate typed hyper row prefetch option");
            options.prefetch_typed_hyper_rows = true;
            continue;
        }
        if (argument == "--typed-fused-hyper-projections") {
            if (options.typed_hyper_projection) throw std::invalid_argument("duplicate typed hyper projection option");
            options.typed_hyper_projection = true;
            continue;
        }
        if (argument == "--parallel-hyper-mix") {
            if (options.parallel_hyper_mix) throw std::invalid_argument("duplicate parallel hyper-mix option");
            options.parallel_hyper_mix = true;
            continue;
        }
        if(argument=="--prefetch-q8-qsa-input"){if(options.prefetch_q8_qsa_input)throw std::invalid_argument("duplicate prefetch Q8 QSA input option");options.prefetch_q8_qsa_input=true;continue;}
        if(argument=="--prefetch-q8-shared-expert"){if(options.prefetch_q8_shared_expert)throw std::invalid_argument("duplicate prefetch Q8 shared expert option");options.prefetch_q8_shared_expert=true;continue;}
        if (argument == "--prefetch-q8-gdn-input") {
            if (options.prefetch_q8_gdn_input) throw std::invalid_argument("duplicate prefetch Q8 GDN input option");
            options.prefetch_q8_gdn_input = true;
            continue;
        }
        if (argument == "--virtual-q8-gdn-input") {
            if (options.virtual_q8_gdn_input) throw std::invalid_argument("duplicate virtual Q8 GDN input option");
            options.virtual_q8_gdn_input = true;
            continue;
        }
        if (argument == "--virtual-q8-lm-head") {
            if (options.virtual_q8_lm_head) throw std::invalid_argument("duplicate virtual Q8 LM-head option");
            options.virtual_q8_lm_head = true;
            continue;
        }
        if (argument == "--staged-hyper-projections") {
            if (options.staged_hyper_projections) throw std::invalid_argument("duplicate staged hyper projections option");
            options.staged_hyper_projections = true;
            continue;
        }
        if (argument == "--fused-staged-hyper-mix") {
            if (options.fused_staged_hyper_mix) throw std::invalid_argument("duplicate fused staged hyper-mix option");
            options.fused_staged_hyper_mix = true;
            continue;
        }

        if (argument == "--no-graph") {
            if (!execution_option_names.insert(argument).second)
                throw std::invalid_argument("duplicate --no-graph option");
            graph_disabled = true;
            continue;
        }
        if (argument == "--execution-mode" || argument == "--integer-lm-head" ||
            argument == "--graph-workspace-bytes" || argument == "--graph-executable-bytes" ||
            argument == "--graph-capture-peak-bytes" || argument == "--graph-budget-bytes" ||
            argument == "--integer-internal-bytes" || argument == "--integer-retained-bytes") {
            if (!execution_option_names.insert(argument).second)
                throw std::invalid_argument("duplicate decode execution option");
            if (index + 1 >= argc) throw std::invalid_argument("decode execution option requires a value");
            const std::string_view value = argv[++index];
            if (argument == "--execution-mode") options.execution.mode = strix::parse_decode_execution_mode(value);
            else if (argument == "--integer-lm-head") options.execution.integer_head = strix::parse_decode_integer_head(value);
            else {
                const auto bytes = parse_u64(value, "decode experiment memory ceiling");
                if (argument == "--graph-workspace-bytes") options.execution.graph_workspace_bytes = bytes;
                else if (argument == "--graph-executable-bytes") options.execution.graph_executable_bytes = bytes;
                else if (argument == "--graph-capture-peak-bytes") options.execution.graph_capture_peak_bytes = bytes;
                else if (argument == "--graph-budget-bytes") options.execution.graph_budget_bytes = bytes;
                else if (argument == "--integer-internal-bytes") options.execution.integer_internal_bytes = bytes;
                else options.execution.integer_retained_bytes = bytes;
            }
            continue;
        }

        if (argument == "--validation-final-state") {
            if (index + 1 >= argc || !options.validation_final_state_path.empty())
                throw std::invalid_argument("--validation-final-state requires one fresh private directory");
            options.validation_final_state_path = argv[++index];
            if (options.validation_final_state_path.empty())
                throw std::invalid_argument("--validation-final-state directory is empty");
            continue;
        }
        if (argument == "--validation-final-state-max-bytes") {
            if (index + 1 >= argc || options.validation_final_state_budget_explicit)
                throw std::invalid_argument("--validation-final-state-max-bytes requires one byte budget");
            options.validation_final_state_budget_explicit = true;
            options.validation_final_state_maximum_bytes = parse_u64(argv[++index], "validation-final-state-max-bytes");
            continue;
        }
        if (argument == "--record-raw") {
            if (index + 1 >= argc || !options.raw_recording_path.empty()) throw std::invalid_argument("--record-raw requires one fresh private directory");
            options.raw_recording_path = argv[++index];
            continue;
        }
        if (argument == "--record-max-bytes") {
            if (index + 1 >= argc) throw std::invalid_argument("--record-max-bytes requires a byte budget");
            options.raw_maximum_bytes = parse_u64(argv[++index], "record-max-bytes");
            options.raw_policy_supplied = true;
            continue;
        }
        if (argument == "--record-state-policy") {
            if (index + 1 >= argc) throw std::invalid_argument("--record-state-policy requires final or each");
            const std::string_view value = argv[++index];
            if (value == "final") options.raw_state_policy = strix::RawBaselineStatePolicy::final;
            else if (value == "each") options.raw_state_policy = strix::RawBaselineStatePolicy::each;
            else throw std::invalid_argument("--record-state-policy requires final or each");
            options.raw_policy_supplied = true;
            continue;
        }

        if (argument == "--reference") {
            if (index + 1 >= argc) {
                throw std::invalid_argument(
                    "--reference requires a fixture path");
            }
            options.reference_path =
                argv[++index];
            continue;
        }

        if (argument == "--max-logit-error") {
            if (index + 1 >= argc) {
                throw std::invalid_argument(
                    "--max-logit-error requires a value");
            }
            options.max_logit_abs_error =
                parse_double(
                    argv[++index],
                    "max-logit-error");
            if (options.max_logit_abs_error < 0.0) {
                throw std::invalid_argument(
                    "--max-logit-error must be non-negative");
            }
            continue;
        }

        if (argument == "--unqualified-context") {
            if (options.unqualified_context) throw std::invalid_argument("duplicate unqualified context option");
            options.unqualified_context = true;
            continue;
        }
        if (argument == "--context" || argument.starts_with("--context=")) {
            options.context_explicit = true;
            // Both spellings (`--context N`, `--context=N`) reach the same value; the launcher and the other
            // engines document either one.
            if (argument != "--context") {
                options.context_tokens = parse_u64(argument.substr(10), "context");
                continue;
            }
            if (index + 1 >= argc) {
                throw std::invalid_argument(
                    "--context requires a token count");
            }
            options.context_tokens =
                parse_u64(
                    argv[++index],
                    "context");
            continue;
        }

        if (argument == "--residency") {
            if (index + 1 >= argc) {
                throw std::invalid_argument(
                    "--residency requires register or copy");
            }
            const std::string_view value =
                argv[++index];
            if (value == "register") {
                options.residency =
                    strix::HipModelResidencyMode::
                        registered_file_mapping;
            } else if (value == "copy") {
                options.residency =
                    strix::HipModelResidencyMode::
                        resident_copy;
            } else {
                throw std::invalid_argument(
                    "--residency must be register or copy");
            }
            continue;
        }

        if (argument == "--coalesce-gap") {
            if (index + 1 >= argc) {
                throw std::invalid_argument(
                    "--coalesce-gap requires bytes");
            }
            options.coalesce_gap_bytes =
                parse_u64(
                    argv[++index],
                    "coalesce-gap");
            continue;
        }

        if (argument == "--ple-cache-rows" || argument == "--ple-cache-budget-bytes") {
            if (index + 1 >= argc) throw std::invalid_argument("PLE cache option requires a value");
            bool& explicit_value = argument == "--ple-cache-rows" ? options.ple_cache_rows_explicit : options.ple_cache_budget_explicit;
            if (explicit_value) throw std::invalid_argument("duplicate PLE cache limit");
            const auto value = parse_u64(argv[++index], "PLE cache limit");
            if (!value) throw std::invalid_argument("PLE cache limits must be positive");
            explicit_value = true;
            if (argument == "--ple-cache-rows") options.ple_cache_rows = value;
            else options.ple_cache_budget_bytes = value;
            continue;
        }
        if (argument == "--ple-cpu-helper-threads" || argument.starts_with("--ple-cpu-helper-threads=")) {
            if (options.ple_cpu_helper_threads_explicit) throw std::invalid_argument("duplicate PLE CPU helper threads option");
            std::string_view value;
            if (argument == "--ple-cpu-helper-threads") {
                if (index + 1 >= argc) throw std::invalid_argument("PLE CPU helper threads require a value");
                value = argv[++index];
            } else value = argument.substr(std::string_view("--ple-cpu-helper-threads=").size());
            const auto count = parse_u64(value, "PLE CPU helper threads");
            if (count < 1U || count > 8U) throw std::invalid_argument("PLE CPU helper threads must be 1 through 8 when explicit");
            options.ple_cpu_helper_threads = static_cast<std::uint32_t>(count);
            options.ple_cpu_helper_threads_explicit = true;
            continue;
        }
        if (argument == "--planned-ple-io") {
            options.planned_ple_io = true;
            continue;
        }

        if (argument == "--ple-max-rows-per-io") {
            if (index + 1 >= argc) {
                throw std::invalid_argument(
                    "--ple-max-rows-per-io requires a value");
            }
            options.ple_max_rows_per_io =
                parse_u64(
                    argv[++index],
                    "ple-max-rows-per-io");
            continue;
        }

        if (argument == "--ple-max-inflight-ios") {
            if (index + 1 >= argc) {
                throw std::invalid_argument(
                    "--ple-max-inflight-ios requires a value");
            }
            options.ple_max_inflight_ios =
                parse_u64(
                    argv[++index],
                    "ple-max-inflight-ios");
            continue;
        }

        if (argument == "--generate") {
            if (index + 1 >= argc) {
                throw std::invalid_argument(
                    "--generate requires a token count");
            }
            options.generate_tokens =
                parse_u64(
                    argv[++index],
                    "generate");
            continue;
        }

        if (argument == "--eos-token") {
            if (index + 1 >= argc) {
                throw std::invalid_argument(
                    "--eos-token requires a token id");
            }
            const auto value =
                parse_u64(
                    argv[++index],
                    "eos-token");
            if (value >
                std::numeric_limits<std::uint32_t>::max()) {
                throw std::out_of_range(
                    "eos-token exceeds uint32");
            }
            options.eos_token =
                static_cast<std::uint32_t>(
                    value);
            continue;
        }

        if (argument == "--prefix-cache-roundtrip") {
            options.prefix_cache_roundtrip = true;
            continue;
        }

        if (argument.starts_with("--")) {
            throw std::invalid_argument(
                "unknown option: " +
                std::string(argument));
        }

        const auto token =
            parse_u64(
                argument,
                "token id");
        if (token >
            std::numeric_limits<
                std::uint32_t>::max()) {
            throw std::out_of_range(
                "token id exceeds uint32");
        }
        options.tokens.push_back(
            static_cast<std::uint32_t>(
                token));
    }

    // The explicit off switch wins independently of argv order, before execution-mode admission.
    // Shared MTP graph readers cache at first use, after startup option resolution.
    if (graph_disabled) {
        options.execution.mode = DecodeExecutionMode::eager;
        // The graph ceilings belong to the mode they bound: eager admission refuses them, so a complete graph
        // command with --no-graph appended would otherwise be rejected instead of switched off.
        options.execution.graph_workspace_bytes = options.execution.graph_executable_bytes = 0;
        options.execution.graph_capture_peak_bytes = options.execution.graph_budget_bytes = 0;
        for (const char* key : {"STRIX_MTP_WINDOW_GRAPH", "STRIX_MTP_COHORT_ACCEPT_GRAPH", "STRIX_DFLASH_GRAPH"})
            if (!levers::publish_and_export(key, "0"))
                throw std::runtime_error("--no-graph: cannot publish graph off control");
    }
    options.moe_request.validate();
    validate_release_manifest(options);

    // Baseline keeps the same semantic validators as historical argv resolution.
    validate_model_copy_cli(options);
    apply_http_mtp_auto_calibration(options);
    if (!options.print_model_graph && !options.print_plan && options.tokens.empty() && options.serving_prefix_files.empty() &&
        !(options.http_serve && serial_pair_http(options)) && !serial_moe_http(options) &&
        options.reference_path.empty()) {
        throw std::invalid_argument(
            "at least one token id or --reference is required");
    }
    if (options.generate_tokens != 0 &&
        !options.reference_path.empty()) {
        throw std::invalid_argument(
            "--generate and --reference are separate execution modes");
    }
    if (options.generate_tokens != 0 &&
        options.tokens.empty() && options.serving_prefix_files.empty()) {
        throw std::invalid_argument(
            "--generate requires at least one prefix token id or serving prefix file");
    }
    if (options.validation_final_state_budget_explicit && options.validation_final_state_path.empty())
        throw std::invalid_argument("final state export budget requires --validation-final-state");
    if (!options.validation_final_state_path.empty()) {
        if (!options.validation_final_state_maximum_bytes || (!options.generate_tokens &&
            !(options.known_prefix_window && options.known_prefix_prefill_rows &&
              options.known_prefix_output_policy == strix::KnownWindowOutputPolicy::state_only)) ||
            !options.raw_recording_path.empty() || !options.reference_path.empty() ||
            options.prefix_cache_roundtrip || options.execution.mode != strix::DecodeExecutionMode::eager ||
            options.execution.integer_head != strix::DecodeIntegerHead::none)
            throw std::invalid_argument("final state validation requires eager generation without RAW, reference, roundtrip or integer head");
        strix::validate_final_generation_state_destination(options.validation_final_state_path);
    }
    if ((options.prefetch_q8_lm_head || options.wave8_q8_lm_head || options.wave8_q8_gdn_input ||
         options.wave8_q8_gdn_output || options.wave8_q8_qsa_output) &&
        (options.execution.mode != strix::DecodeExecutionMode::eager ||
         options.execution.integer_head != strix::DecodeIntegerHead::none))
        throw std::invalid_argument("Q8 projection organizations require eager execution without integer head");
    if (options.q51_slot_parallel_down &&
        (options.execution.mode != strix::DecodeExecutionMode::eager ||
         options.execution.integer_head != strix::DecodeIntegerHead::none))
        throw std::invalid_argument("slot-parallel Q5_1 down requires eager execution without integer head");
    if (options.prefetch_hc_projection_next_tile &&
        (options.execution.mode != strix::DecodeExecutionMode::eager ||
         options.execution.integer_head != strix::DecodeIntegerHead::none))
        throw std::invalid_argument("HC next-tile prefetch requires eager execution without integer head");
    if (options.wave8_q8_lm_head && !options.prefetch_q8_lm_head)
        throw std::invalid_argument("wave8 Q8 LM head requires explicit prefetch Q8 LM head");
    if (options.batched_moe_activation && options.execution.mode != strix::DecodeExecutionMode::eager)
        throw std::invalid_argument("batched MoE activation requires eager mode");
    if (options.moe_shared_overlap && (options.prefix_cache_roundtrip ||
        options.execution.mode != strix::DecodeExecutionMode::eager ||
        options.execution.integer_head != strix::DecodeIntegerHead::none))
        throw std::invalid_argument("MoE shared overlap requires eager mode without integer head or prefix roundtrip");
    if ((options.moe_overlap_budget_explicit && !options.moe_shared_overlap) ||
        (options.moe_shared_overlap && !options.moe_overlap_arena_budget_bytes))
        throw std::invalid_argument("MoE overlap arena budget requires enabled overlap and nonzero bytes");
    if (options.gdn_islands && (options.execution.mode != strix::DecodeExecutionMode::eager ||
        options.execution.integer_head != strix::DecodeIntegerHead::none || options.prefix_cache_roundtrip ||
        (options.wave8_q8_gdn_input != options.wave8_q8_gdn_output)))
        throw std::invalid_argument("GDN islands require eager floating execution without prefix roundtrip and paired wave8 GDN flags");
    if (options.prepared_eager && (options.prefix_cache_roundtrip ||
        options.execution.mode != strix::DecodeExecutionMode::eager ||
        options.execution.integer_head != strix::DecodeIntegerHead::none))
        throw std::invalid_argument("prepared eager execution excludes graph, integer head and prefix roundtrip");
    if (options.gpu_greedy_token && (!options.generate_tokens ||
        !options.reference_path.empty() || !options.raw_recording_path.empty() ||
        options.prefix_cache_roundtrip || options.execution.mode != strix::DecodeExecutionMode::eager ||
        options.execution.integer_head != strix::DecodeIntegerHead::none))
        throw std::invalid_argument("GPU greedy token output requires eager generation without RAW, reference, roundtrip or integer head");
    if ((options.ple_cache_rows_explicit || options.ple_cache_budget_explicit) &&
        (!options.ple_cache_rows_explicit || !options.ple_cache_budget_explicit))
        throw std::invalid_argument("PLE cache requires both positive explicit row and byte limits");
    if (!options.offline_compile_provenance_path.empty() && options.offline_tuning_cache_path.empty())
        throw std::invalid_argument("offline compile provenance requires --offline-tuning-cache");
    validate_moe_token_cost_options(options);
    validate_prompt_lookup_snapshot_options(options);
    apply_mtp_copy_wide_default(options);
    if (!defer_qpf2k_defaults)
        apply_default_known_prefill_tails(options);
    if (!http_prefill_pending(options)) validate_known_prefill_options(options);
    validate_serving_prefix_cache_limits(options);
    if (options.serving_prefix_files.empty() && (options.serving_tensor_cohort_explicit || options.serving_concurrency_explicit || options.serving_memory_explicit ||
        options.serving_request_explicit || options.serving_headroom_explicit))
        throw std::invalid_argument("serving controls require --serve-prefix-u32le");
    if (options.known_prefix_output_policy_explicit && !options.known_prefix_window && !http_prefill_pending(options))
        throw std::invalid_argument("known-prefix output policy requires --known-prefix-window");
    if (options.known_prefix_expert_union && !options.known_prefix_window && !http_prefill_pending(options))
        throw std::invalid_argument("known-prefix expert union requires --known-prefix-window");
    if (options.known_prefix_rows_explicit && !options.known_prefix_window)
        throw std::invalid_argument("known-prefix rows require --known-prefix-window");
    if (options.prompt_lookup_adaptive && (!options.prompt_lookup || options.prompt_lookup_depth_explicit))
        throw std::invalid_argument("adaptive prompt lookup requires --prompt-lookup without an explicit fixed depth");
    if (options.prompt_lookup_depth_explicit && !options.prompt_lookup)
        throw std::invalid_argument("prompt lookup depth requires --prompt-lookup");
    if (options.device_queue_trace && !options.host_dispatch_telemetry)
        throw std::invalid_argument("device queue trace requires --host-dispatch-telemetry");
    if (options.execution_telemetry_trace && !options.host_dispatch_telemetry)
        throw std::invalid_argument("execution telemetry trace requires host dispatch telemetry");
    std::uint32_t yarn_factor = 0;
    if (options.baseline) {
        if (yarn_cli && *yarn_cli != "off") options.suppressed_yarn_request = "--rope-yarn=" + *yarn_cli;
        if (yarn_env && *yarn_env != "off") {
            if (!options.suppressed_yarn_request.empty()) options.suppressed_yarn_request += "; ";
            options.suppressed_yarn_request += "STRIX_QWEN_ROPE_YARN=" + *yarn_env;
        }
    } else {
        // Explicit CLI off overrides an inherited request, including its validation.
        if (!yarn_cli || *yarn_cli != "off") {
            const auto cli = yarn_cli ? strix::parse_qwen_rope_yarn(*yarn_cli) : 0U;
            const auto env = yarn_env ? strix::parse_qwen_rope_yarn(*yarn_env) : 0U;
            if (cli && env && cli != env)
                throw std::invalid_argument("conflicting --rope-yarn and STRIX_QWEN_ROPE_YARN");
            yarn_factor = yarn_cli ? cli : env;
        }
    }
    if (!options.deploy_file.empty() || options.deploy_check) {
        auto spec = strix::deploy::load_spec(options.deploy_file.empty() ? "auto" : options.deploy_file);
        if (strix::deploy::pinned(spec, "context")) {
            if (options.context_explicit && options.context_tokens != spec.context)
                throw std::invalid_argument("deployment context pin differs from --context");
            options.context_tokens = spec.context; options.context_explicit = true;
        } else spec.context = static_cast<std::uint32_t>(options.context_tokens);
        options.deployment_spec = std::make_shared<const strix::deploy::Spec>(std::move(spec));
    }
    // A native request above the common extent needs the actual checkpoint.
    // Do this before HTTP and multi-rank storage policies can infer the opt-in.
    std::optional<strix::session::MtpTargetShape> model_shape;
    const auto inspect_native_positions = [&] {
        std::error_code ec;
        if (std::filesystem::is_regular_file(options.model_path, ec)) {
            const auto header = gguf::read_file(options.model_path);
            options.native_positions = qwen_description::verified_native_positions(header);
            model_shape = strix::session::mtp_target_shape(header);
        }
    };
    // CLI and server share this refusal. Capacity never opts into experimental arithmetic.
    // Validate a known native prompt's complete extent even when --context was omitted.
    std::uint64_t extent = options.context_tokens;
    if (!yarn_factor || options.baseline) {
        if (options.generate_tokens > UINT64_MAX - options.tokens.size())
            throw std::invalid_argument("native rotary context overflows prompt plus generation");
        extent = std::max(extent, static_cast<std::uint64_t>(options.tokens.size()) + options.generate_tokens);
        if (extent > strix::RotaryDescriptor::original_max) inspect_native_positions();
        if (options.native_positions > strix::RotaryDescriptor::original_max) {
            if (!options.context_explicit || !options.unqualified_context)
                throw std::invalid_argument("native rotary context beyond 262144 requires --context and --unqualified-context");
            if (extent > options.context_tokens)
                throw std::invalid_argument("native rotary context requires --context to cover prompt plus generation");
        }
    }
    options.rotary = strix::validate_qwen_rotary_request(yarn_factor,
        options.context_explicit, extent, options.baseline, options.native_positions);
    if (options.rotary.mode() == strix::RotaryMode::yarn) {
        const auto reason = yarn_route_refusal(options);
        if (!reason.empty()) throw std::invalid_argument(reason);
        options.unqualified_context = true;
        if(options.mtp.enabled) {
            options.known_prefix_window=options.known_prefix_full_rows=true;
            if(!options.known_prefix_prefill_rows) options.known_prefix_prefill_rows=8192U;
        }
    }
    if (options.context_tokens == 0) {
        throw std::invalid_argument(
            "context must be non-zero");
    }
    options.mtp_native_bundle = !options.mtp_bundle_path.empty() && options.rotary.mode()!=strix::RotaryMode::yarn;
    // The deploy context pin reserves capacity for the tiled handoff. Keep the
    // same long-context admission the CLI applies when deriving its own capacity.
    const char* pipe = strix::envcfg::text("STRIX_QWEN_PF_PIPE");
    const bool deploy_pair = options.deployment_spec &&
        (deploy::staged_topology(options.deployment_spec->topology) ||
         (options.deployment_spec->topology == "auto" && pipe && std::string_view(pipe) == "1"));
    if (served_context_implies_unqualified(options) || (resident_layer_pair(options) && options.context_explicit && options.context_tokens != 8192U) ||
        (deploy_pair && options.context_explicit && options.context_tokens != 8192U))
        options.unqualified_context = true;
    if (options.unqualified_context && !options.context_explicit)
        throw std::invalid_argument("--unqualified-context requires --context");
    if (!options.raw_recording_path.empty()) {
        strix::validate_raw_baseline_output_directory(options.raw_recording_path);
    }
    else if (options.raw_policy_supplied) throw std::invalid_argument("recording policy requires --record-raw");
    if (options.deferred_moe_status && (options.execution.mode != strix::DecodeExecutionMode::eager ||
        options.execution.integer_head != strix::DecodeIntegerHead::none))
        throw std::invalid_argument("--deferred-moe-status requires eager C1 without an integer-head stream");
    options.execution.validate(options.residency == strix::HipModelResidencyMode::resident_copy,
                               options.prefix_cache_roundtrip);
    if (options.execution.mode == strix::DecodeExecutionMode::graph && options.planned_ple_io)
        throw std::invalid_argument("graph mode uses resident device PLE gather, not planned host IO");
    if (options.ple_max_inflight_ios == 0) {
        throw std::invalid_argument(
            "ple-max-inflight-ios must be non-zero");
    }
    if(options.grouped_exact_q51_down && !options.q4k_a8g32_gate_up)
        throw std::invalid_argument("--grouped-exact-q51-down requires --q4k-a8g32-gate-up");
    if (options.staged_moe_router_logits && !options.parallel_moe_router)
        throw std::invalid_argument("staged router logits requires parallel projection");
    if (options.staged_moe_router_logits && (options.mtp.enabled || options.mtp.supplied))
        throw std::invalid_argument("staged router logits excludes MTP");
    if (options.wave_moe_router_topk && (!options.parallel_moe_router || options.ranked_moe_router_topk))
        throw std::invalid_argument("--wave-moe-router-topk requires --parallel-moe-router and excludes --ranked-moe-router-topk");
    if (options.ranked_moe_router_topk && !options.parallel_moe_router)
        throw std::invalid_argument("--ranked-moe-router-topk requires --parallel-moe-router");
    if (options.prefetch_q8_gdn_input && !options.virtual_q8_gdn_input)
        throw std::invalid_argument("--prefetch-q8-gdn-input requires --virtual-q8-gdn-input");
    if(options.lane_chain_hyper_output && !options.prefetch_q8_hyper_output)
        throw std::invalid_argument("--lane-chain-hyper-output requires --prefetch-q8-hyper-output");
    if (options.prefetch_q8_hyper_output && !options.typed_hyper_projection)
        throw std::invalid_argument("Q8 hyper output prefetch requires typed projection mode");
    if (options.prefetch_typed_hyper_rows && !options.typed_hyper_projection)
        throw std::invalid_argument("typed hyper row prefetch requires typed projection mode");
    if (options.typed_hyper_projection && !(options.parallel_hyper_mix && options.staged_hyper_projections && options.fused_staged_hyper_mix))
        throw std::invalid_argument("typed hyper projections require parallel, staged and fused options");
    if (options.staged_hyper_projections && !options.parallel_hyper_mix)
        throw std::invalid_argument("--staged-hyper-projections requires --parallel-hyper-mix");
    if (options.fused_staged_hyper_mix && !options.staged_hyper_projections)
        throw std::invalid_argument("--fused-staged-hyper-mix requires --staged-hyper-projections");
    if (options.virtual_q8_lm_head && options.execution.integer_head != strix::DecodeIntegerHead::none)
        throw std::invalid_argument("integer and virtual Q8 LM heads are mutually exclusive");
    // The requested tier against the explicit decode and prompt recipes, before any route rule reads them (the
    // resolver repeats the decode check for its row; apply_numerical_profile checks the final recipes).
    require_numerical_recipe_tier(options);
    validate_teacher_forced_score(options);
    if (numerical_profile_dense_trellis(options.numerical_profile) != !options.dense_trellis_pack_path.empty())
        throw std::invalid_argument("the explicit dense trellis numerical profile and its pinned pack are required together");
    if (!options.dense_trellis_pack_path.empty() && (!options.numerical_profile_explicit || !options.dense_q6p_pack_path.empty()))
        throw std::invalid_argument("dense trellis requires an explicit profile and excludes a Q6P32 overlay");
    if (!options.dense_trellis_pack_path.empty() && (options.http_serve || options.http_batch || !options.mtp.cohort.empty()))
        throw std::invalid_argument("the experimental dense trellis route is one-shot C1 only");
#if !defined(STRIX_HAS_EXPERIMENTAL_DENSE_TRELLIS)
    if (!options.dense_trellis_pack_path.empty())
        throw std::invalid_argument("dense trellis runtime is disabled in this build");
#endif
    // Direct HIP invocations have no launcher preset. Match the GGUF target even
    // with --no-mtp. An unknown target keeps the existing implicit policy.
    const auto target_shape = [&]() -> const strix::session::MtpTargetShape& {
        if (!model_shape) model_shape = strix::session::mtp_target_shape(options.model_path);
        return *model_shape;
    };
    if (!options.product_profile_requested) {
        const auto& shape = target_shape();
        const auto tier = strix::qwen::profile::implicit_tier(shape.architecture, shape.hidden, shape.layers);
        if (tier != strix::qwen::profile::kImplicit) {
            options.product_profile_requested = tier;
            options.product_profile_inputs.preset = true;
        }
    }
    validate_numerical_profile_cli(options);
    if (!options.prefill_profile_deferred || options.route_owned || options.numerical_profile_explicit)
        validate_prefill_numerical_profile_cli(options);
    if (standard_sampling) {
        if (options.http_serve)
            throw std::invalid_argument("set sampling parameters in the HTTP request body");
        for (const auto* key : {"--mtp-sample-temperature", "--mtp-sample-top-k", "--mtp-sample-top-p",
                                "--mtp-sample-min-p", "--mtp-sample-seed"})
            if (mtp_option_names.contains(key)) throw std::invalid_argument("use one spelling for CLI sampling parameters");
        const auto policy = sampling.policy();
        auto& m = options.mtp;
        m.sample_temperature = policy.temperature;
        m.sample_top_k = policy.top_k;
        m.sample_top_p = policy.top_p;
        m.sample_min_p = policy.min_p;
        m.sample_seed = policy.seed;
        m.sample_options = m.sample_options || m.enabled;
        if (!m.enabled && token_sampling_enabled(policy) &&
            (options.prompt_lookup || options.session_options_requested || options.teacher_forced_score ||
             options.rtx_state_import || !options.rtx_state_import_file.empty()))
            throw std::invalid_argument("sampling requires fresh generation without prompt-lookup or capture modes");
    }
    apply_mtp_draft_profile(options.mtp);
    if (options.mtp.enabled && (options.mtp.sidecar_sha256 == mtp_qwen4_draft_profile.sidecar_sha256 ||
        strix::session::mtp_draft_matches_shape(mtp_qwen4_draft_profile, target_shape()))) {
        auto& m=options.mtp;
        auto sha=m.sidecar_sha256;
        for (auto& c:sha) if (c>='A' && c<='F') c=static_cast<char>(c-'A'+'a');
        if (sha != mtp_qwen4_draft_profile.sidecar_sha256 || m.sidecar_bytes != mtp_qwen4_draft_profile.sidecar_bytes)
            throw strix::session::Qwen4DrafterRefusal(strix::session::required_qwen4_drafter() +
                "; sidecar size or SHA-256 pin differs");
        m.sidecar_sha256=std::move(sha);
        if (assets == DecodeAssets::verify) strix::session::verify_qwen4_drafter(m.sidecar);
    }
    const auto draft_tier = options.product_profile_requested.value_or(strix::qwen::profile::kImplicit);
    const bool implicit_block = !options.dflash_directory.empty() && !options.dflash_score_only &&
        options.mtp.enabled && (draft_tier == profile::Name::fast || draft_tier == profile::Name::turbo);
    const bool sampled_block = (options.dflash_speculate || implicit_block) &&
        (mtp_sampling(options.mtp) || options.http_serve);
    options.mtp.sampler_options = validate_sampling_startup_environment(
        sampled_block ? SampledAcceptance::rejection : SampledAcceptance::coupled);
    resolve_http_route(options);
    validate_mtp_cli(options);
    apply_prefix_cache_environment(options, [](const char* name) -> std::optional<std::string_view> {
        return parse_options_prefix_cache_environment(name);
    });
    const bool defer_serve_prefill = http_prefill_pending(options);
    if (!defer_serve_prefill) validate_prefix_state_cache(options);
    validate_http_serve(options, defer_serve_prefill);
    // The preset's resident pack is named beside the model file.
    if (auto& pack = options.product_profile_inputs.weights.profile_pack;
        pack && !pack->empty() && std::filesystem::path(*pack).is_relative())
        *pack = (std::filesystem::path(options.model_path).parent_path() / *pack).string();
    // Load the HTTP owners for the short-prompt FAST band. The actual request
    // length selects the launch policy; the context cap sizes the owners.
    const bool serving_profile = options.http_serve || options.teacher_prompt_route;
    options.product_profile_inputs.max_prompt_tokens = options.http_serve ? 1U :
        serving_profile || options.tokens.empty() ? options.context_tokens : static_cast<std::uint64_t>(options.tokens.size());
    options.product_profile_inputs.regimes = strix::qwen::profile::fast_regimes;
    options.profile_device_class = std::string(device_class);
    options.profile_device_product = std::string(device_product);
    const auto promotion_tier = options.product_profile_requested.value_or(strix::qwen::profile::kImplicit);
    options.promotion = strix::profile::promotion_scope(
        !device_product.empty() && qwen_promotion_key_wanted(promotion_tier), std::string(device_product),
        options.model_path, serving_profile ? "serve" : "cli", 1U);
    // Timing ladder rows still need a matching execution key. HTTP only binds
    // the three FAST prefill defaults at request time.
    if (serving_profile) {
        options.product_profile_inputs.regime = strix::profile::startup_prefill_regime(device_class);
        options.product_profile = strix::qwen::profile::resolve_requested(
            options.product_profile_requested, options.product_profile_inputs);
    } else {
        options.product_profile = resolve_request_product_profile(options, options.tokens.size());
    }
    options.mtp.confidence_depth=spec::MtpConfidenceDepth::resolve(
        options.product_profile_requested.value_or(profile::Name::standard),options.mtp.confidence_cut);
    // KV precision: --kv, else the tier policy (qwen_tier_kv: BF16 in EXACT / FAST; TURBO per the shared KV form table).
    options.kv = qwen_tier_kv(options, options.product_profile.profile);
    options.attention_kv_storage = options.kv.precision == strix::session::kv_precision::Precision::int8
        ? strix::AttentionKvStorage::int8_token : strix::AttentionKvStorage::bf16;
    options.qsa_fast_int8 = qwen_qsa_fast_int8(options.kv);
    // One startup refusal for a bad value (the resolver never parses the environment).
    options.lever_capability = qwen_lever::parse_switch(strix::envcfg::lookup_unrecorded("STRIX_QWEN_LEVER_CAPABILITY"));
    options.lever_ext = qwen_lever::parse_extensions(strix::envcfg::lookup_unrecorded("STRIX_QWEN_LEVER_EXT"));
    if (const char* pair = strix::envcfg::lookup_unrecorded("STRIX_QWEN_MOE_WAVE_PAIR"); pair != nullptr && pair[0] != 0) {
        const std::string_view v(pair);
        if (v != "0" && v != "1") throw std::invalid_argument("STRIX_QWEN_MOE_WAVE_PAIR must be 0 or 1");
        options.moe_wave_pair_request = v == "1";
    }
    // Default on (H32 packs, TURBO, wave rows): receipt k-h32fix2 t1r2 (Qwen4 35B-A3B H32 C1 TURBO 256,
    // same binary): decode 8119 / 7978 ms -> 7178 / 7168 ms, ids identical (also with the wave pair). =0 off.
    options.moe_h32_stage_request = strix::envcfg::flag("STRIX_MOE_H32_DECODE_STAGE", true);
    // The capability prompt route is on by default (with or without a drafter bundle; the bundle's verify window is
    // that route's window); STRIX_QWEN_PROMPT_CAPABILITY=0 turns it off. The resolver still admits it only for a
    // contract whose rows families qualify (capability_prompt_candidate); the qualified Flash Next content never enters.
    if (const char* history = strix::envcfg::lookup_unrecorded("STRIX_MTP_HISTORY_COPY"))
        options.mtp.history_copy = lookup::parse_history_copy_mode(history);
    options.mtp.paged_lookup = paged_levers::lookup_mode();
    options.mtp.paged_lookup_oracle = strix::envcfg::flag("STRIX_PAGED_TRIGRAM_LOOKUP_ORACLE", false);
    options.mtp.burst_depth = strix::envcfg::flag("STRIX_MTP_BURST_DEPTH", false);
    options.mtp.burst_feedback = strix::profile::drafter::mtp_feedback(
        options.product_profile.profile, options.baseline, options.mtp.burst_depth);
    if (options.mtp.block_drafter.empty())
        if (const char* file = strix::envcfg::text("STRIX_BLOCK_DRAFTER_FILE"); file != nullptr && file[0] != 0)
            options.mtp.block_drafter = file;
    if (options.mtp.history_copy==lookup::HistoryCopyMode::gpu || options.mtp.paged_lookup==lookup::PagedLookupMode::on ||
        options.mtp.burst_depth) {
        const char* controller=strix::envcfg::lookup_unrecorded("STRIX_MTP_CONTROLLER");
        options.mtp.history_copy_ordinary_controller=(!controller || std::string_view(controller)!="survival") &&
            !strix::envcfg::flag("STRIX_MTP_DIAG_FULL_CHAIN",false);
    }
    options.prompt_capability = qwen_lever::parse_prompt_switch(strix::envcfg::lookup_unrecorded("STRIX_QWEN_PROMPT_CAPABILITY"));
    options.prompt_grouped_moe_request =
        qwen_lever::parse_grouped_moe_switch(strix::envcfg::lookup_unrecorded("STRIX_QWEN_PROMPT_GROUPED_MOE"));
    options.prompt_moe_wmma_request =
        qwen_lever::parse_prompt_moe_wmma_switch(strix::envcfg::text("STRIX_QWEN_PROMPT_MOE_WMMA"));
    if (const char* code = strix::envcfg::text("STRIX_PREFILL_MOE_BF16_CODE"); code && *code)
        options.prompt_moe_bf16_code_request = strix::envcfg::parse_flag(code, false, strix::EnvFlagMatch::exact);
    const char* code_tile = strix::envcfg::lookup_unrecorded("STRIX_PREFILL_MOE_BF16_CODE_TILE");
    const bool wide_code = code_tile && *code_tile
        ? std::string_view(code_tile) == "128"
        : strix::envcfg::parse_flag(strix::envcfg::lookup_unrecorded("STRIX_PREFILL_MOE_BF16_CODE_TILE_128"), false,
            strix::EnvFlagMatch::exact);
    options.prompt_moe_bf16_code_schedule_request = wide_code ||
        strix::envcfg::parse_flag(strix::envcfg::lookup_unrecorded("STRIX_PREFILL_MOE_BF16_CODE_ACTIVATION"), false,
            strix::EnvFlagMatch::exact) ||
        strix::envcfg::parse_flag(strix::envcfg::lookup_unrecorded("STRIX_PREFILL_MOE_BF16_CODE_PERSISTENT"), false,
            strix::EnvFlagMatch::exact);
    options.prompt_qsa_eight_heads_request =
        qwen_lever::parse_prompt_qsa_eight_heads_switch(strix::envcfg::text("STRIX_PREFILL_QSA_EIGHT_HEADS"));
    {   // Shared MoE core switches (strix/moe/expert_gemm_override.hpp), read here for the Qwen prompt route.
        const char* body = strix::envcfg::lookup_unrecorded("STRIX_MOE_EXPERT_GEMM");
        options.prompt_moe_w4a4_request = body != nullptr && std::string_view(body) == "w4a4";
        // The H32 images and the W4A4 / fused body are unqualified lossy candidates: the shared explicit admission.
        const char* pending = strix::envcfg::lookup_unrecorded("STRIX_QWEN_PROFILE_ALLOW_PENDING");
        require_prompt_moe_switch_tier(options, strix::envcfg::lookup_unrecorded("STRIX_MOE_H32_IMAGE"), body,
            pending != nullptr && std::string_view(pending) == "1");
        const char* act = strix::envcfg::lookup_unrecorded("STRIX_MOE_W4A4_ACT");
        bool ok = true;
        options.prompt_moe_w4a4_form = strix::moe_core::expert_gemm::parse_w4a4_activation(act ? act : "", ok,
            options.prompt_moe_w4a4_act_given);
        if (!ok) throw std::invalid_argument("STRIX_MOE_W4A4_ACT must be policy, rot (or g32), h128 (or h32) or plain");
        const char* arm = strix::envcfg::lookup_unrecorded("STRIX_MOE_W4A4_ARM");
        options.prompt_moe_w4a4_arm = strix::moe_core::expert_gemm::parse_w4a4_arm(arm ? arm : "", ok);
        if (!ok) throw std::invalid_argument("STRIX_MOE_W4A4_ARM must be p1, p2 or p3");
        const char* smooth = strix::envcfg::lookup_unrecorded("STRIX_MOE_W4A4_SMOOTH");
        options.prompt_moe_w4a4_smooth = smooth ? smooth : "";
        const char* image = strix::envcfg::lookup_unrecorded("STRIX_MOE_W4A4_IMAGE");
        options.prompt_moe_w4a4_stream = strix::moe_core::expert_gemm::parse_w4a4_image_stream(image ? image : "", ok);
        if (!ok) throw std::invalid_argument("STRIX_MOE_W4A4_IMAGE must be stream or resident");
    }
    options.capability_prompt_f16_request =
        qwen_lever::parse_prompt_f16_switch(strix::envcfg::text("STRIX_QWEN_CAPABILITY_PROMPT_F16"));
    if (const char* bf16 = strix::envcfg::text("STRIX_PREFILL_Q8_BF16"); bf16 && *bf16)
        options.capability_prompt_q8_bf16_request = strix::envcfg::parse_flag(bf16, false, strix::EnvFlagMatch::exact);
    options.capability_prompt_q8_bf16_epoch_request =
        strix::envcfg::flag("STRIX_PREFILL_Q8_BF16_EPOCH", false, strix::EnvFlagMatch::exact);
    if (const char* down = strix::envcfg::text("STRIX_PREFILL_HC_DOWN_I8"); down && *down)
        options.capability_prompt_hc_down_i8_request = strix::envcfg::parse_flag(down, false, strix::EnvFlagMatch::exact);
    if (const char* fold = strix::envcfg::text("STRIX_PREFILL_HC_INJECT_NORM"); fold && *fold)
        options.capability_prompt_hc_inject_norm_request = strix::envcfg::parse_flag(fold, false, strix::EnvFlagMatch::exact);
    options.capability_prompt_hc_next_inject_request =
        strix::envcfg::flag("STRIX_PREFILL_HC_NEXT_INJECT", false, strix::EnvFlagMatch::exact);
    // STRIX_PREFILL_MOE_KQUANT_BF16 names the same compact BF16 slot dots (one lever, two spellings).
    options.prompt_moe_wmma_bf16_request =
        strix::envcfg::flag("STRIX_QWEN_PROMPT_MOE_WMMA_BF16", false, strix::EnvFlagMatch::exact) ||
        strix::envcfg::flag("STRIX_PREFILL_MOE_KQUANT_BF16", false, strix::EnvFlagMatch::exact);
    options.capability_prompt_tail_mask32_request =
        strix::envcfg::flag("STRIX_PREFILL_TAIL_MASK32", false, strix::EnvFlagMatch::exact);
    options.capability_prompt_router_wmma_request =
        strix::envcfg::flag("STRIX_QPF2K_ROUTER_WMMA", false, strix::EnvFlagMatch::exact);
    {   // Spellings that turn on a pending bit-changing row without naming it pass that row's shared explicit admission
        // (EXACT refuses; FAST/TURBO need --allow-pending unless the row's cell admits it): the BF16 code schedule
        // switches (moe_bf16_code), the Q8 BF16 epoch (q8_bf16), the HC next-layer inject that implies the Q8 x A8 HC
        // down (hc_down_i8) and the compact BF16 slot dots in either spelling (moe_wmma_bf16).
        namespace qp = strix::qwen::profile;
        const char* pending = strix::envcfg::lookup_unrecorded("STRIX_QWEN_PROFILE_ALLOW_PENDING");
        const bool allow = options.product_profile_inputs.allow_pending || (pending && std::string_view(pending) == "1");
        const auto tier = admission_tier(options);
        if (options.prompt_moe_bf16_code_schedule_request && options.prompt_moe_bf16_code_request != false)
            qp::require_explicit_admission(tier, "moe_bf16_code", "1", allow, options.product_profile_inputs);
        if (options.capability_prompt_q8_bf16_epoch_request && options.capability_prompt_q8_bf16_request != false)
            qp::require_explicit_admission(tier, "q8_bf16", "1", allow, options.product_profile_inputs);
        if (options.capability_prompt_hc_next_inject_request && options.capability_prompt_hc_down_i8_request != false)
            qp::require_explicit_admission(tier, "hc_down_i8", "1", allow, options.product_profile_inputs);
        if (options.prompt_moe_wmma_bf16_request)
            qp::require_explicit_admission(tier, "moe_wmma_bf16", "1", allow, options.product_profile_inputs);
    }
    // EXACT stays exact by construction: the explicit A8 set under --profile exact/quality is refused here, once.
    qwen_lever::check_switch_tier(options.lever_capability, lever_tier(options.product_profile.profile));
    options.virtual_kv = session::parse_virtual_kv_options({}, virtual_kv);
    return options;
}

}  // inline namespace STRIX_DECODE_CLI_BUILD
}  // namespace strix::decode_cli
