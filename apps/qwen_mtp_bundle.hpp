#pragma once
#include "qwen_yarn_memory.hpp"
#include "strix/qwen35/mtp/mtp_bundle_defaults.hpp"
#include "strix/env_flags.hpp"
#include "strix/gguf_reader.hpp"
#include "strix/qwen35/mtp/mtp_draft_profiles.hpp"
#include "strix/spec/draft/drafter_discovery.hpp"
#include "strix/spec/mtp/hip_mtp_draft_head.hpp"
#include "strix/spec/mtp/mtp_depth_policy.hpp"
#include "strix/model_content_hash.hpp"
#include "strix/prefill_identity.hpp"
#include "strix/qpf2k_defaults.hpp"
#include "strix/ple_discard_safety.hpp"
#include "strix/registered_backing_lifetime.hpp"
#include <map>
#include <optional>
#include "strix/serve/json.hpp"
#include <atomic>
#include <cstdio>
#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <iterator>
#include <string>
#include <utility>
#include <vector>
#if defined(__linux__)
#include <unistd.h>
#endif

namespace strix::decode_cli {
// Only a failed bundle setup retry may bypass bundle discovery.
inline thread_local bool yarn_bundle_serial_retry = false;
class YarnBundleCalibrationFailure : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};
// Keep golden-generation classification shared with the host failure-path tests.
template<class Work> void with_mtp_bundle_golden_errors(Work&& work) {
    try { std::forward<Work>(work)(); }
    catch (const YarnMemoryPressure&) { throw; }
    catch (const ple_reclaim::DiscardSafetyError&) { throw; }
    catch (const RegisteredPageLockError&) { throw; }
    catch (const std::exception& error) {
        throw YarnBundleCalibrationFailure(error.what());
    }
}
class YarnBundleSerialRetry {
public:
    YarnBundleSerialRetry() : previous_(yarn_bundle_serial_retry) {yarn_bundle_serial_retry=true;}
    ~YarnBundleSerialRetry() {yarn_bundle_serial_retry=previous_;}
    YarnBundleSerialRetry(const YarnBundleSerialRetry&)=delete;
    YarnBundleSerialRetry& operator=(const YarnBundleSerialRetry&)=delete;
private:
    bool previous_;
};
inline int retry_mtp_bundle_serial(const std::exception& error,const std::function<int()>& run) {
    std::cerr << "MTP bundle setup unavailable; using serial decode: " << error.what() << '\n';
    YarnBundleSerialRetry retry;
    return run();
}
// Lives across the entry function's unwind so provisional owners are gone before
// retry. Restore resolver-installed settings as well as their provenance.
class MtpBundleSetupRetry {
public:
    bool selected=false;
    bool target_mutated=false;
    MtpBundleSetupRetry() {
#if defined(__linux__)
        for (auto entry=::environ; entry && *entry; ++entry) {
#elif defined(_WIN32)
        for (auto entry=_environ; entry && *entry; ++entry) {
#endif
#if defined(__linux__) || defined(_WIN32)
            const std::string text=*entry;
            if (text.starts_with("STRIX_")) {
                const auto equal=text.find('=');
                if(equal!=std::string::npos) environment_.emplace(text.substr(0,equal),text.substr(equal+1U));
            }
        }
#endif
    }
    void restore() const {
        // Collect names before erasing: setenv/unsetenv can invalidate environ.
        std::vector<std::string> names;
#if defined(__linux__)
        for(auto entry=::environ;entry && *entry;++entry) {
#elif defined(_WIN32)
        for(auto entry=_environ;entry && *entry;++entry) {
#endif
#if defined(__linux__) || defined(_WIN32)
            const std::string text=*entry;
            if(text.starts_with("STRIX_")) names.push_back(text.substr(0,text.find('=')));
        }
#endif
        for(const auto& name:names) if(!environment_.contains(name)) set(name,{},true);
        for(const auto& [name,value]:environment_) set(name,value);
        qpf2k::baseline=baseline_;qpf2k::defaulted_items=defaulted_;
        detail::prefill_identity_override()=prefill_identity_;
    }
private:
    static void set(const std::string& name,const std::string& value,bool erase=false) {
#ifdef _WIN32
        ::_putenv_s(name.c_str(),erase?"":value.c_str());
#else
        if(erase) ::unsetenv(name.c_str());
        else ::setenv(name.c_str(),value.c_str(),1);
#endif
    }
    std::map<std::string,std::string> environment_;
    bool baseline_=qpf2k::baseline;
    unsigned defaulted_=qpf2k::defaulted_items;
    detail::PrefillIdentityOverride prefill_identity_=detail::prefill_identity_override();
};
inline std::optional<int> retry_mtp_bundle_setup(const MtpBundleSetupRetry& state,
    const std::exception& error,const std::function<int()>& run) {
    // Safety refusals remain fatal through the entry function's generic catch.
    if(dynamic_cast<const ple_reclaim::DiscardSafetyError*>(&error) ||
       dynamic_cast<const RegisteredPageLockError*>(&error)) return {};
    if(!state.selected || state.target_mutated || yarn_bundle_serial_retry) return {};
    state.restore();
    return retry_mtp_bundle_serial(error,run);
}
struct MtpBundleArguments {
    std::string path;
    std::vector<std::string> argv;
};
// True when every entry of a --mtp-draft-vocab list is an id range (HipMtpDraftHead::read_token_file).
inline bool mtp_draft_vocabulary_ranges_only(std::string_view list) {
    if (list.empty()) return false;
    for (std::size_t begin=0;begin<=list.size();) {
        const auto end=std::min(list.find(',',begin),list.size());
        if (!HipMtpDraftHead::is_vocabulary_range(list.substr(begin,end-begin))) return false;
        begin=end+1U;
    }
    return true;
}
inline MtpBundleArguments read_mtp_bundle(const std::filesystem::path& path) {
    std::ifstream input(path, std::ios::binary);
    if (!input) throw std::invalid_argument("cannot read MTP bundle");
    std::string text;
    for (char c; input.get(c);) {
        if (text.size() >= 65536U) throw std::invalid_argument("MTP bundle exceeds 64 KiB");
        text += c;
    }
    const auto json = serve::parse_json_unique(text);
    if (!json.is_object() || json.size()!=2U || !json.find("version") ||
        json.find("version")->as_int()!=1 || !json.find("options"))
        throw std::invalid_argument("MTP bundle requires version 1 and options");
    MtpBundleArguments result{path.string(), {"--mtp"}};
    const auto& options=json.find("options")->as_object();
    static constexpr std::string_view required[]{
        "--mtp-sidecar",
        "--mtp-sidecar-logical-name",
        "--mtp-sidecar-sha256",
        "--mtp-target-sha256",
        "--mtp-target-content",
        "--mtp-source-repository",
        "--mtp-source-revision",
        "--mtp-source-path",
        "--mtp-converter-sha256",
        "--mtp-norm-converter-sha256",
        "--mtp-converter-revision",
        "--mtp-conversion",
        "--mtp-normalized-rounding",
        "--mtp-projection-rounding",
        "--mtp-sidecar-residency",
        "--mtp-sidecar-bytes",
        "--mtp-header-bytes",
        "--mtp-sidecar-retained-bytes",
        "--mtp-sidecar-setup-bytes",
        "--mtp-golden-max-bytes",
        "--mtp-replay-host-bytes",
        "--mtp-runtime-bytes",
        "--mtp-target-capture-bytes",
        "--mtp-policy-id",
        "--mtp-max-hidden-error",
        "--mtp-max-logit-error",
        "--mtp-spec-min-p",
        "--mtp-draft-chain",
        "--mtp-draft-vocab",
        "--mtp-draft-context-vocab",
        "--mtp-draft-q4",
        "--mtp-candidate-depth",
        "--mtp-target-window-rows",
        "--mtp-target-window-rows-set",
        "--mtp-window-prefix",
        "--mtp-window-hyper-mix",
        "--mtp-window-qsa-rows",
        "--mtp-window-expert-union",
        "--mtp-window-expert-union-bytes",
        "--mtp-window-arena-bytes",
        "--mtp-window-capture-bytes",
        "--mtp-window-checkpoint-bytes",
        "--mtp-window-total-bytes",
        "--mtp-window-history-intervals",
    };
    // Optional keys keep the explicit flag's default when absent.
    static constexpr std::string_view optional[]{"--mtp-calibration-rows"};
    std::size_t present_optional=0;
    for (auto key:optional) present_optional+=json.find("options")->find(key)?1U:0U;
    if (options.size()!=std::size(required)+present_optional) throw std::invalid_argument("incomplete MTP bundle options");
    for (auto key:required) if (!json.find("options")->find(key))
        throw std::invalid_argument("missing MTP bundle option: "+std::string(key));
    for (const auto& [key,value]:options) {
        if (!key.starts_with("--mtp-") || key=="--mtp-bundle" ||
            (key.starts_with("--mtp-golden") && key!="--mtp-golden-max-bytes") ||
            key=="--mtp-metadata-only" || key=="--mtp-draft-profile")
            throw std::invalid_argument("unsupported MTP bundle option: "+key);
        result.argv.push_back(key);
        if (value.is_bool()) {
            if (!value.as_bool()) throw std::invalid_argument("bundle switches must be true");
            continue;
        }
        std::string v=value.is_string()?value.as_string():value.number_source();
        if (key=="--mtp-draft-vocab" && mtp_draft_vocabulary_ranges_only(v)) {
            // Id ranges ("prefix:N,controls:A-B") name no asset: kept verbatim.
        } else if (key=="--mtp-sidecar" || key=="--mtp-draft-vocab") {
            // The draft vocabulary may name a directory for per-prompt selection ("auto:DIR"), as the explicit flag does.
            const bool automatic=key=="--mtp-draft-vocab" && v.starts_with("auto:");
            const std::filesystem::path relative(automatic?v.substr(5):v);
            if (relative.empty() || relative.is_absolute() || v.find(',')!=std::string::npos ||
                (!automatic && v.starts_with("auto:")))
                throw std::invalid_argument("bundle assets require one relative file or auto:directory");
            v=(automatic?"auto:":"")+(path.parent_path()/relative).lexically_normal().string();
        }
        result.argv.push_back(std::move(v));
    }
    return result;
}
// The bundle of a registry drafter found beside the model (no MODEL.gguf.mtp-bundle.json): the draft's identity,
// provenance and min-p come from the profile registry, the budgets from the production defaults, the target's pins
// from the caller. Option order and values equal the shipped recipe's for the same draft; a host test compares them.
// `vocabulary_dir` empty: no draft vocabulary subset (the 4096-row context vocabulary still serves the Q4 head).
struct MtpProfileBundleInputs {
    std::filesystem::path sidecar;
    std::string target_sha256, target_content;
    std::filesystem::path vocabulary_dir;
    // Batched HTTP serving (--http-serve not known to be the single runner, http_route_known_single): keep the 2/4/8-row
    // window set of the batched route (bundle_draft_depth). The single-request route takes the CLI's depth.
    bool served = false;
};
// STRIX_MTP_PROFILE_DRAFT_DEPTH=1..7 replaces the target's default draft depth, =adaptive keeps the production depth
// and the shared 2/4/8-row window set (HTTP cohorts); a fixed STRIX_MTP_DEPTH_POLICY=fixed:N also replaces it.
inline std::uint32_t profile_mtp_bundle_draft_depth(const MtpDraftProfile& profile, bool served) {
    constexpr auto control = "STRIX_MTP_PROFILE_DRAFT_DEPTH";
    const char* requested = strix::envcfg::text(control);
    const bool adaptive = requested && std::string_view(requested) == "adaptive";
    const auto depth_override = adaptive ? 0U : strix::envcfg::number<std::uint32_t>(control, 0U, 1U, 7U);
    return spec::bundle_draft_depth(profile.target.default_draft_depth, adaptive, depth_override,
                                    spec::configured_mtp_depth_policy(), served);
}
inline MtpBundleArguments profile_mtp_bundle_arguments(const MtpDraftProfile& profile, const MtpProfileBundleInputs& in) {
    MtpBundleArguments result{in.sidecar.string(), {"--mtp"}};
    const auto put=[&](std::string_view key,std::string value){
        result.argv.emplace_back(key);
        if (value!="true") result.argv.push_back(std::move(value));
    };
    char min_p[32];
    // STRIX_MTP_PROFILE_MIN_P=P in [0, 1] replaces the profile's HIP min-p (A/B switch of the threshold; 0 = no
    // confidence cut: every drafted row is verified, a fixed depth drafts all its rows). Drafts are verified by the
    // target: it changes acceptance and draft cost, never the emitted tokens. The value enters the bundle identity.
    const float profile_min_p=strix::envcfg::number<float>("STRIX_MTP_PROFILE_MIN_P",
        mtp_draft_backend_min_probability(&profile,MtpDraftBackend::hip),0.0F,1.0F);
    std::snprintf(min_p,sizeof min_p,"%.6g",static_cast<double>(profile_min_p));
    put("--mtp-sidecar",in.sidecar.string());
    put("--mtp-sidecar-logical-name",std::string(profile.logical_name));
    put("--mtp-sidecar-sha256",std::string(profile.sidecar_sha256));
    put("--mtp-target-sha256",in.target_sha256);
    put("--mtp-target-content",in.target_content);
    put("--mtp-source-repository",std::string(profile.repository));
    put("--mtp-source-revision",std::string(profile.revision));
    put("--mtp-source-path",std::string(profile.source_path));
    put("--mtp-converter-sha256",std::string(profile.converter_sha256));
    put("--mtp-norm-converter-sha256",std::string(profile.norm_converter_sha256));
    put("--mtp-converter-revision",std::string(profile.converter_revision));
    put("--mtp-sidecar-bytes",std::to_string(profile.sidecar_bytes));
    put("--mtp-spec-min-p",min_p);
    // A shipped draft-vocab directory wins over the target's static prefix vocabulary.
    // STRIX_MTP_PROFILE_DRAFT_VOCAB=0 (alias STRIX_MTP_PROFILE_PREFIX_VOCAB=0) keeps the full draft vocabulary (A/B switch).
    const auto prefix_vocabulary=in.vocabulary_dir.empty() &&
        strix::envcfg::flag("STRIX_MTP_PROFILE_DRAFT_VOCAB",true) && strix::envcfg::flag("STRIX_MTP_PROFILE_PREFIX_VOCAB",true)
        ?mtp_draft_prefix_vocabulary_spec(profile.target):std::string{};
    // STRIX_MTP_PROFILE_DRAFT_Q4: the static prefix subset is gathered once as Q4_0 rows (draft_gather_rows_q4) instead
    // of reading the target's Q8_0 head rows every draft step (Qwen4: 98337 rows, 214 MB -> 113 MB per step). Drafts
    // are verified by the target: acceptance may change, emitted ids do not. Default ON on every route (one rule for the
    // CLI, the single HTTP runner and the served cohort): measured on the single request (Qwen4 Q4_K FAST C1, ABBA, ids
    // equal: code -3.2 %, prose -5.0 % generation time); the cohort draft batch reads the shared prefix rows once for
    // every member in both forms (draft_q4_head_shared / launch_hip_q8_head_rows_shared), so the per-step byte saving is
    // the same and each slot's compact copy shrinks 34 -> 18 bytes per 32 weights. =0 restores the Q8_0 rows.
    const bool prefix_q4 = !prefix_vocabulary.empty() && strix::envcfg::flag("STRIX_MTP_PROFILE_DRAFT_Q4", true);
    const std::uint32_t depth = profile_mtp_bundle_draft_depth(profile, in.served);
    for (const auto& [key,value]:mtp_production_bundle_options) {
        // A target without the batched verify window verifies row by row: no window options.
        if (!profile.target.batched_verify && (key.starts_with("--mtp-target-window") || key.starts_with("--mtp-window")))
            continue;
        if (!profile.target.window_expert_union && key.starts_with("--mtp-window-expert-union")) continue;
        if (!profile.target.context_draft_vocab && in.vocabulary_dir.empty() &&
            ((key=="--mtp-draft-context-vocab" && prefix_vocabulary.empty()) || (key=="--mtp-draft-q4" && !prefix_q4))) continue;
        if (depth != 0U) {
            // depth d verifies in the smallest 2/4/8-row window holding d+1 rows, drafted full (1, 3 or 7)
            const auto rows = spec::fixed_depth_window_rows(depth);
            if (key=="--mtp-candidate-depth") {put(key,std::to_string(spec::fixed_depth_admitted(depth)));continue;}
            if (key=="--mtp-target-window-rows" || key=="--mtp-target-window-rows-set") {put(key,std::to_string(rows));continue;}
        }
        if (key=="--mtp-draft-vocab") {
            if (!in.vocabulary_dir.empty()) put(key,"auto:"+in.vocabulary_dir.string());
            else if (!prefix_vocabulary.empty()) put(key,prefix_vocabulary);
            continue;
        }
        put(key,std::string(value));
    }
    return result;
}
inline void verify_mtp_bundle_sidecar(const std::string& path, const std::string& sha, std::uint64_t bytes) {
    auto expected=sha;
    for (auto& c:expected) if (c>='A' && c<='F') c=static_cast<char>(c-'A'+'a');
    if (std::filesystem::file_size(path)!=bytes ||
        model_content_identity_hex(sha256_file_content(path,FileHashPolicy::cached))!=expected)
        throw std::invalid_argument("MTP bundle sidecar size/SHA256 mismatch");
}
inline std::filesystem::path mtp_golden_cache_dir() {
    if (const char* xdg=strix::envcfg::lookup_unrecorded("XDG_CACHE_HOME"); xdg && *xdg)
        return std::filesystem::path(xdg)/"strix-engine/goldens";
    if (const char* home=strix::envcfg::lookup_unrecorded("HOME"); home && *home)
        return std::filesystem::path(home)/".cache/strix-engine/goldens";
    throw std::runtime_error("no golden cache home");
}
// Dump hooks are also used by CPU tests. Publication is always in the cache,
// even when the bundle directory is writable. No partial file is a cache hit.
inline std::filesystem::path ensure_mtp_bundle_golden(const std::filesystem::path& bundle,
    const std::string& identity, const std::function<void(const std::filesystem::path&)>& dump,
    const std::function<std::filesystem::path()>& cache_dir=mtp_golden_cache_dir) {
    const auto shipped=bundle.parent_path()/"goldens"/(identity+".golden");
    if (std::filesystem::is_regular_file(shipped)) return shipped;
    const auto dir=cache_dir(), final=dir/(identity+".golden");
    if (std::filesystem::is_regular_file(final)) return final;
    std::filesystem::create_directories(dir);
    static std::atomic<std::uint64_t> sequence{0};
    const auto temp=std::filesystem::path(final.string()+".tmp-"+
        std::to_string(std::chrono::high_resolution_clock::now().time_since_epoch().count())+"-"+
        std::to_string(sequence.fetch_add(1)));
    try {
        dump(temp);
        std::filesystem::rename(temp,final);
    } catch (...) {
        std::error_code ignored;
        std::filesystem::remove(temp,ignored);
        throw;
    }
    std::cerr << "MTP calibration cached: " << final.string() << '\n';
    return final;
}
} // namespace strix::decode_cli
