// Host tests of the [multi_device] model data and its one resolver (strix/profile/multi_device.hpp):
// defaults equal today's single-device behaviour, regime selection, tier rules for the wire, explicit placement,
// legacy environment reports, and the registered model descriptions.
#include "fixtures/halo_topology.hpp"
#include "strix/model_registry.hpp"
#include "strix/pair/chain_topology.hpp"
#include "strix/pair/link_flags.hpp"
#include "strix/pair/placement_inputs.hpp"
#include "strix/pair/partition_spec.hpp"
#include "strix/profile/model_preset.hpp"
#include "strix/profile/multi_device.hpp"

#include <array>
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <functional>
#include <iostream>
#include <map>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>

namespace {
namespace md = strix::profile::multi_device;
using strix::profile::Name;

int failures = 0;
void require(bool ok, const std::string& what) {
    if (!ok) {
        std::cerr << "FAIL: " << what << "\n";
        ++failures;
    }
}

void refuses(const std::function<void()>& f, const std::string& needle) {
    try {
        f();
        require(false, "expected refusal containing '" + needle + "'");
    } catch (const std::invalid_argument& e) {
        require(std::string(e.what()).find(needle) != std::string::npos,
                "refusal '" + std::string(e.what()) + "' should contain '" + needle + "'");
    }
}

md::Policy policy(const std::string& text) { return md::parse_policy(strix::model_description::parse(text)); }

md::Query query(Name tier, std::uint32_t devices, md::Phase phase = md::Phase::request,
                std::optional<std::uint64_t> rows = {}, std::uint64_t ready = 1) {
    md::Query q;
    q.tier = tier;
    q.devices = devices;
    q.phase = phase;
    q.prompt_rows = rows;
    q.ready_requests = ready;
    return q;
}

const char* kFull = R"(
[multi_device]
version = 1
default = "replica"
fallback = "single"
order = ["short_concurrent", "long_prefill", "long_prefill_fp8", "parked"]

[multi_device.forms.replica]
ranks = 2
objective = "throughput"

[multi_device.forms.layers]
ranks = 2
axis = "visit"
cut = "auto"
components = ["trunk"]
window_rows = 2048
state = "relay-if-needed"

[multi_device.forms.tensor]
ranks = 2
components = ["attention", "ffn", "moe", "head"]
expert_partition = "intermediate"
expert_shares = [0.5, 0.5]
wire = "bf16-exact"
rows_per_message = "auto"
draft_placement = "leader"
draft_rank = 0

[multi_device.regimes.short_concurrent]
max_prompt_rows = 4095
min_ready_requests = 2
prefer = ["replica", "single"]

[multi_device.regimes.long_prefill]
phase = "prefill"
min_prompt_rows = 4096
prefer = ["layers", "single"]

[multi_device.regimes.long_prefill_fp8]
phase = "prefill"
min_prompt_rows = 16384
min_tier = "fast"
prefer = ["tensor"]
wire = "fp8-e4m3-g64-v1"
lever = "pair-wire-fp8@1"

[multi_device.regimes.parked]
phase = "decode"
prefer = ["tensor"]
enabled = false
)";

void defaults_are_single() {
    const auto absent = policy("name = 'x'\n");
    require(absent.version == 0 && absent.forms.size() == 1, "absent section declares only single");
    for (Name tier : {Name::standard, Name::fast, Name::turbo})
        for (std::uint32_t devices : {1U, 2U, 8U}) {
            const auto d = md::select(absent, query(tier, devices, md::Phase::prefill, 100000, 16));
            require(d.form == md::Form::single && d.ranks == 1 && d.wire == "reference" && d.rule == "absent",
                    "a model without [multi_device] always resolves single");
        }
    refuses([&] { (void)md::select(absent, [] { md::Query q; q.placement = md::Form::replica; q.devices = 2; return q; }()); },
            "replica is not declared");
}

void regimes() {
    const auto p = policy(kFull);
    require(p.regimes.size() == 4 && p.regimes[0].name == "short_concurrent", "regimes follow `order`");
    // One device: the replica default cannot run -> fallback single (today's behaviour on one node).
    auto d = md::select(p, query(Name::standard, 1));
    require(d.form == md::Form::single && d.rule == "fallback" && d.reason.find("needs 2 devices") != std::string::npos,
            "one device falls back to single with the reason");
    // Two devices, one request of unknown length: no regime matches -> default replica over every device.
    d = md::select(p, query(Name::standard, 2));
    require(d.form == md::Form::replica && d.ranks == 2 && d.rule == "default", "two devices default to replicas");
    d = md::select(p, query(Name::standard, 3));
    require(d.form == md::Form::replica && d.ranks == 3, "replicas use every device");
    // Short prompts with concurrency -> replicas through the regime.
    d = md::select(p, query(Name::standard, 2, md::Phase::request, 512, 4));
    require(d.form == md::Form::replica && d.rule == "regime:short_concurrent", "short concurrent -> replica");
    // Long prefill -> staged split, EXACT keeps the reference wire.
    d = md::select(p, query(Name::standard, 2, md::Phase::prefill, 8192));
    require(d.form == md::Form::layers && d.rule == "regime:long_prefill" && d.wire == "reference",
            "long prefill -> layers with the reference wire");
    // A request-phase query never matches a prefill regime.
    d = md::select(p, query(Name::standard, 2, md::Phase::request, 8192));
    require(d.form == md::Form::replica && d.rule == "default", "phase gates a regime");
    // Very long prefill: EXACT skips the FP8 regime (min_tier) and takes long_prefill; FAST takes the FP8 wire.
    d = md::select(p, query(Name::standard, 2, md::Phase::prefill, 32768));
    require(d.form == md::Form::layers && d.rule == "regime:long_prefill", "EXACT never takes the FP8 regime");
    // Order: long_prefill precedes long_prefill_fp8, so FAST also matches long_prefill first.
    d = md::select(p, query(Name::fast, 2, md::Phase::prefill, 32768));
    require(d.rule == "regime:long_prefill", "regimes are evaluated in declared order");
    // Disabled regimes are data only.
    d = md::select(p, query(Name::turbo, 2, md::Phase::decode));
    require(d.form == md::Form::replica && d.rule == "default", "a disabled regime is never selected");
    // The JSON states form, wire, rule and the declared forms.
    const auto json = d.json(p, query(Name::turbo, 2, md::Phase::decode)).dump();
    require(json.find("\"form\":\"replica\"") != std::string::npos && json.find("\"declared\":[") != std::string::npos,
            "effective JSON states the form and the declared forms: " + json);
}

void context_bands() {
    const auto p = policy(R"(
[multi_device]
version = 1
[multi_device.forms.hybrid_ep_tp]
ranks = 2
components = ["attention", "moe"]
expert_partition = "expert_ids"
[multi_device.regimes.long_decode]
phase = "decode"
min_context_tokens = 8192
max_context_tokens = 32768
prefer = ["hybrid_ep_tp"]
)");
    auto q = query(Name::standard, 2, md::Phase::decode, 100);
    for (const auto ctx : {0U, 8191U, 32769U}) {
        q.execution.context = ctx;
        require(md::select(p, q).form == md::Form::single, "unknown/out-of-band context skips the regime");
    }
    for (const auto ctx : {8192U, 32768U}) {
        q.execution.context = ctx;
        const auto d = md::select(p, q);
        require(d.form == md::Form::hybrid_ep_tp && d.ranks == 2 && d.wire == "reference",
                "both limits admit the declared hybrid placement");
        refuses([&] { md::admit(d, md::Executor::engine); }, "not executed");
    }
}

void wire_tiers() {
    const auto p = policy(R"(
[multi_device]
version = 1
[multi_device.forms.tensor]
wire = "fp16"
[multi_device.regimes.long]
min_prompt_rows = 1024
min_tier = "fast"
prefer = ["tensor"]
)");
    auto d = md::select(p, query(Name::fast, 2, md::Phase::request, 2048));
    require(d.form == md::Form::tensor && d.wire == "fp16", "FAST takes a declared narrow wire");
    d = md::select(p, query(Name::standard, 2, md::Phase::request, 2048));
    require(d.form == md::Form::single, "EXACT never resolves a narrow wire");
    md::Query explicit_exact = query(Name::standard, 2);
    explicit_exact.placement = md::Form::tensor;
    refuses([&] { (void)md::select(p, explicit_exact); }, "changes bits and the tier is exact");
    md::Query explicit_fast = query(Name::fast, 2);
    explicit_fast.placement = md::Form::tensor;
    d = md::select(p, explicit_fast);
    require(d.form == md::Form::tensor && d.rule == "explicit", "explicit placement wins when it can run");
    explicit_fast.devices = 1;
    refuses([&] { (void)md::select(p, explicit_fast); }, "needs 2 devices, 1 available");
}

void validation() {
    refuses([] { (void)policy("[multi_device]\ndefault = 'single'\n"); }, "version = 1");
    refuses([] { (void)policy("[multi_device]\nversion = 1\nplace = 1\n"); }, "unknown key multi_device.place");
    refuses([] { (void)policy("[multi_device]\nversion = 1\ndefault = 'replica'\n"); }, "undeclared form");
    refuses([] { (void)policy("[multi_device]\nversion = 1\n[multi_device.forms.replica]\nwire = 'fp16'\n"); },
            "unknown key multi_device.forms.replica.wire");
    refuses([] { (void)policy("[multi_device]\nversion = 1\n[multi_device.forms.replica]\n"
                              "[multi_device]\n"); }, "");
    refuses([] { (void)policy("[multi_device]\nversion = 1\nfallback = 'replica'\n[multi_device.forms.replica]\n"); },
            "fallback must be");
    refuses([] { (void)policy("[multi_device]\nversion = 1\n[multi_device.forms.tensor]\ndraft_rank = 2\n"); },
            "draft_rank");
    refuses([] { (void)policy("[multi_device]\nversion = 1\n[multi_device.forms.speculation]\n"); },
            "leader or split");
    refuses([] { (void)policy("[multi_device]\nversion = 1\n[multi_device.forms.tensor]\nwire = 'int4'\n"); },
            "must be one of");
    refuses([] { (void)policy("[multi_device]\nversion = 1\n[multi_device.regimes.a]\nprefer = ['replica']\n"
                              "wire = 'fp8-e4m3-g64-v1'\n"); }, "needs min_tier");
    refuses([] { (void)policy("[multi_device]\nversion = 1\n[multi_device.regimes.a]\nprefer = ['x']\n"); },
            "unknown form");
    refuses([] { (void)policy("[multi_device]\nversion = 1\n[multi_device.regimes.a]\nprefer = ['single']\n"
                              "[multi_device.regimes.b]\nprefer = ['single']\n"); }, "order must list every regime");
    // Review r9 M2: a repeated name no longer stands in for a missing regime, and a short order is refused.
    refuses([] { (void)policy("[multi_device]\nversion = 1\norder = ['a', 'a']\n[multi_device.regimes.a]\n"
                              "prefer = ['single']\n[multi_device.regimes.b]\nprefer = ['single']\n"); },
            "repeats");
    refuses([] { (void)policy("[multi_device]\nversion = 1\norder = ['a']\n[multi_device.regimes.a]\n"
                              "prefer = ['single']\n[multi_device.regimes.b]\nprefer = ['single']\n"); },
            "order must list every regime");
    refuses([] { (void)policy("[multi_device]\nversion = 1\norder = ['a', 'a']\n[multi_device.regimes.a]\n"
                              "prefer = ['single']\n"); }, "repeats");
    refuses([] { (void)policy("[multi_device]\nversion = 1\n[multi_device.regimes.a]\nprefer = ['single']\n"
                              "min_prompt_rows = 9\nmax_prompt_rows = 8\n"); }, "min_prompt_rows > max_prompt_rows");
    refuses([] { (void)policy("[multi_device]\nversion = 1\n[multi_device.forms.tensor]\nexpert_shares = [0.7, 0.7]\n"); },
            "sum to 1");
    // A regime names only declared forms, enabled or parked: enabling it can never resolve a missing form to single.
    refuses([] { (void)policy("[multi_device]\nversion = 1\n[multi_device.regimes.a]\nprefer = ['layers', 'single']\n"); },
            "prefer names 'layers', which the model does not declare");
    refuses([] { (void)policy("[multi_device]\nversion = 1\n[multi_device.regimes.a]\nprefer = ['layers']\n"
                              "enabled = false\n"); }, "does not declare");
    // A regime wire binds to forms that carry one; with prefer = ['single'] it would be reported as reference.
    refuses([] { (void)policy("[multi_device]\nversion = 1\n[multi_device.regimes.a]\nprefer = ['single']\n"
                              "wire = 'fp16'\nmin_tier = 'fast'\n"); }, "cannot apply to 'single'");
    refuses([] { (void)policy("[multi_device]\nversion = 1\n[multi_device.forms.tensor]\nranks = 2\n"
                              "[multi_device.regimes.a]\nprefer = ['tensor', 'single']\nwire = 'fp16'\n"
                              "min_tier = 'fast'\n"); }, "cannot apply to 'single'");
    // A preferred form whose own wire changes bits needs a FAST / TURBO regime.
    refuses([] { (void)policy("[multi_device]\nversion = 1\n[multi_device.forms.tensor]\nranks = 2\nwire = 'fp16'\n"
                              "[multi_device.regimes.a]\nprefer = ['tensor']\n"); }, "whose wire 'fp16' changes bits");
    const auto bound = policy("[multi_device]\nversion = 1\n[multi_device.forms.tensor]\nranks = 2\n"
                              "[multi_device.regimes.a]\nprefer = ['tensor']\nwire = 'fp16'\nmin_tier = 'fast'\n");
    require(bound.regimes.size() == 1 && bound.regimes[0].wire == "fp16", "a wire bound to a tensor regime parses");
}

void legacy_environment(const std::filesystem::path& root) {
    const std::map<std::string, std::string> env{{"STRIX_QWEN_PF_PIPE_CUT", "20"}, {"STRIX_HY4_TP_DRAFT", "both"},
                                                 {"STRIX_HY4_TP_JOIN_BF16", "1"}, {"STRIX_UNRELATED", "1"},
                                                 {"STRIX_G4_PAIR", ""}};
    const strix::profile::Lookup lookup = [&](const char* key) -> const char* {
        const auto it = env.find(key);
        return it == env.end() ? nullptr : it->second.c_str();
    };
    // The inventory is the selected model's own data ([multi_device.legacy_env]): a model that declares none reports none.
    const char* inventory =
        "name = 'x'\n[multi_device.legacy_env]\nSTRIX_QWEN_PF_PIPE_CUT = 'forms.layers.cut'\n"
        "STRIX_HY4_TP_DRAFT = 'forms.tensor.draft_placement'\nSTRIX_G4_PAIR = 'forms.layers'\n";
    const auto found = md::legacy_overrides(policy(inventory), lookup);
    require(found.size() == 2, "set legacy switches are reported, empty and unrelated ones are not");
    bool cut = false, draft = false;
    for (const auto& o : found) {
        cut |= o.env == "STRIX_QWEN_PF_PIPE_CUT" && o.value == "20" && o.key == "multi_device.forms.layers.cut";
        draft |= o.env == "STRIX_HY4_TP_DRAFT" && o.key == "multi_device.forms.tensor.draft_placement";
    }
    require(cut && draft, "legacy switches map to their [multi_device] keys");
    require(md::legacy_overrides(policy("name = 'x'\n"), lookup).empty(), "a model with no inventory reports none");
    // An inventory-only section declares no placement policy: the model still resolves like one without [multi_device].
    require(policy(inventory).version == 0 &&
            md::select(policy(inventory), query(Name::standard, 2)).rule == "absent", "inventory alone is not a placement policy");
    refuses([] { (void)policy("[multi_device.legacy_env]\nOTHER = 'forms.layers'\n"); }, "must map a STRIX_* switch");
    // Reports never change the decision: engines still read their switches.
    const auto described = strix::model_description::parse(inventory);
    const auto d = md::resolve(described, query(Name::standard, 1), lookup);
    require(d.form == md::Form::single && d.legacy.size() == 2, "legacy reports ride on the decision");
    const auto json = d.json(policy(inventory), query(Name::standard, 1)).dump();
    require(json.find("\"legacy_env\":[{") != std::string::npos, "effective JSON lists legacy switches");
    // No resolver reads the planned keys yet: the report names the env and its reader, never a key or a deprecation.
    require(json.find("\"read_by\":\"engine\"") != std::string::npos && json.find("deprecated") == std::string::npos &&
            json.find("multi_device.forms") == std::string::npos, "legacy report names no unread key");
    // Regression (review r5): another family's switch never appears in this model's report.
    const auto qwen = strix::model_description::load((root / "models/qwen3.8-27b.toml").string());
    const auto hy4 = strix::model_description::load((root / "models/hy4-flash.toml").string());
    require(md::resolve(qwen, query(Name::standard, 1), lookup).legacy.empty(),
            "a Hy4 switch is not engine-read for the Qwen model");
    const auto own = md::resolve(hy4, query(Name::standard, 1), lookup).legacy;
    require(own.size() == 2, "the Hy4 model lists its own two set switches");
    const strix::profile::Lookup qwen_env = [](const char* key) -> const char* {
        return std::string_view(key) == "STRIX_TP_F16_GATHER" ? "1" : nullptr;
    };
    require(md::resolve(qwen, query(Name::standard, 1), qwen_env).legacy.size() == 1 &&
            md::resolve(hy4, query(Name::standard, 1), qwen_env).legacy.empty(), "each model lists only its own switches");
}

// Regression (review r5): the form's declared wire never contradicts the regime's effective wire in the report.
std::string word(const strix::serve::Json* value) { return value ? value->as_string() : "<absent>"; }

void prefill_decode_placement() {
    const auto description = strix::model_description::parse(R"(
[multi_device]
version = 1
order = ["mixed", "concurrent"]
[multi_device.forms.prefill_decode]
ranks = 2
wire = "reference"
[multi_device.forms.replica]
ranks = 2
[multi_device.regimes.mixed]
phase = "prefill"
min_prompt_rows = 32768
min_ready_requests = 2
prefer = ["prefill_decode"]
lever = "prefill-decode@1"
measured = true
[multi_device.regimes.concurrent]
min_ready_requests = 2
prefer = ["replica"]
)");
    const auto p = md::parse_policy(description);
    require(md::parse_form("prefill_decode") == md::Form::prefill_decode, "the shared explicit switch parses");
    auto q = query(Name::standard, 2, md::Phase::prefill, 32768, 3);
    md::BandReceipt receipt{"id", "model", "prefill-decode@1", "pair", "usb4", "whole", "device", 32768, 65536,
                            32768, 65536, 1, 128, 1.24, 1.50, 0.02};
    receipt.prefill_decode = md::PrefillDecodeBand{Name::standard, 1, 4, 19500.0, 20000.0, 0.90};
    q.execution = {"model", "pair", "usb4", "whole", "device", 40000, 128, &receipt};
    require(md::select(p, q).form == md::Form::replica, "an unbound executor keeps replica scheduling");
    q.placement = md::Form::prefill_decode;
    refuses([&] { (void)md::select(p, q); }, "bound producer");
    q.placement.reset();
    q.prefill_decode = md::PrefillDecodeAdmission{true, true, true, 2};
    const auto expected = md::resolve(description, q);
    require(expected.form == md::Form::prefill_decode && expected.ranks == 2 && expected.rule == "regime:mixed" &&
            expected.wire == "reference" && !expected.ladder_reference.empty(), "qualified candidate resolves on the reference wire");
    md::admit(expected, md::Executor::prefill_decode);
    refuses([&] { md::admit(expected, md::Executor::engine); }, "prefill/decode scheduler");
    const auto preset = strix::profile::resolve_model_preset(description, Name::standard, "hip", q);
    require(preset.placement.form == expected.form && preset.placement.ladder_reference == expected.ladder_reference &&
            word(expected.json(p, q).find("executed_by")) == "prefill_decode", "CLI/serve preset uses the same decision");

    const auto fallback = [&](md::Query other) {
        require(md::select(p, other).form == md::Form::replica, "outside the mixed receipt band keeps the replica policy");
    };
    auto other = q;
    other.execution.receipt = nullptr;
    fallback(other);
    other.placement = md::Form::prefill_decode;
    require(md::select(p, other).rule == "explicit", "the bound explicit experiment is independent of performance receipts");
    other.prefill_decode->decode_slot_reserved = false;
    refuses([&] { (void)md::select(p, other); }, "reserved decode slot");
    other = q;
    other.prompt_rows = 32767;
    fallback(other);
    other = q;
    other.prefill_decode->active_decodes = 0;
    fallback(other);
    other.prefill_decode->active_decodes = 5;
    fallback(other);
    other = q;
    other.prefill_decode->producer_available = false;
    fallback(other);
    other = q;
    other.tier = Name::fast;
    fallback(other);
    other = q;
    other.execution.link = "other";
    fallback(other);
    receipt.prefill_decode->p99_itl_ratio = 1.01;
    fallback(q);
    receipt.prefill_decode->p99_itl_ratio = 0.90;
    receipt.prefill_decode->p95_ttft_ms = 20001.0;
    fallback(q);

    refuses([] { (void)policy("[multi_device]\nversion = 1\n[multi_device.forms.prefill_decode]\nwire = 'bf16-exact'\n"); },
            "reference wire");
    refuses([] { (void)policy("[multi_device]\nversion = 1\ndefault = 'prefill_decode'\n[multi_device.forms.prefill_decode]\n"); },
            "measured regime or explicit placement");
}

void effective_wire_report() {
    const auto p = policy(R"(
[multi_device]
version = 1
[multi_device.forms.tensor]
wire = "fp16"
[multi_device.regimes.exact_long]
min_prompt_rows = 1024
wire = "reference"
prefer = ["tensor"]
)");
    const auto q = query(Name::standard, 2, md::Phase::request, 2048);
    const auto d = md::select(p, q);
    require(d.form == md::Form::tensor && d.wire == "reference", "an EXACT regime picks tensor on the reference wire");
    const auto json = d.json(p, q);
    const auto* settings = json.find("settings");
    require(settings && word(json.find("wire")) == "reference" && word(settings->find("wire")) == "reference",
            "settings.wire agrees with the effective wire");
    require(settings && word(settings->find("declared_wire")) == "fp16", "the form's declared wire stays visible, labelled");
    require(word(json.find("wire_status")) == "exact", "an exact wire is reported exact");
    const auto fast = policy(R"(
[multi_device]
version = 1
[multi_device.forms.tensor]
wire = "fp16"
[multi_device.regimes.long]
min_tier = "fast"
prefer = ["tensor"]
)");
    const auto fq = query(Name::fast, 2);
    const auto fj = md::select(fast, fq).json(fast, fq);
    require(word(fj.find("wire")) == "fp16" && word(fj.find("settings")->find("wire")) == "fp16" &&
            !fj.find("settings")->find("declared_wire") &&
            word(fj.find("wire_status")).find("report-only") == 0, "a bit-changing wire is report-only");
}

// A launch applies single and replica only; any other resolved form is refused with its reason, never printed.
void launch_applies_single_and_replica() {
    const auto description = strix::model_description::parse(
        "name = 'x'\n[multi_device]\nversion = 1\ndefault = 'replica'\n[multi_device.forms.replica]\nranks = 2\n"
        "[multi_device.forms.tensor]\nranks = 2\n");
    md::Query q;
    q.devices = 2;
    // Inspection reports the replica decision and who executes it ...
    const auto replica = strix::profile::resolve_model_preset(description, Name::fast, "hip", q);
    require(replica.placement.form == md::Form::replica, "replica is reported");
    require(replica.config.dump().find("\"executed_by\":\"router\"") != std::string::npos, "the report names the router");
    // ... a standalone engine launch refuses it (it would start one worker), the router admits it.
    refuses([&] { md::admit(replica.placement, md::Executor::engine); }, "runs behind strix-router");
    require(strix::profile::resolve_replica_router(description, {}, 2).placement.form == md::Form::replica,
            "the replica router admits the model");
    md::Query one;
    refuses([&] { md::admit(strix::profile::resolve_model_preset(description, {}, "hip", one).placement,
                            md::Executor::router); }, "strix-router executes only replica");
    // A form no engine executes is reported, refused by both executors.
    q.placement = md::Form::tensor;
    const auto tensor = strix::profile::resolve_model_preset(description, Name::fast, "hip", q);
    require(tensor.placement.form == md::Form::tensor &&
            tensor.config.dump().find("\"executed_by\":\"none\"") != std::string::npos, "tensor is reported, not executed");
    refuses([&] { md::admit(tensor.placement, md::Executor::engine); },
            "'tensor' (explicit: --placement) is not executed by any engine yet");
    refuses([&] { md::admit(tensor.placement, md::Executor::router); }, "executes only replica");
    q.placement = md::Form::single;
    const auto single = strix::profile::resolve_model_preset(description, Name::fast, "hip", q);
    require(single.placement.form == md::Form::single, "explicit single resolves");
    md::admit(single.placement, md::Executor::engine);
}

void measured_expert_schedule() {
    const std::string source = R"(
name = "x"
[multi_device]
version = 1
default = "hybrid_ep_tp"
[multi_device.forms.hybrid_ep_tp]
ranks = 2
expert_partition = "expert_ids"
expert_schedule = "route-balanced"
wire = "reference"
[multi_device.regimes.try_experts]
prefer = ["hybrid_ep_tp"]
)";
    const auto description = strix::model_description::parse(source);
    auto q = query(Name::standard, 2);
    const auto implicit = md::resolve(description, q);
    require(implicit.form == md::Form::single && implicit.expert_schedule == md::ExpertSchedule::incumbent,
            "neither defaults nor regimes activate route-balanced experts");
    q.placement = md::Form::hybrid_ep_tp;
    for (auto tier : {Name::standard, Name::fast, Name::turbo}) {
        q.tier = tier;
        const auto direct = md::resolve(description, q);
        const auto preset = strix::profile::resolve_model_preset(description, tier, "hip", q);
        require(direct.expert_schedule == md::ExpertSchedule::route_balanced &&
                preset.placement.expert_schedule == direct.expert_schedule && preset.placement.wire == direct.wire,
                "CLI and server resolver paths select the same requested expert schedule");
        require(preset.config.dump().find("\"expert_schedule\":\"route-balanced\"") != std::string::npos,
                "effective config reports the descriptor schedule");
        refuses([&] { md::admit(direct, md::Executor::engine); }, "is not executed by any engine yet");
    }
    q.devices = 1;
    refuses([&] { (void)md::resolve(description, q); }, "needs 2 devices");
    for (const auto& [from, to] : {std::pair{"ranks = 2", "ranks = 3"},
                                   std::pair{"wire = \"reference\"", "wire = \"fp16\""},
                                   std::pair{"expert_partition = \"expert_ids\"", "# no expert partition"}}) {
        auto bad = source;
        bad.replace(bad.find(from), std::strlen(from), to);
        refuses([&] { (void)policy(bad); }, "needs two ranks, expert_ids and the reference wire");
    }
}

void registered_models(const std::filesystem::path& root) {
    const auto entries = strix::model_registry::load((root / "models/registry.toml").string());
    require(!entries.empty(), "registry has models");
    for (const auto& entry : entries) {
        const auto description = strix::model_description::load((root / entry.description).string());
        const auto p = md::parse_policy(description);
        require(strix::pair::partition::declared_spec(description).has_value(), entry.name + ": partition specification");
        if (entry.name == "glm-5.3-flash") {
            // The layer-cut seam the planner prices is the one Engine::step_group moves: FP32 [hc rank][width] per row
            // (4 x 4096 x 4 = 65,536 B), not one FP16 hidden row. The TOML is read here, the generated header by
            // glm_dims.hpp's static_assert; either drifting fails.
            const auto integer = [&](const char* key) {
                const auto* value = description.find(key);
                const auto* n = value != nullptr ? std::get_if<std::int64_t>(&value->data) : nullptr;
                require(n != nullptr, std::string("glm-5.3-flash: ") + key);
                return n != nullptr ? static_cast<double>(*n) : 0.0;
            };
            const double seam = integer("extras.hyper_connections.rank") * integer("multi_device.partition.width") * 4.0;
            require(seam == 65536.0 && strix::pair::partition::declared_spec(description)->seam_bytes_per_row == seam,
                    "glm-5.3-flash: seam_bytes_per_row is the step_group seam (hc rank x width x FP32)");
        }
        // Today's behaviour: one device always resolves single, whatever the model declares.
        for (Name tier : {Name::standard, Name::fast, Name::turbo}) {
            const auto d = md::select(p, query(tier, 1, md::Phase::prefill, 65536, 16));
            require(d.form == md::Form::single, entry.name + ": one device resolves single");
        }
        // Concurrency never invents a form: a model without a declared replica form keeps its pair / single choice.
        if (p.forms.count(md::Form::replica) == 0)
            for (std::uint64_t ready : {2U, 8U})
                require(md::select(p, query(Name::standard, 2, md::Phase::request, 4096, ready)).form != md::Form::replica,
                        entry.name + ": no replica form, no replicas");
        // The preset resolver states the placement in every effective config.
        const auto preset = strix::profile::resolve_model_preset(description, {}, "hip");
        const auto* member = preset.config.find("multi_device");
        require(member && member->find("form") && member->find("form")->as_string() == "single",
                entry.name + ": effective config states multi_device.form = single on one device");
        if (entry.name == "hy4-flash") {
            // One ready request keeps the pair forms; two or more give each request one whole node (G21).
            require(p.forms.count(md::Form::replica) == 1 && p.forms.at(md::Form::replica).ranks == 2,
                    "hy4-flash: declares two replicas");
            for (Name tier : {Name::standard, Name::fast, Name::turbo})
                for (auto phase : {md::Phase::prefill, md::Phase::decode}) {
                    auto selected = query(tier, 2, phase, 4096, 1);
                    require(md::select(p, selected).form != md::Form::replica, "hy4-flash: one ready request keeps the pair");
                    for (std::uint64_t ready : {2U, 4U, 8U}) {
                        selected.ready_requests = ready;
                        const auto d = md::select(p, selected);
                        require(d.form == md::Form::replica && d.ranks == 2 && d.rule == "regime:concurrent",
                                "hy4-flash: concurrent requests resolve replicas");
                    }
                    selected.ready_requests = 1;
                    selected.placement = md::Form::replica;
                    require(md::select(p, selected).form == md::Form::replica, "hy4-flash: explicit replicas resolve");
                }
            require(strix::profile::resolve_replica_router(description, {}, 2, true).placement.form == md::Form::replica,
                    "hy4-flash: the router admits explicit replicas");
            require(strix::profile::resolve_replica_router(description, {}, 2).placement.rule == "regime:concurrent",
                    "hy4-flash: the router's endpoints are concurrent requests");
        }
        if (entry.name == "hy4.1-flash-int4") {
            const auto exact_pf = md::select(p, query(Name::standard, 2, md::Phase::prefill, 4096, 1));
            require(exact_pf.form == md::Form::layers && exact_pf.rule == "regime:pair_prefill",
                    "hy4.1-flash-int4: EXACT prefill keeps layers");
            for (Name tier : {Name::fast, Name::turbo}) {
                const auto fast_pf = md::select(p, query(tier, 2, md::Phase::prefill, 4096, 1));
                require(fast_pf.form == md::Form::ring && fast_pf.rule == "regime:pair_prefill_fast",
                        "hy4.1-flash-int4: FAST/TURBO prefill resolves ring");
                md::admit(fast_pf, md::Executor::rank_engine);
            }
            const auto exact_dec = md::select(p, query(Name::standard, 2, md::Phase::decode, 4096, 1));
            require(exact_dec.form == md::Form::layers && exact_dec.rule == "regime:pair_decode",
                    "hy4.1-flash-int4: EXACT decode keeps layers");
        }
        const bool expert_pair = entry.name == "inkling2-mini" || entry.name == "qwen3.8-flash-next" ||
            entry.name == "qwen4-35b-a3b" || entry.name == "deepseek-v4.1-flash" ||
            entry.name == "minimax-m3.1-flash" || entry.name == "glm-5.3-flash";
        if (expert_pair) {
            auto q = query(Name::standard, 2);
            require(md::select(p, q).expert_schedule == md::ExpertSchedule::incumbent, entry.name + ": default is incumbent");
            q.placement = md::Form::hybrid_ep_tp;
            require(md::select(p, q).expert_schedule == md::ExpertSchedule::route_balanced,
                    entry.name + ": explicit expert placement is described");
        }
        // Whole-model engines that fit one node and serve one request or concurrent replicas by default.
        if (entry.name == "inkling2-mini" || entry.name == "qwen3.8-flash-next" || entry.name == "qwen4-35b-a3b" ||
            entry.name == "nemotron-3.5-bolt-e4b" || entry.name == "qwen3.8-27b") {
            const std::string name = entry.name;
            // Two whole-model devices: single for one ready request, replicas for two or more (G21), explicit replicas
            // for every tier and phase.
            if (name == "qwen3.8-flash-next") {
                require(p.forms.size() == (expert_pair ? 4U : 3U) && p.forms.contains(md::Form::prefill_decode) &&
                        p.regimes.size() == 2 && p.regimes.front().name == "prefill_with_active_decode" &&
                        !p.regimes.front().enabled,
                        name + ": the new prefill candidate ships disabled");
            } else {
                require(p.regimes.size() == 1 && p.forms.size() == (expert_pair ? 3U : 2U),
                        name + ": one concurrency regime and the expected explicit forms");
            }
            require(!p.regimes.empty() && p.regimes.back().name == "concurrent", name + ": incumbent concurrency regime");
            for (Name tier : {Name::standard, Name::fast, Name::turbo})
                for (auto phase : {md::Phase::request, md::Phase::prefill, md::Phase::decode}) {
                    auto selected = query(tier, 2, phase, 32768, 1);
                    require(md::select(p, selected).form == md::Form::single, name + ": single is the default");
                    selected.ready_requests = 2;
                    require(md::select(p, selected).form == md::Form::replica, name + ": two ready requests -> replicas");
                    selected.devices = 1;
                    require(md::select(p, selected).form == md::Form::single, name + ": one device stays single");
                    selected.devices = 2;
                    selected.ready_requests = 1;
                    selected.placement = md::Form::replica;
                    const auto d = md::select(p, selected);
                    require(d.form == md::Form::replica && d.ranks == 2 && d.wire == "reference",
                            name + ": two devices resolve replicas");
                }
            const auto router = strix::profile::resolve_replica_router(description, {}, 2, true);
            require(router.placement.form == md::Form::replica && router.requested == preset.requested,
                    name + ": the router admits explicit replicas at the default tier");
            // One endpoint is not a replica set: the router refuses it, for every tier.
            for (Name tier : {Name::standard, Name::fast, Name::turbo})
                refuses([&] { (void)strix::profile::resolve_replica_router(description, tier, 1); },
                        "does not resolve the replica form for 1 replicas");
            // An explicit replica launch reports replicas but is not admitted: it would start one worker.
            md::Query two;
            two.devices = 2;
            two.placement = md::Form::replica;
            const auto standalone = strix::profile::resolve_model_preset(description, {}, "hip", two);
            require(standalone.placement.form == md::Form::replica, name + ": two devices report replicas");
            refuses([&] { md::admit(standalone.placement, md::Executor::engine); }, "runs behind strix-router");
        }
    }
}
// Review P2-1: two ranks run agree_placement over one symmetric exchange; each receives the other's vote. Equal
// decisions pass on both ranks; a different form, a different ladder reference or a non-vote refuses on both.
std::array<std::string, 2> two_ranks(const md::PlacementVote& rank0, const md::PlacementVote& rank1) {
    const std::array<md::PlacementVote, 2> votes{rank0, rank1};
    std::array<std::string, 2> errors{};
    for (std::size_t r = 0; r < 2U; ++r) {
        try {
            md::agree_placement(votes[r], [&](std::span<const std::byte> out, std::span<std::byte> in) {
                require(out.size() == sizeof(md::PlacementVote) && in.size() == out.size(), "the vote is 16 bytes");
                std::memcpy(in.data(), &votes[1U - r], in.size());
            });
        } catch (const std::runtime_error& e) {
            errors[r] = e.what();
        }
    }
    return errors;
}

void placement_agreement() {
    static_assert(md::placement_reference_hash("") == 14695981039346656037ULL, "FNV-1a 64 offset basis");
    const auto tensor = md::placement_vote(md::Form::tensor, "pair-placement/v1;receipt-a");
    const auto both_pass = [](const std::array<std::string, 2>& e) { return e[0].empty() && e[1].empty(); };
    const auto both_refuse = [](const std::array<std::string, 2>& e, const std::string& needle) {
        return e[0].find(needle) != std::string::npos && e[1].find(needle) != std::string::npos;
    };
    require(both_pass(two_ranks(tensor, tensor)), "same form and reference: both ranks start");
    const auto layers = md::placement_vote(md::Form::layers, "");
    require(both_pass(two_ranks(layers, layers)), "the default layer route agrees without a receipt");
    const auto split = two_ranks(tensor, layers);
    require(both_refuse(split, "pair placement agreement") && split[0].find("decided tensor") != std::string::npos &&
                split[0].find("peer decided layers") != std::string::npos &&
                split[1].find("decided layers") != std::string::npos,
            "tensor vs layers refuses on both ranks and names both forms");
    const auto stale = md::placement_vote(md::Form::tensor, "pair-placement/v1;receipt-b");
    require(both_refuse(two_ranks(tensor, stale), "reference fnv"), "same form, different receipt: both refuse");
    require(both_refuse(two_ranks(tensor, md::placement_vote(md::Form::tensor, "")), "reference fnv"),
            "measured tensor vs explicit tensor without a receipt: both refuse");
    md::PlacementVote garbage{};
    garbage.magic = 0U;
    require(!two_ranks(tensor, garbage)[0].empty() &&
                two_ranks(tensor, garbage)[0].find("no placement vote") != std::string::npos,
            "a peer that sends no vote is refused");
}

void observed_pair_costs() {
    namespace device = strix::device;
    namespace chain = strix::pair::chain;
    constexpr std::uint64_t gib = 1ULL << 30;
    auto t = device::parse_topology(halo_fixture::pair);
    device::observe(t, 0, {"amd", "gfx1151", 120 * gib, 40, 116 * gib});
    device::observe(t, 1, {"amd", "gfx1152", 176 * gib, 0, 156 * gib});
    const auto inputs = md::partition_cluster(t);
    const auto ranks = chain::ranks(t, 1);
    const auto hops = chain::line_hops(t);
    require(inputs.memory_bytes == std::vector<double>{116.0 * gib, 140.0 * gib} &&
            ranks[0].capacity_bytes == inputs.memory_bytes[0] && ranks[1].capacity_bytes == inputs.memory_bytes[1] &&
            inputs.rates[0] == ranks[0].read_bytes_per_ms && inputs.rates[1] == 486e6,
            "partition and chain consume the same rank budgets and rates");
    require(inputs.concurrent && inputs.link.bytes_per_ms == 5e6 && inputs.link.latency_ms == 0.06 &&
            inputs.link_rate_uncertainty == 0.10 && hops.size() == 1 &&
            hops[0].bytes_per_ms == inputs.link.bytes_per_ms && hops[0].latency_ms == inputs.link.latency_ms,
            "partition and chain cost every rail once including the slowest round trip");
    std::swap(t.links.front(), t.links.back());
    const auto reverse = md::partition_cluster(t);
    require(reverse.link.bytes_per_ms == inputs.link.bytes_per_ms && reverse.link.latency_ms == inputs.link.latency_ms,
            "port order cannot change cost");
    auto unavailable = t;
    unavailable.nodes[1].memory_gbytes_ps = 0;
    refuses([&] { (void)md::partition_cluster(unavailable); }, "bandwidth for rank 1");
    unavailable = t;
    unavailable.links[1].gbytes_ps = 0;
    refuses([&] { (void)md::partition_cluster(unavailable); }, "rate and latency");
    unavailable = t;
    unavailable.links[1].rtt_us = 0;
    refuses([&] { (void)md::partition_cluster(unavailable); }, "rate and latency");
    require(chain::line_hops(unavailable).front().bytes_per_ms == 0,
            "an unknown latency cannot produce a free round trip in the chain planner");
    device::observe(t, 1, {"amd", "gfx1152", 176 * gib, 0, 16 * gib});
    refuses([&] { (void)md::partition_cluster(t); }, "rank 1");
    refuses([&] { (void)chain::ranks(t, 1); }, "no available memory");

    // A secondary port can also contend with a different logical hop.
    const auto line = device::parse_topology(std::string(halo_fixture::pair) + R"(
[nodes.third]
rank = 2
profile = "strix-halo-128"
[links.bc]
between = ["gorgon", "third"]
class = "usb4"
port = "b"
gbps_measured = 32
rtt_us_measured = 45
)");
    const auto bottleneck = md::partition_cluster(line);
    require(!bottleneck.concurrent && bottleneck.graph == strix::pair::partition::Graph::line &&
            bottleneck.link.bytes_per_ms == 4e6 && bottleneck.link.latency_ms == 0.06,
            "minimum over aggregated hops, maximum RTT, and every port checked for contention");
}

void n_rank_topology() {
    using namespace strix;
    const auto nodes = R"(
schema = "strix-topology-v1"
[nodes.a]
rank = 0
host = "host-a"
profile = "strix-halo-128"
[nodes.b]
rank = 1
host = "host-b"
profile = "strix-halo-128"
[nodes.c]
rank = 2
host = "host-c"
profile = "strix-halo-128"
[links.bc]
between = ["b", "c"]
class = "10gbe"
[links.ab]
between = ["a", "b"]
class = "usb4"
)";
    const auto line = device::parse_topology(nodes);
    const auto flags = pair::resolve_pair_flags({}, device::resolve_topology(&line, {"", 1, "", ""}));
    require(flags.rank == "1" && flags.neighbors.size() == 2, "three-rank line has two neighbors at the center");
    require(flags.neighbors[0].rank == 0 && flags.neighbors[0].peer == "host-a" && flags.neighbors[0].transport.empty() &&
            flags.neighbors[1].rank == 2 && flags.neighbors[1].peer == "host-c" && flags.neighbors[1].transport == "tcp",
            "neighbors are ordered by rank and keep their own transport");
    const auto endpoint = pair::resolve_pair_flags({}, device::resolve_topology(&line, {"", 2, "", ""}));
    require(endpoint.rank == "2" && endpoint.neighbors.size() == 1 && endpoint.neighbors[0].rank == 1,
            "rank 2 resolves the line endpoint");
    require(pair::parse_rank("2") == 2 && !pair::parse_rank("-0") && !pair::parse_rank("2x"), "rank grammar");
    refuses([&] { (void)device::resolve_topology(&line, {"", 3, "", ""}); }, "ranks 0..2");
    refuses([&] { (void)device::legacy_pair_topology(2, "tcp"); }, "ranks 0 and 1");
    const auto triangle = device::parse_topology(std::string(nodes) + R"(
[links.ac]
between = ["a", "c"]
class = "10gbe"
)");
    const auto mesh = pair::resolve_pair_flags({"2", "", "tcp"}, device::resolve_topology(&triangle, {"", 2, "", ""}));
    require(mesh.neighbors.size() == 2 && mesh.neighbors[0].rank == 0 && mesh.neighbors[1].rank == 1,
            "ring/mesh adds the closing neighbor");
    const auto legacy = device::legacy_pair_topology(1, "usb4auto");
    const auto old_flags = pair::resolve_pair_flags({"1", "peer", "tcp"}, legacy);
    require(old_flags.rank == "1" && old_flags.peer == "peer" && old_flags.transport == "tcp" && old_flags.neighbors.size() == 1,
            "two-rank overrides keep the legacy values");
}

void n_rank_placement() {
    const auto p = policy(R"(
[multi_device]
version = 1
[multi_device.forms.layers]
cuts = [3, 7]
[multi_device.forms.tensor]
ranks = 3
[multi_device.regimes.measured]
phase = "decode"
min_tier = "fast"
prefer = ["tensor"]
ranks = 3
lever = "n-tensor"
measured = true
)");
    auto q = query(Name::standard, 3, md::Phase::prefill);
    q.placement = md::Form::layers;
    const auto layers = md::select(p, q);
    require(layers.ranks == 3 && layers.cuts == std::vector<std::uint32_t>{3, 7} &&
            layers.json(p, q).find("cuts")->as_array().size() == 2, "cuts determine the stages, and enter effective config");
    q.devices = 2;
    refuses([&] { (void)md::select(p, q); }, "needs 3 devices");
    refuses([] { (void)policy(R"(
[multi_device]
version = 1
[multi_device.forms.layers]
cuts = [4, 3]
)"); }, "multi_device.forms.layers.cuts");

    q = query(Name::fast, 3, md::Phase::decode, 1024);
    md::BandReceipt receipt{"receipt", "fixture", "n-tensor", "set", "mesh", "layout", "device",
                            128, 512, 512, 2048, 8, 16, 1.25, 1.25, 0.01, 3};
    q.execution = {receipt.model, receipt.pair, receipt.link, receipt.layout, receipt.device, 256, 8, &receipt};
    const auto measured = md::select(p, q);
    require(measured.form == md::Form::tensor && measured.ranks == 3 &&
            measured.ladder_reference.find("/ranks=3") != std::string::npos, "three-rank ladder receipt wins in its own world");
    q.devices = 4;
    require(md::select(p, q).form == md::Form::single, "three-rank receipt does not admit a fourth rank");
    q.devices = 3;
    receipt.ranks = 2;
    require(md::select(p, q).form == md::Form::single, "two-rank receipt cannot admit three ranks");

    auto distinct = layers;
    distinct.cuts = {4, 7};
    const auto vote = md::placement_vote(layers);
    const auto changed = md::placement_vote(distinct);
    require(vote.reference != changed.reference, "different cuts change the vote");
    for (const auto world : {3U, 4U}) {
        for (std::uint32_t rank = 0; rank < world; ++rank) {
            std::vector<std::uint32_t> peers;
            md::agree_placement(vote, rank, world, [&](std::uint32_t peer, auto out, auto in) {
                peers.push_back(peer);
                require(out.size() == 16 && std::memcmp(out.data(), &vote, out.size()) == 0, "vote preserves its 16-byte wire");
                std::memcpy(in.data(), &vote, in.size());
            });
            require(peers.size() == world - 1 && std::ranges::is_sorted(peers) &&
                    std::ranges::find(peers, rank) == peers.end(), "mesh votes visit every other rank in order");
        }
        try {
            md::agree_placement(vote, 0, world, [&](std::uint32_t peer, auto, auto in) {
                std::memcpy(in.data(), peer == world - 1 ? &changed : &vote, in.size());
            });
            require(false, "a different cut must refuse");
        } catch (const std::runtime_error& e) {
            require(std::string(e.what()).find("rank " + std::to_string(world - 1)) != std::string::npos,
                    "mesh refusal identifies the dissenting rank");
        }
    }

    // rank_engine admission supports world >= 2 (ring, layers, tensor on exact wire) with valid multi-node topologies
    // while keeping strict refusals for invalid ranks, non-exact wires, mismatched cuts, and invalid topologies.
    const auto p_multi = policy(R"(
[multi_device]
version = 1
[multi_device.forms.layers]
cuts = [3, 7]
[multi_device.forms.tensor]
ranks = 3
wire = "bf16-exact"
[multi_device.forms.ring]
ranks = 4
wire = "reference"
)");
    for (const auto& [form, world, cuts] : {std::tuple{md::Form::layers, 3U, std::vector<std::uint32_t>{3, 7}},
                                            std::tuple{md::Form::tensor, 3U, std::vector<std::uint32_t>{}},
                                            std::tuple{md::Form::ring, 4U, std::vector<std::uint32_t>{}}}) {
        auto mq = query(Name::standard, world, md::Phase::prefill, 4096);
        mq.placement = form;
        const auto d = md::select(p_multi, mq);
        require(d.form == form && d.ranks == world && d.cuts == cuts,
                "n-rank placement resolves " + std::string(md::form_name(form)) + " for world " + std::to_string(world));
        md::admit(d, md::Executor::rank_engine);
    }
    {
        auto bad = layers;
        bad.ranks = 0U;
        refuses([&] { md::admit(bad, md::Executor::rank_engine); }, "multi_device:");
        bad.ranks = 1U;
        refuses([&] { md::admit(bad, md::Executor::rank_engine); }, "not executed");
        bad = layers;
        bad.wire = "fp16";
        refuses([&] { md::admit(bad, md::Executor::rank_engine); }, "not executed");
        bad = layers;
        bad.cuts = {3U};  // 1 cut != ranks - 1 (2)
        refuses([&] { md::admit(bad, md::Executor::rank_engine); }, "not executed");
    }
    // Topology mismatch and invalid rank without topology stay refused.
    {
        const auto topo3 = std::make_shared<strix::device::Topology>(strix::device::parse_topology(R"(
schema = "strix-topology-v1"
[nodes.a]
rank = 0
host = "host-a"
profile = "strix-halo-128"
[nodes.b]
rank = 1
host = "host-b"
profile = "strix-halo-128"
[nodes.c]
rank = 2
host = "host-c"
profile = "strix-halo-128"
[links.ab]
between = ["a", "b"]
class = "usb4"
[links.bc]
between = ["b", "c"]
class = "10gbe"
)"));
        md::Query tq = query(Name::standard, 4U, md::Phase::prefill, 4096);
        tq.topology = topo3;
        tq.placement = md::Form::layers;
        const auto desc = strix::model_description::parse(R"(
[multi_device]
version = 1
[multi_device.forms.layers]
cuts = [3, 7]
)");
        refuses([&] { (void)md::resolve(desc, tq); }, "device count differs from the declared topology");
        tq.devices = 3U;
        const auto ok = md::resolve(desc, tq);
        require(ok.ranks == 3U && ok.form == md::Form::layers, "3-rank topology resolves and admits");
        md::admit(ok, md::Executor::rank_engine);
        md::Query no_topo;
        refuses([&] { md::configure_topology(no_topo, "", {}, "2", {}); }, "--rank must be 0 or 1 without --topology");
    }
}

void partition_tensor_sizes() {
    namespace partition = strix::pair::partition;
    namespace place = strix::pair::place;
    const auto declared = partition::declared_spec(strix::model_description::parse(R"(
[multi_device.partition]
layers = 2
width = 16
experts = 4
top_k = 1
)"));
    using Role = place::PartitionRole;
    const std::array records{place::Record{0, "mix", 64}, place::Record{1, "mix", 32},
        place::Record{0, "expert", 128}, place::Record{1, "expert", 256}, place::Record{1, "shared", 40},
        place::Record{-1, "head", 32}, place::Record{2, "draft", 8}};
    const auto role = [](std::string_view name, auto) {
        if (name == "expert") return Role::experts;
        if (name == "head") return Role::head;
        if (name == "shared") return Role::shared_expert;
        return Role::mixer;
    };
    const auto spec = place::partition_spec(*declared, records, role);
    require(spec.resident_bytes == 560 && spec.mixer_bytes == 48 && spec.expert_bytes == 48 &&
            spec.shared_expert_bytes == 20 && spec.head_bytes == 32, "tensor table assigns resident and pass bytes");
    const strix::core::LoopPlan loop{2, 1, 2, 3};
    const auto repeated = place::partition_spec(*declared, records, role, &loop);
    require(repeated.layers == 4 && repeated.resident_bytes == spec.resident_bytes && repeated.head_bytes == spec.head_bytes &&
            repeated.mixer_bytes == 40 && repeated.expert_bytes == 56 && repeated.shared_expert_bytes == 30,
            "native loop repeats pass reads and keeps resident weights unique");
    auto chain = spec;
    chain.layers = 6;
    const partition::Cluster cluster{{1000, 1000, 1000}, {}, {0.01, 100000}, partition::Graph::line};
    const std::array<std::uint32_t, 2> cuts{1, 4};
    partition::Query pass;
    pass.phase = partition::Phase::prefill;
    pass.layer_cuts = cuts;
    pass.require_gain = false;
    const auto plans = partition::resolve(chain, cluster, pass, 3);
    const auto& layers = plans.all[static_cast<std::size_t>(partition::Form::layers)];
    require(layers.admissible && layers.groups.size() == 3 && layers.groups[0].layer_end == 1 &&
            layers.groups[1].layer_end == 4 && layers.groups[2].layer_end == 6, "costed layer groups use declared boundaries");
}
} // namespace

// A fraction list names every rank; shares that follow measured rank speeds are refused until an engine binds them. The optional prefill stage map
// is checked against the declared layer count at inspection, vectors included.
void asymmetric_shares_and_stage_costs() {
    const std::string head = "[multi_device]\nversion = 1\n[multi_device.forms.tensor]\nranks = 2\n";
    for (const char* mode : {"'auto'", "[0.56, 0.44]"})
        require(policy(head + "expert_shares = " + mode + "\n").forms.contains(md::Form::tensor),
                std::string("expert_shares = ") + mode + " parses");
    // No engine reads a rank-speed split: accepting the word would silently run the "auto" split.
    refuses([&] { (void)policy(head + "expert_shares = 'rank-speed'\n"); },
            "expert_shares = \"rank-speed\" is not executed by any engine yet");
    refuses([&] { (void)policy(head + "expert_shares = 'fastest'\n"); }, "\"auto\" or an array of fractions");
    refuses([&] { (void)policy(head + "expert_shares = [0.4, 0.3, 0.3]\n"); }, "one fraction per rank (2)");
    refuses([] { (void)policy("[multi_device]\nversion = 1\n[multi_device.forms.tensor]\nranks = 3\n"
                              "expert_shares = [0.5, 0.5]\n"); }, "one fraction per rank (3)");
    require(policy("[multi_device]\nversion = 1\n[multi_device.forms.tensor]\nexpert_shares = [0.4, 0.3, 0.3]\n"
                   "ranks = 3\n").forms.at(md::Form::tensor).ranks == 3, "the share count is checked after every key");

    const std::string map = "[dims]\nlayers = 4\n[multi_device]\nversion = 1\n[multi_device.prefill_stage_map]\n"
                            "virtual_stages = 2\nmin_layers = 1\nmax_windows = 4\n";
    (void)policy(map + "layer_ms_per_row = [1, 1, 1, 1]\n");
    (void)policy(map + "layer_cost_ms_per_row = [[1, 0, 1], [1, 0, 1], [1, 0, 1], [0, 2, 1]]\n"
                       "layer_ms_per_pair = [0, 0, 0, 0.001]\nrank_speed = [1.0, 0.8]\n");
    refuses([&] { (void)policy(map + "layer_ms_per_row = [1, 1, 1]\n"); },
            "multi_device: prefill_stage_map: pair stage policy: layer_ms_per_row needs one cost per model layer");
    refuses([&] { (void)policy(map + "layer_cost_ms_per_row = [[1, 0, 1], [1, 0, 1], [1, 0, 1], [0, 0, 0]]\n"); },
            "not all zero");
    refuses([&] { (void)policy(map + "layer_ms_per_row = [1, 1, 1, 1]\nrank_speed = [1.0]\n"); }, "one speed per rank");
    // Without a declared layer count the binding route checks the table against the loaded model.
    (void)policy("[multi_device]\nversion = 1\n[multi_device.prefill_stage_map]\nvirtual_stages = 2\nmin_layers = 1\n"
                 "max_windows = 4\nlayer_ms_per_row = [1, 1, 1]\n");
}

int main(int argc, char** argv) {
    if (argc != 2) {
        std::cerr << "usage: strix-multi-device-tests SOURCE_ROOT\n";
        return 2;
    }
    defaults_are_single();
    regimes();
    wire_tiers();
    context_bands();
    validation();
    asymmetric_shares_and_stage_costs();
    legacy_environment(argv[1]);
    effective_wire_report();
    prefill_decode_placement();
    launch_applies_single_and_replica();
    measured_expert_schedule();
    registered_models(argv[1]);
    placement_agreement();
    observed_pair_costs();
    n_rank_topology();
    n_rank_placement();
    partition_tensor_sizes();
    if (failures) {
        std::cerr << failures << " failure(s)\n";
        return 1;
    }
    std::cout << "multi_device: ok\n";
    return 0;
}
