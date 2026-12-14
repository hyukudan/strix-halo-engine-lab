#pragma once

#include "strix/moe/expansion.hpp"
#include "strix/model_data/qwen4_35b_a3b.hpp"
#include "strix/serve/json.hpp"

#include <charconv>
#include <cstdint>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace strix::model_description { struct ModelDescription; }

namespace strix::profile::moe_expansion {

inline constexpr std::string_view kWidth = "--moe-topk";
inline constexpr std::string_view kScale = "--moe-norm-scale";

[[nodiscard]] constexpr bool is_option(std::string_view argument) noexcept {
    const auto key = argument.substr(0, argument.find('='));
    return key == kWidth || key == kScale;
}

[[nodiscard]] constexpr std::string_view word(moe::NormScale value) noexcept {
    return value == moe::NormScale::eq4 ? "eq4" : "none";
}

// Startup-only quality controls. No tier or environment value enables these
// implicitly. A literal "off" is distinct from an omitted width.
struct Request {
    std::optional<std::uint32_t> width;
    std::optional<moe::NormScale> scale;

    [[nodiscard]] bool given() const noexcept { return width.has_value() || scale.has_value(); }
    [[nodiscard]] bool numeric() const noexcept { return width.value_or(0U) != 0U; }

    void set(std::string_view key, std::string_view text) {
        if (key == kWidth) {
            if (width) throw std::invalid_argument("duplicate --moe-topk");
            if (text == "off") { width = 0U; return; }
            if (text.empty()) throw std::invalid_argument("--moe-topk requires a value");
            std::uint32_t value = 0;
            const auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), value);
            if (error != std::errc{} || end != text.data() + text.size() || !value || value > moe::kMaxExpandedTopK)
                throw std::invalid_argument("--moe-topk requires off or an integer in [1,16]");
            width = value;
        } else if (key == kScale) {
            if (scale) throw std::invalid_argument("duplicate --moe-norm-scale");
            if (text == "eq4") scale = moe::NormScale::eq4;
            else if (text == "none" || text == "off") scale = moe::NormScale::none;
            else throw std::invalid_argument("--moe-norm-scale requires eq4 or none");
        } else throw std::invalid_argument("unknown MoE expansion option");
    }

    template<class Next>
    bool take(std::string_view argument, Next&& next) {
        if (!is_option(argument)) return false;
        const auto eq = argument.find('=');
        if (eq == argument.npos) set(argument, next());
        else set(argument.substr(0, eq), argument.substr(eq + 1U));
        return true;
    }

    void validate() const {
        if (scale == moe::NormScale::eq4 && !numeric())
            throw std::invalid_argument("--moe-norm-scale eq4 requires an explicit numeric --moe-topk");
    }

    // Shell options and the engine tail share one request and duplicate check.
    void extract(std::vector<std::string>& arguments);
    void inherit(std::vector<std::string>& launch_arguments);
    void append(std::vector<std::string>& arguments) const;
};

// Logical buffers in the admitted single-row plan, before arena reuse. A
// separately fused shared gate can have its own trailing word.
struct RoutedWorkspace {
    std::uint64_t indices = 0, weights = 0, router = 0, intermediate = 0;
    std::string_view selector{};
    bool wave_rows = false;
};

struct Decision {
    Request request;
    std::uint64_t trained_k = 0;
    std::uint64_t experts = 0;
    moe::Expansion plan{};
    bool bound = false;
    RoutedWorkspace workspace{};
    // A description-only preset has no assets from which to resolve drafting.
    std::optional<bool> mtp{};

    void forward(std::vector<std::string>& arguments) const {
        if (bound) request.append(arguments);
    }

    [[nodiscard]] bool active() const noexcept { return plan.active(); }
    [[nodiscard]] std::uint64_t executed_k() const noexcept { return active() ? plan.executed_k : trained_k; }
    [[nodiscard]] std::string_view reason() const noexcept {
        if (active()) return "explicit target expansion";
        if (request.numeric()) return "requested width equals the trained width";
        return request.given() ? "explicit off" : "native model default";
    }

    [[nodiscard]] serve::Json json() const {
        using serve::Json;
        Json out = Json::Object{
            {"source", request.given() ? "startup-option" : "model"},
            {"requested_top_k", request.numeric() ? Json(std::uint64_t{*request.width}) :
                request.width ? Json("off") : Json("native")},
            {"requested_norm_scale", word(request.scale.value_or(moe::NormScale::none))},
            {"trained_k", trained_k}, {"executed_k", executed_k()}, {"experts", experts},
            {"norm_scale", word(plan.scale)}, {"active", active()}, {"reason", reason()}};
        if (active()) {
            out.set("identity", moe::expansion_kernel_tag(plan).substr(1));
            out.set("qualification", "experimental-unqualified");
            if (mtp.has_value()) {
                out.set("target", *mtp ? "prompt-decode-and-verify" : "prompt-and-decode");
                out.set("draft", *mtp);
                if (*mtp) out.set("draft_top_k", trained_k);
            }
            out.set("graph", false);
            out.set("cache_reuse", false);
            out.set("placement", "single");
            out.set("routed_slot_bytes", Json(2U * sizeof(std::uint32_t) * executed_k()));
            if (!workspace.selector.empty()) {
                out.set("selector", workspace.selector);
                out.set("wave_rows", workspace.wave_rows);
                out.set("workspace_bytes", Json::Object{
                    {"indices_with_status", workspace.indices}, {"routed_weights", workspace.weights},
                    {"router", workspace.router}, {"mlp_intermediate", workspace.intermediate}});
            }
        }
        return out;
    }
    void report(serve::Json& config) const {
        if (request.given()) config.set("moe_expansion", json());
    }
};

// The first admitted binding has one unbiased, normalized full-softmax plane.
// An explicit native width is a bypass on every described MoE. A non-softmax
// router cannot inherit this intervention just because its slot counts fit.
[[nodiscard]] inline Decision resolve(Request request, std::string_view model, std::string_view backend,
                                      std::uint64_t trained, std::uint64_t experts, bool normalized) {
    request.validate();
    Decision result{request, trained, experts, {}, backend == "hip" && model == model_data::qwen4_35b_a3b::name};
    if (!request.numeric()) return result;
    namespace pilot = model_data::qwen4_35b_a3b;
    if (*request.width != trained && (!result.bound || !normalized ||
                                      trained != pilot::moe::top_k || experts != pilot::moe::experts))
        throw std::invalid_argument("--moe-topk: " + std::string(model) + " on " + std::string(backend) +
            " has no admitted expansion for its routed stages (requires Qwen4-35B-A3B HIP normalized softmax)");
    result.plan = moe::resolve_expansion(trained, *request.width, experts, request.scale.value_or(moe::NormScale::none));
    return result;
}

[[nodiscard]] Decision launch(const Request&, const model_description::ModelDescription*, std::string_view backend);

}  // namespace strix::profile::moe_expansion
