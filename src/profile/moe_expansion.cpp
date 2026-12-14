#include "strix/profile/moe_expansion.hpp"

#include "strix/model_description.hpp"

#include <utility>
#include <variant>

namespace strix::profile::moe_expansion {

void Request::extract(std::vector<std::string>& arguments) {
    std::size_t kept = 0;
    for (std::size_t i = 0; i < arguments.size(); ++i) {
        if (take(arguments[i], [&]() -> std::string_view {
                if (++i == arguments.size()) throw std::invalid_argument("missing MoE expansion option value");
                return arguments[i];
            })) continue;
        if (kept != i) arguments[kept] = std::move(arguments[i]);
        ++kept;
    }
    arguments.resize(kept);
    validate();
}

void Request::inherit(std::vector<std::string>& launch_arguments) {
    Request local;
    local.extract(launch_arguments);
    if (!width) width = local.width;
    if (!scale && width != 0U) scale = local.scale;
    validate();
}

void Request::append(std::vector<std::string>& arguments) const {
    validate();
    if (width) {
        arguments.emplace_back(kWidth);
        arguments.push_back(numeric() ? std::to_string(*width) : "off");
    }
    if (scale) {
        arguments.emplace_back(kScale);
        arguments.emplace_back(word(*scale));
    }
}

Decision launch(const Request& request, const model_description::ModelDescription* description, std::string_view backend) {
    if (!request.given()) return {};
    if (!description) {
        if (request.numeric())
            throw std::invalid_argument("--moe-topk requires a described routed model");
        return resolve(request, {}, backend, 0, 0, false);
    }
    // The shared partition declaration uses the same keys across families.
    // The engine resolves again from the admitted checkpoint before planning.
    const auto number = [&](std::string_view key) -> std::uint64_t {
        const auto* v = description->find(key);
        const auto* n = v ? std::get_if<std::int64_t>(&v->data) : nullptr;
        return n && *n > 0 ? static_cast<std::uint64_t>(*n) : 0U;
    };
    const auto* name = description->find("name");
    const auto* id = name ? std::get_if<std::string>(&name->data) : nullptr;
    const auto* flag = description->find("moe.norm_topk_probability");
    const auto* norm = flag ? std::get_if<bool>(&flag->data) : nullptr;
    const auto width = number("multi_device.partition.top_k");
    const auto experts = number("multi_device.partition.experts");
    if (request.numeric() && ((number("moe.top_k") && number("moe.top_k") != width) ||
                              (number("moe.experts") && number("moe.experts") != experts)))
        throw std::invalid_argument("--moe-topk: trained MoE and partition declarations disagree");
    return resolve(request, id ? std::string_view(*id) : "unknown", backend, width, experts, norm && *norm);
}

}  // namespace strix::profile::moe_expansion
