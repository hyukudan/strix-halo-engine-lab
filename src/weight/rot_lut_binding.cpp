#include "strix/weight/rot_lut_binding.hpp"

#include "strix/weight/registry.hpp"

#include <algorithm>
#include <cstdio>
#include <map>
#include <utility>

namespace strix::weight::rot_lut {
namespace {

Status fail(Error code, std::string detail) { return {code, std::move(detail)}; }

// Experts of one bank while the entries are read: the entry name of every expert seen so far.
struct Pending {
    unsigned bits = 0;
    std::vector<std::string> entries;
    std::uint64_t payload_bytes = 0;
    std::size_t present = 0;
};

}  // namespace

std::string tier_refusal(Tier tier, const PackSummary& summary) {
    if (tier == Tier::exact)
        return "a rot-lut pack (" + summary.tag + ") changes bits and never runs under --profile exact";
    if (tier == Tier::fast && summary.first_gate != "fast")
        return "rot-lut pack " + summary.tag + " holds " + std::to_string(summary.lut4_entries) +
               " 4-bit entries: its first gate is TURBO, so it runs under --profile turbo only (--profile fast admits a "
               "pack of 6-bit entries only)";
    return {};
}

std::optional<ExpertName> split_expert_name(std::string_view entry) noexcept {
    const auto at = entry.rfind('#');
    if (at == std::string_view::npos || at == 0U || at + 1U == entry.size()) return std::nullopt;
    const auto digits = entry.substr(at + 1U);
    if (digits.size() > 9U || (digits.size() > 1U && digits.front() == '0')) return std::nullopt;
    std::uint32_t value = 0;
    for (const char c : digits) {
        if (c < '0' || c > '9') return std::nullopt;
        value = value * 10U + static_cast<std::uint32_t>(c - '0');
    }
    return ExpertName{entry.substr(0U, at), value};
}

const BoundEntry* BindingPlan::find(std::size_t model_index) const noexcept {
    const auto it = std::ranges::lower_bound(matrices, model_index, {}, &BoundEntry::model_index);
    return it != matrices.end() && it->model_index == model_index ? &*it : nullptr;
}

Status plan_binding(std::span<const LowbitPackEntry> entries, std::span<const ModelMatrix> model, BindingPlan& out) {
    out = {};
    if (entries.empty()) return fail(Error::malformed, "empty rot-lut pack");
    std::map<std::string_view, std::size_t> by_name;
    for (std::size_t i = 0; i < model.size(); ++i)
        if (!by_name.emplace(model[i].name, i).second)
            return fail(Error::malformed, "model matrix " + model[i].name + " is listed twice");
    std::map<std::size_t, Pending> pending;
    for (const auto& e : entries) {
        const unsigned bits = rot_lut_bits(e.storage);
        if (is_rot_lut_pair_storage(e.storage))
            return fail(Error::unsupported_arithmetic,
                        e.tensor + ": a " +
                            std::string(is_rot_lut225_storage(e.storage) ? "rot-lut225"
                                        : is_rot_lut275_storage(e.storage) ? "rot-lut275" : "rot-lut325") +
                            " entry has no site in this binding");
        if (bits == 0U) return fail(Error::unsupported_arithmetic, e.tensor + ": not a rot-lut entry");
        // An exact model name comes first, then the BANK#EXPERT spelling (weight::resolve_pack_matrix order).
        std::size_t index = model.size();
        std::uint32_t expert = 0;
        bool banked = false;
        if (const auto it = by_name.find(e.tensor); it != by_name.end()) {
            index = it->second;
        } else if (const auto split = split_expert_name(e.tensor)) {
            if (const auto bank = by_name.find(split->bank); bank != by_name.end()) {
                index = bank->second;
                expert = split->expert;
                banked = true;
            }
        }
        if (index == model.size())
            return fail(Error::malformed, "rot-lut pack names " + e.tensor + ", which is not a matrix of this model");
        const auto& m = model[index];
        if (m.experts == 0U || m.experts > 0xffffffffU)
            return fail(Error::unsupported_shape, m.name + ": expert count outside the binding");
        if (banked != (m.experts > 1U))
            return fail(Error::unsupported_shape,
                        banked ? e.tensor + ": " + m.name + " is one matrix, not a bank"
                               : e.tensor + ": a bank of " + std::to_string(m.experts) +
                                     " experts is stored as " + m.name + "#EXPERT entries");
        if (expert >= m.experts)
            return fail(Error::unsupported_shape, e.tensor + ": the bank has " + std::to_string(m.experts) + " experts");
        if (e.rows != m.rows || e.columns != m.columns)
            return fail(Error::unsupported_shape,
                        e.tensor + ": pack shape " + std::to_string(e.rows) + " x " + std::to_string(e.columns) +
                            " differs from the model's " + std::to_string(m.rows) + " x " + std::to_string(m.columns));
        if (!admits(static_cast<std::size_t>(e.columns)) || e.rows == 0U || e.columns > 0xffffffffU ||
            e.rows > 0xffffffffU / m.experts)
            return fail(Error::unsupported_shape, e.tensor + ": shape outside the rot-lut launch contract");
        auto& p = pending[index];
        if (p.entries.empty()) {
            p.entries.resize(static_cast<std::size_t>(m.experts));
            p.bits = bits;
        }
        if (p.bits != bits)
            return fail(Error::unsupported_arithmetic, m.name + ": the experts of a bank must share one bit width");
        if (!p.entries[expert].empty()) return fail(Error::malformed, e.tensor + ": listed twice");
        p.entries[expert] = e.tensor;
        p.payload_bytes += e.bytes;
        ++p.present;
    }
    BindingPlan plan;
    std::map<std::string_view, unsigned> groups;  // routed group -> bit mask of its bound sites
    for (auto& [index, p] : pending) {
        const auto& m = model[index];
        if (p.present != m.experts)
            return fail(Error::malformed, "incomplete rot-lut bank " + m.name + ": " + std::to_string(p.present) + " of " +
                                              std::to_string(m.experts) + " experts");
        BoundEntry b;
        b.model_index = index;
        b.site = m.site;
        b.bits = p.bits;
        b.rows = static_cast<std::uint32_t>(m.rows);
        b.columns = static_cast<std::uint32_t>(m.columns);
        b.experts = static_cast<std::uint32_t>(m.experts);
        b.entries = std::move(p.entries);
        b.payload_bytes = p.payload_bytes;
        if (routed(m.site)) groups[m.group] |= 1U << (static_cast<unsigned>(m.site) - static_cast<unsigned>(Site::routed_gate));
        ++plan.by_site[static_cast<std::size_t>(m.site)];
        plan.device_bytes += b.device_bytes();
        plan.weights += m.rows * m.columns * m.experts;
        plan.matrices.push_back(std::move(b));
    }
    for (const auto& [group, mask] : groups)
        if (mask != 7U)
            return fail(Error::malformed, "rot-lut pack binds only part of the routed experts of " + std::string(group) +
                                              ": the gate, up and down banks of a layer bind together");
    out = std::move(plan);
    return {Error::ok, {}};
}

std::string hex(const Digest256& digest) {
    static constexpr char digits[] = "0123456789abcdef";
    std::string s;
    s.reserve(64U);
    for (const auto b : digest.bytes) {
        s.push_back(digits[b >> 4U]);
        s.push_back(digits[b & 15U]);
    }
    return s;
}

std::string receipt_json(const PackSummary& summary, const Digest256& content_identity, Tier tier, const BindingPlan& plan) {
    char bpw[32];
    std::snprintf(bpw, sizeof(bpw), "%.4f", summary.bits_per_weight());
    std::string out = "{\"tag\":\"" + summary.tag + "\",\"content_identity\":\"" + hex(content_identity) +
                      "\",\"identity\":\"" + summary.identity + "\",\"first_gate\":\"" + std::string(summary.first_gate) +
                      "\",\"tier\":\"" + std::string(tier_name(tier)) + "\",\"lut4_entries\":" +
                      std::to_string(summary.lut4_entries) + ",\"lut6_entries\":" + std::to_string(summary.lut6_entries) +
                      ",\"bits_per_weight\":" + bpw + ",\"bound\":{";
    for (std::size_t s = 0; s < kSites; ++s)
        out += std::string(s ? "," : "") + "\"" + std::string(site_name(static_cast<Site>(s))) + "\":" +
               std::to_string(plan.by_site[s]);
    return out + "},\"bound_matrices\":" + std::to_string(plan.matrices.size()) + ",\"bound_weights\":" +
           std::to_string(plan.weights) + ",\"device_bytes\":" + std::to_string(plan.device_bytes) + "}";
}

}  // namespace strix::weight::rot_lut
