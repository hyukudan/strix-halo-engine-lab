#include "strix/spec/mtp/mtp_decode_policy.hpp"
#include "strix/model_description.hpp"
#include "strix/profiles/mtp_data.hpp"

#include <algorithm>
#include <fstream>
#include <stdexcept>
#include <utility>

namespace strix::spec {
namespace {
using model_description::Value;

template<class T>
const T& field(const Value::Table& table, std::string_view key) {
    if (const auto it = table.find(key); it != table.end())
        if (const auto* value = std::get_if<T>(&it->second.data)) return *value;
    throw std::invalid_argument("invalid MTP decode profile field " + std::string(key));
}

bool device_matches(std::string_view device, std::string_view pattern) {
    device = device.substr(0, device.find_first_of(":|"));
    if (!pattern.ends_with('?')) return device == pattern;
    pattern.remove_suffix(1);
    return device.size() == pattern.size() + 1U && device.starts_with(pattern) &&
        device.back() >= '0' && device.back() <= '9';
}

std::optional<std::size_t> width_index(std::uint32_t rows) noexcept {
    if (rows == 4U) return 0U;
    if (rows == 8U) return 1U;
    return {};
}
}  // namespace

MtpDecodePolicy mtp_decode_policy(std::string_view declaration, std::string_view device,
    std::uint32_t lanes, bool greedy, bool requested) {
    if (!requested || !greedy || lanes == 0U || declaration.empty()) return {};
    const auto model = model_description::parse(declaration);
    const auto* value = model.find(lanes == 1U ? "drafter.decode.solo" : "drafter.decode.shared");
    if (!value) return {};
    const auto& row = std::get<Value::Table>(value->data);
    if (!device_matches(device, field<std::string>(row, "device"))) return {};
    const auto cap = field<std::int64_t>(row, "proposal_vocabulary_rows");
    if (!std::in_range<std::uint32_t>(cap))
        throw std::invalid_argument("MTP proposal vocabulary size is out of range");
    MtpDecodePolicy policy;
    policy.proposal_vocabulary_rows = static_cast<std::uint32_t>(cap);
    if (row.contains("proposal_quant")) {
        const auto& quant = field<std::string>(row, "proposal_quant");
        if (quant != "q4_0") throw std::invalid_argument("unsupported MTP proposal quant: " + quant);
        policy.proposal_q4_0 = true;
    }
    policy.group_by_depth = field<bool>(row, "group_by_depth");
    policy.require_width_identity = field<bool>(row, "require_width_identity");
    if (row.contains("confidence_cut")) {
        const auto cut = field<double>(row, "confidence_cut");
        if (!(cut >= 0.0 && cut <= 1.0))
            throw std::invalid_argument("MTP confidence cut is outside [0, 1]");
        policy.confidence_cut = static_cast<float>(cut);
    }
    if (row.contains("depth1_confidence_cut")) {
        const auto cut = field<double>(row, "depth1_confidence_cut");
        if (!(cut >= 0.0 && cut <= 1.0))
            throw std::invalid_argument("MTP depth-1 confidence cut is outside [0, 1]");
        policy.depth1_confidence_cut = static_cast<float>(cut);
    }
    return policy;
}

std::string_view mtp_decode_declaration(std::string_view model) noexcept {
    for (const auto& entry : detail::mtp_model_declarations)
        if (entry.model == model) return entry.toml;
    return {};
}

MtpDecodePolicy flash_mtp_decode_policy(std::string_view device, std::uint32_t lanes, bool greedy, bool requested) {
    return mtp_decode_policy(mtp_decode_declaration("qwen3.8-flash-next"), device, lanes, greedy, requested);
}

std::vector<std::uint32_t> mtp_proposal_vocabulary(std::span<const std::uint32_t> ranked,
    std::uint32_t vocabulary, std::uint32_t cap) {
    std::vector<std::uint32_t> result;
    if (!cap) return result;
    result.reserve(std::min<std::size_t>(ranked.size(), cap));
    std::vector<bool> seen(vocabulary);
    for (const auto id : ranked) {
        if (id >= vocabulary || seen[id]) continue;
        seen[id] = true;
        result.push_back(id);
        if (result.size() == cap) break;
    }
    return result;
}

MtpVerifyWidthProof read_mtp_verify_width_proof(const char* path) {
    MtpVerifyWidthProof proof{};
    if (!path || !*path) return proof;
    std::ifstream input(path);
    std::string schema;
    if (!(input >> schema) || schema != mtp_verify_proof_schema)
        throw std::invalid_argument("invalid MTP verify width proof schema");
    std::string width, key;
    while (input >> width) {
        const auto index = width_index(width == "4" ? 4U : width == "8" ? 8U : 0U);
        if (!index || !proof[*index].empty() || !(input >> key) || key.size() != 64U ||
            key.find_first_not_of("0123456789abcdef") != std::string::npos)
            throw std::invalid_argument("invalid MTP verify width proof row");
        proof[*index] = key;
    }
    if (!input.eof()) throw std::invalid_argument("could not read MTP verify width proof");
    return proof;
}

bool mtp_verify_width_admitted(std::uint32_t rows, std::string_view identity,
    const MtpVerifyWidthProof& proof) noexcept {
    if (rows == 1U || rows == 2U) return true;
    const auto index = width_index(rows);
    return index && !identity.empty() && proof[*index] == identity;
}

}  // namespace strix::spec
