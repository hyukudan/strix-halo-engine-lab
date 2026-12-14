#pragma once

#include "strix/env_flags.hpp"
#include "strix/qwen_model_description.hpp"
#include "strix/levers.hpp"

#include <cstdio>
#include <cstdlib>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>

namespace strix::qwen_description {

inline std::optional<model_description::ModelDescription> refuse_unless_described(
    const strix::ModelContract& baked, const strix::gguf::FileInfo& info) {
    if (const char* check = ::strix::levers::raw("STRIX_QWEN_MODEL_DESCRIPTION_CHECK"); check && std::string_view(check) == "0")
        return std::nullopt;
    try {
        // The returned keys describe coverage; mismatches are reported by exception.
        (void)assert_gguf_matches(baked, info);
        if (const char* path = ::strix::levers::raw("STRIX_QWEN_MODEL_DESCRIPTION")) {
            auto description = model_description::load(path);
            assert_matches(baked, description);
            return description;
        }
    } catch (const std::exception& error) {
        std::string mismatches = error.what();
        for (const std::string_view prefix : {"Qwen GGUF metadata refused:", "Qwen model description refused:"}) {
            if (mismatches.starts_with(prefix)) {
                mismatches.erase(0, prefix.size());
                break;
            }
        }
        if (mismatches.starts_with("\n  ")) mismatches.erase(0, 3);
        for (auto pos = mismatches.find("\n  "); pos != std::string::npos; pos = mismatches.find("\n  ", pos + 2))
            mismatches.replace(pos, 3, "; ");
        throw std::runtime_error("model description mismatch: " + mismatches);
    }
    return std::nullopt;
}

// The run's contract from the GGUF header: Flash Next unless the header names another described contract, which
// is admitted by the HIP default list (qwen4-35b-a3b) or through STRIX_QWEN_DESCRIBED_MODELS. A non-default
// contract, or any run with the switch set, prints one startup receipt line on stderr.
inline strix::ModelContract resolve_described_model(const strix::gguf::FileInfo& info,
    std::uint64_t native_positions = RotaryDescriptor::original_max) {
    auto model = resolve_gguf_contract(info);
    // Recheck the execution header even if the optional description audit is
    // disabled. A different file cannot inherit a larger preflight extent.
    if (native_positions > RotaryDescriptor::original_max && verified_native_positions(info) != native_positions)
        throw std::invalid_argument("native rotary context differs from the preflight checkpoint");
    const char* admitted = strix::envcfg::lookup_unrecorded("STRIX_QWEN_DESCRIBED_MODELS");
    if (const auto refusal = strix::admit_described_qwen_contract(model, admitted); !refusal.empty())
        throw std::invalid_argument(refusal);
    if (!model.is_qwen38_flash_next() || (admitted && *admitted))
        std::fprintf(stderr, "%s\n", strix::described_qwen_contract_receipt(model).c_str());
    return model;
}

} // namespace strix::qwen_description
