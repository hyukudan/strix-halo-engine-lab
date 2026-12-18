#pragma once

#include <stdexcept>
#include <string>
#include <string_view>

// Tier names are shared by low-level admission policies and profile receipts.
namespace strix::profile {

enum class Name : unsigned { standard = 0, fast = 1, quality = 2, turbo = 3 };  // `standard` prints as "default"
inline const char* name(Name value) {
    switch (value) {
    case Name::standard: return "default";
    case Name::fast: return "fast";
    case Name::quality: return "quality";
    case Name::turbo: return "turbo";
    }
    return "unknown";
}

// Tier words: exact | fast | turbo; `exact` is the default column (spelled "default" in receipts, kept as an alias).
inline Name parse(std::string_view value) {
    if (value == "default" || value == "exact") return Name::standard;
    if (value == "fast") return Name::fast;
    if (value == "quality") return Name::quality;
    if (value == "turbo") return Name::turbo;
    throw std::invalid_argument("--profile must be exact (default), fast, quality or turbo (got '" + std::string(value) + "')");
}

}  // namespace strix::profile
