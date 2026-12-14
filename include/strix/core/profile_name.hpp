#pragma once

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

}  // namespace strix::profile
