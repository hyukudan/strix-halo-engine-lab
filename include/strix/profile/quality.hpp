#pragma once

#include <string>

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

// A native quality column can carry a distinct pack. A fallback has EXACT
// arithmetic. A model preset has already projected its exact/fast base.
[[nodiscard]] constexpr Name arithmetic_base(Name tier) noexcept {
    return tier == Name::quality ? Name::standard : tier;
}

struct ProfileContract {
    Name requested;
    Name base;
    enum class Depth { none, native, unbound, adapter };
    Depth depth = Depth::none;
    bool expanded_width = false;

    [[nodiscard]] const char* requested_word() const {
        return requested == Name::standard ? "exact" : name(requested);
    }
    [[nodiscard]] const char* base_word() const {
        return base == Name::standard ? "exact" : name(base);
    }
    [[nodiscard]] bool reports_quality() const {
        return requested == Name::quality || depth != Depth::none || expanded_width;
    }
    [[nodiscard]] const char* quality_json() const {
        if (expanded_width)
            return R"({"intervention":"moe-width","effective":true,"reason":"explicit-width","qualification":"pending"})";
        if (depth == Depth::adapter)
            return R"({"intervention":"loop","effective":true,"reason":"depth-adapter","qualification":"pending"})";
        if (depth == Depth::unbound)
            return R"({"intervention":"loop","effective":false,"reason":"depth-binding-unavailable"})";
        if (depth == Depth::native)
            return R"({"intervention":"none","effective":false,"reason":"native-depth"})";
        if (base == Name::quality)
            return R"({"intervention":"native-pack","effective":true,"reason":"native-quality-column"})";
        return R"({"intervention":"none","effective":false,"reason":"no-quality-rows"})";
    }

    // The host resolver has no JSON dependency. All words are closed enums.
    [[nodiscard]] std::string fields() const {
        std::string out = std::string(",\"profile_requested\":\"") + requested_word() +
                          "\",\"arithmetic_base\":\"" + base_word() + "\"";
        if (reports_quality())
            out += std::string(",\"quality\":") + quality_json();
        return out;
    }

    [[nodiscard]] std::string receipt_line() const {
        return "profile-contract {" + fields().substr(1) + "}";
    }
};

}  // namespace strix::profile
