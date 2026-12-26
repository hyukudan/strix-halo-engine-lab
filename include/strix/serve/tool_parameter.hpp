#pragma once
#include "strix/serve/json.hpp"

namespace strix::serve {
Json tool_parameter(const Json& tools, const std::string& function,
                    const std::string& key, const std::string& value);
} // namespace strix::serve
