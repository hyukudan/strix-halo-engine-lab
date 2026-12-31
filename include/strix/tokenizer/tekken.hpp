#pragma once
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <vector>
namespace strix::tokenizer {
class Tekken {
    Tekken() = default;
    struct Data;
    std::shared_ptr<const Data> data;

  public:
    using Id = std::uint32_t;
    using Tokens = std::vector<Id>;
    static constexpr Id image = 10, image_break = 12, image_end = 13;
    explicit Tekken(const std::string &path);
    static Tekken from_json(std::string_view json);
    std::size_t size() const;
    bool is_special(Id id) const;
    Id special(std::string_view name) const;
    // Ordinary text never injects control IDs.
    Tokens encode(std::string_view text) const;
    std::string decode(std::span<const Id> tokens, bool keep_special = true) const;
    Tokens chat(std::string_view user, std::string_view effort = "high",
                std::string_view tools_json = {}) const;
};
} // namespace strix::tokenizer
