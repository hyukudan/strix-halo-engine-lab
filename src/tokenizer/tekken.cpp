#include "strix/tokenizer/tekken.hpp"
#include "strix/serve/json.hpp"
#include "strix/serve/media.hpp"
#include <fstream>
#include <iterator>
#include <stdexcept>
#include <unordered_map>
#define PCRE2_CODE_UNIT_WIDTH 8
#include <pcre2.h>
namespace strix::tokenizer {
namespace {
const serve::Json &field(const serve::Json &x, const char *key) {
    auto p = x.find(key);
    if (!p)
        throw std::invalid_argument(std::string("missing Tekken field ") + key);
    return *p;
}
} // namespace
struct Tekken::Data {
    std::unique_ptr<pcre2_code, decltype(&pcre2_code_free)> pattern{nullptr, pcre2_code_free};
    std::vector<std::string> pieces;
    std::unordered_map<std::string, Id> controls, ranks;
    Id offset{};
    bool settings{};
};
Tekken::Tekken(const std::string &path) {
    std::ifstream in(path, std::ios::binary);
    if (!in)
        throw std::runtime_error("cannot open Tekken asset");
    *this = from_json(std::string(std::istreambuf_iterator<char>(in), {}));
}
Tekken Tekken::from_json(std::string_view json) {
    auto root = serve::parse_json_unique(json);
    auto &config = field(root, "config");
    auto &version = field(config, "version").as_string();
    auto d = std::make_shared<Data>();
    d->settings = version == "v15";
    if (!d->settings && version != "v6")
        throw std::invalid_argument("unsupported Tekken version");
    auto count = field(config, "default_vocab_size").as_int(),
         offset = field(config, "default_num_special_tokens").as_int();
    auto &vocab = field(root, "vocab").as_array();
    if (offset <= image_end || count < offset || count > UINT32_MAX || count - offset < 256 ||
        static_cast<std::size_t>(count - offset) > vocab.size())
        throw std::invalid_argument("Tekken vocabulary size");
    d->offset = static_cast<Id>(offset);
    d->pieces.resize(static_cast<std::size_t>(count));
    for (auto &row : field(root, "special_tokens").as_array()) {
        auto id = field(row, "rank").as_int();
        auto &name = field(row, "token_str").as_string();
        if (id < 0 || id >= offset || name.empty() || !d->pieces[static_cast<Id>(id)].empty() ||
            !d->controls.emplace(name, static_cast<Id>(id)).second)
            throw std::invalid_argument("invalid control rank");
        d->pieces[static_cast<Id>(id)] = name;
    }
    for (Id i = 0; i < d->offset; ++i)
        if (d->pieces[i].empty())
            d->pieces[i] = "<SPECIAL_" + std::to_string(i) + ">";
    for (Id i = d->offset; i < count; ++i) {
        auto rank = i - d->offset;
        auto &row = vocab[rank];
        auto bytes = serve::media::decode_base64(field(row, "token_bytes").as_string(), 1U << 20);
        if (field(row, "rank").as_int() != rank || bytes.empty() ||
            (rank < 256 && (bytes.size() != 1 || static_cast<unsigned char>(bytes[0]) != rank)) ||
            !d->ranks.emplace(bytes, i).second)
            throw std::invalid_argument("invalid byte rank");
        d->pieces[i] = std::move(bytes);
    }
    auto &pattern = field(config, "pattern").as_string();
    int error;
    PCRE2_SIZE pos;
    d->pattern.reset(pcre2_compile(reinterpret_cast<PCRE2_SPTR>(pattern.data()), pattern.size(),
                                   PCRE2_UTF | PCRE2_UCP, &error, &pos, nullptr));
    if (!d->pattern)
        throw std::invalid_argument("invalid Tekken pattern");
    Tekken result;
    result.data = d;
    if (result.special("[IMG]") != image || result.special("[IMG_BREAK]") != image_break ||
        result.special("[IMG_END]") != image_end)
        throw std::invalid_argument("image control mismatch");
    return result;
}
bool Tekken::is_special(Id id) const {
    return id < data->offset;
}
std::size_t Tekken::size() const {
    return data->pieces.size();
}
Tekken::Id Tekken::special(std::string_view name) const {
    return data->controls.at(std::string(name));
}
Tekken::Tokens Tekken::encode(std::string_view text) const {
    Tokens result;
    std::unique_ptr<pcre2_match_data, decltype(&pcre2_match_data_free)> match(
        pcre2_match_data_create_from_pattern(data->pattern.get(), nullptr), pcre2_match_data_free);
    if (!match)
        throw std::bad_alloc();
    for (std::size_t start = 0; start < text.size();) {
        int rc = pcre2_match(data->pattern.get(), reinterpret_cast<PCRE2_SPTR>(text.data()), text.size(),
                             start, PCRE2_ANCHORED | (start ? PCRE2_NO_UTF_CHECK : 0U), match.get(), nullptr);
        auto end = pcre2_get_ovector_pointer(match.get());
        if (rc < 1 || end[1] <= start)
            throw std::invalid_argument("unmatched Tekken input");
        std::string piece(text.substr(start, end[1] - start));
        start = end[1];
        if (auto it = data->ranks.find(piece); it != data->ranks.end()) {
            result.push_back(it->second);
            continue;
        }
        // Merge the lowest-ranked adjacent pair, breaking ties left to right.
        auto first = result.size();
        for (unsigned char c : piece)
            result.push_back(data->offset + c);
        for (;;) {
            Id best = UINT32_MAX;
            std::size_t at = 0;
            for (auto i = first; i + 1 < result.size(); ++i) {
                auto it = data->ranks.find(data->pieces[result[i]] + data->pieces[result[i + 1]]);
                if (it != data->ranks.end() && it->second < best) {
                    best = it->second;
                    at = i;
                }
            }
            if (best == UINT32_MAX)
                break;
            result[at] = best;
            result.erase(result.begin() + static_cast<std::ptrdiff_t>(at + 1));
        }
    }
    return result;
}
std::string Tekken::decode(std::span<const Id> tokens, bool keep) const {
    std::string text;
    for (auto id : tokens)
        if (keep || id >= data->offset)
            text += data->pieces.at(id);
    return text;
}
Tekken::Tokens Tekken::chat(std::string_view user, std::string_view effort, std::string_view tools) const {
    if (effort != "low" && effort != "medium" && effort != "high" && effort != "max")
        throw std::invalid_argument("reasoning effort");
    Tokens ids{special("<s>")};
    auto append = [&](std::string_view text) {
        auto t = encode(text);
        ids.insert(ids.end(), t.begin(), t.end());
    };
    if (!tools.empty()) {
        ids.push_back(special("[AVAILABLE_TOOLS]"));
        append(tools);
        ids.push_back(special("[/AVAILABLE_TOOLS]"));
    }
    if (data->settings) {
        ids.push_back(special("[MODEL_SETTINGS]"));
        append("{\"reasoning_effort\": \"" + std::string(effort) + "\"}");
        ids.push_back(special("[/MODEL_SETTINGS]"));
    }
    ids.push_back(special("[INST]"));
    append(user);
    ids.push_back(special("[/INST]"));
    if (!data->settings)
        append("[REASONING_EFFORT:" + std::string(effort) + "]");
    return ids;
}
} // namespace strix::tokenizer
