#include "strix/tokenizer/tekken.hpp"
#include <algorithm>
#include <sstream>
#include <stdexcept>
using strix::tokenizer::Tekken;
namespace {
void check(bool ok) {
    if (!ok)
        throw std::runtime_error("Tekken check failed");
}
void exercise(const Tekken &t) {
    check(t.special("[IMG]") == 10 && t.special("[IMG_BREAK]") == 12 && t.special("[IMG_END]") == 13);
    check(t.decode(Tekken::Tokens{10, 12, 13}) == "[IMG][IMG_BREAK][IMG_END]");
    check(t.decode(Tekken::Tokens{10, 12, 13}, false).empty());
    std::string text = "Hello \xc3\xa9 \xe4\xb8\xad \xf0\x9f\x8c\x8d [IMG]";
    auto ids = t.encode(text);
    check(t.decode(ids) == text && std::find(ids.begin(), ids.end(), 10) == ids.end());
    check(t.chat("Hi") == t.chat("Hi", "high"));
    for (auto tier : {"low", "medium", "high", "max"}) {
        auto prompt = t.chat("Hi", tier);
        check(prompt.front() == 1 && t.decode(prompt).find(tier) != std::string::npos);
    }
    try {
        t.chat("Hi", "invalid");
        check(false);
    } catch (const std::invalid_argument &) {
    }
}
} // namespace
int main(int argc, char **argv) {
    std::ostringstream out;
    out << R"({"config":{"version":"v6","default_vocab_size":273,"default_num_special_tokens":16,"pattern":"[a-z]+|."},"special_tokens":[)";
    for (auto [id, name] : {std::pair{1, "<s>"},
                            {3, "[INST]"},
                            {4, "[/INST]"},
                            {10, "[IMG]"},
                            {12, "[IMG_BREAK]"},
                            {13, "[IMG_END]"}})
        out << (id == 1 ? "" : ",") << R"({"rank":)" << id << R"(,"token_str":")" << name << "\"}";
    out << R"(],"vocab":[)";
    std::string chars = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    for (unsigned i = 0; i < 256; ++i)
        out << R"({"rank":)" << i << R"(,"token_bytes":")" << chars[i / 4] << chars[(i % 4) * 16] << "==\"},";
    out << R"({"rank":256,"token_bytes":"YWI="}]})";
    auto tiny = Tekken::from_json(out.str());
    exercise(tiny);
    check(tiny.encode("abc") == Tekken::Tokens{272, 115});
    if (argc > 1) {
        Tekken real(argv[1]);
        check(real.size() == 262144);
        exercise(real);
        check(real.encode("hello") == Tekken::Tokens{35909});
        check(real.encode("The capital of France is") == Tekken::Tokens{2599, 9056, 1398, 10188, 1460});
        check(real.decode(Tekken::Tokens{13125}) == " Paris");
        check(real.decode(real.chat("Hi")) ==
              R"(<s>[MODEL_SETTINGS]{"reasoning_effort": "high"}[/MODEL_SETTINGS][INST]Hi[/INST])");
    }
}
