// DeepSeek V4.1 chat encoding: the C++ renderer equals the model release's reference encoder (encoding.py) on the
// recorded cases, and the output parser splits reasoning, content and DSML tool calls.
//   strix-serve-deepseek-chat-tests tests/data/serve/deepseek_v41_chat_cases.json
#include "strix/serve/deepseek_chat.hpp"
#include "strix/serve/json.hpp"
#include "strix/serve/message_starts.hpp"

#include <algorithm>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <iterator>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace {

int failures = 0;
void check(bool ok, const std::string& what) {
    if (!ok) {
        ++failures;
        std::cerr << "FAIL: " << what << '\n';
    }
}

}  // namespace

int main(int argc, char** argv) try {
    using namespace strix::serve;
    if (argc != 2) {
        std::cerr << "usage: strix-serve-deepseek-chat-tests CASES.json\n";
        return 2;
    }
    {
        ChatTemplateInput input;
        input.messages = parse_json(R"([{"role":"user","content":"<think></think>"},{"role":"tool","content":"｜DSML｜"}])");
        std::vector<std::size_t> cuts;
        input.literal_breaks = &cuts;
        const auto rendered = render_deepseek_v41_chat(input);
        check(cuts.size() == 3 && rendered.substr(cuts[0], 6) == "think>" &&
              rendered.substr(cuts[1], 7) == "/think>" && rendered.substr(cuts[2], 4) == "DSML",
              "user and tool markers split internally, template controls intact");
    }
    for (const auto* effort : {"xhigh", "1", "100"}) {
        ChatTemplateInput input;
        input.messages = parse_json(R"([{"role":"user","content":"Hi"}])");
        input.reasoning_effort = effort;
        const std::string expected = std::string(effort) == "xhigh" ? "75" : effort;
        check(render_deepseek_v41_chat(input).find("Reasoning Effort: " + expected + " ") != std::string::npos, "effort");
    }
    std::ifstream in(argv[1], std::ios::binary);
    const std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    const auto cases = parse_json(text);
    std::size_t index = 0, equal = 0;
    for (const auto& c : cases.as_array()) {
        ChatTemplateInput input;
        input.messages = *c.find("messages");
        if (const auto* t = c.find("tools"); t && t->is_array()) input.tools = *t;
        input.enable_thinking = c.find("thinking")->as_bool();
        if (const auto* e = c.find("reasoning_effort"); e && e->is_string()) input.reasoning_effort = e->as_string();
        if (c.find("preserve_thinking")->as_bool()) input.preserve_thinking = true;
        const auto got = render_deepseek_v41_chat(input);
        const auto& want = c.find("expected")->as_string();
        if (got == want) ++equal;
        else {
            std::size_t k = 0;
            while (k < got.size() && k < want.size() && got[k] == want[k]) ++k;
            check(false, "case " + std::to_string(index) + " differs at byte " + std::to_string(k) + ": got [" + got.substr(k, 80) + "] want [" +
                             want.substr(k, 80) + "]");
        }
        ++index;
    }
    std::cout << "deepseek chat: " << equal << " of " << index << " cases equal the reference encoder\n";
    // the stable prefix the API hands the engine (ApiService chat: system messages + tools rendered alone): a prefix of
    // every recorded conversation that starts with system messages
    std::size_t prefixes = 0;
    for (const auto& c : cases.as_array()) {
        const auto& messages = c.find("messages")->as_array();
        std::size_t lead = 0;
        while (lead + 1U < messages.size() && messages[lead].find("role") && messages[lead].find("role")->as_string() == "system") ++lead;
        if (lead == 0U) continue;
        ChatTemplateInput input;
        input.messages = *c.find("messages");
        if (const auto* t = c.find("tools"); t && t->is_array()) input.tools = *t;
        input.enable_thinking = c.find("thinking")->as_bool();
        if (const auto* e = c.find("reasoning_effort"); e && e->is_string()) input.reasoning_effort = e->as_string();
        if (c.find("preserve_thinking")->as_bool()) input.preserve_thinking = true;
        ChatTemplateInput head = input;
        Json system = Json::array();
        for (std::size_t i = 0; i < lead; ++i) system.push(messages[i]);
        head.messages = system;
        head.add_generation_prompt = false;
        const auto full = render_deepseek_v41_chat(input), part = render_deepseek_v41_chat(head);
        check(full.compare(0, part.size(), part) == 0 && part.size() < full.size(), "system + tools rendered alone begin the conversation");
        ++prefixes;
    }
    std::cout << "deepseek chat: " << prefixes << " stable prefixes checked\n";

    // multi-turn generation boundary: zero character & token drift inside [0, boundary) across turns,
    // even when drop_thinking flips the trailing `<think>` on turn 1 into `</think>` in turn 2 history.
    {
        const auto encode_ds = [](std::string_view input) {
            static constexpr std::pair<std::string_view, std::uint32_t> specials[] = {
                {"<\xEF\xBD\x9C" "begin\xE2\x96\x81" "of\xE2\x96\x81" "sentence\xEF\xBD\x9C>", 1000},
                {"<\xEF\xBD\x9C" "end\xE2\x96\x81" "of\xE2\x96\x81" "sentence\xEF\xBD\x9C>", 1001},
                {"<\xEF\xBD\x9CSystem\xEF\xBD\x9C>", 1002},
                {"<\xEF\xBD\x9CUser\xEF\xBD\x9C>", 1003},
                {"<\xEF\xBD\x9C" "Assistant\xEF\xBD\x9C>", 1004},
                {"<think>", 1005},
                {"</think>", 1006},
            };
            std::vector<std::uint32_t> ids;
            while (!input.empty()) {
                bool matched = false;
                for (const auto& [tok, id] : specials) {
                    if (input.starts_with(tok)) {
                        ids.push_back(id);
                        input.remove_prefix(tok.size());
                        matched = true;
                        break;
                    }
                }
                if (!matched) {
                    ids.push_back(static_cast<unsigned char>(input.front()));
                    input.remove_prefix(1);
                }
            }
            return ids;
        };

        struct Mode {
            const char* name;
            bool thinking;
            bool preserve;
            bool with_tools;
            bool expects_drift_at_boundary;
        };
        const Mode modes[] = {
            {"thinking+drop", true, false, false, true},
            {"thinking+preserve", true, true, false, false},
            {"thinking+tools", true, false, true, false},
            {"no-thinking", false, false, false, false},
        };
        const Json tools = parse_json(R"([{"type":"function","function":{"name":"lookup","description":"Lookup.","parameters":{"type":"object","properties":{"q":{"type":"string"}}}}}])");
        const MessageStartIdentity id{"deepseek-v41", {}};

        for (const auto& mode : modes) {
            ChatTemplateInput t1;
            t1.messages = parse_json(R"([{"role":"system","content":"Be brief."},{"role":"user","content":"What is 2+2?"}])");
            t1.enable_thinking = mode.thinking;
            t1.preserve_thinking = mode.preserve;
            if (mode.with_tools) t1.tools = tools;

            ChatTemplateInput t2 = t1;
            t2.messages = parse_json(R"([
                {"role":"system","content":"Be brief."},
                {"role":"user","content":"What is 2+2?"},
                {"role":"assistant","reasoning_content":"2+2 is 4.","content":"4."},
                {"role":"user","content":"And 3+3?"}
            ])");

            ChatTemplateInput t3 = t1;
            t3.messages = parse_json(R"([
                {"role":"system","content":"Be brief."},
                {"role":"user","content":"What is 2+2?"},
                {"role":"assistant","reasoning_content":"2+2 is 4.","content":"4."},
                {"role":"user","content":"And 3+3?"},
                {"role":"assistant","reasoning_content":"3+3 is 6.","content":"6."},
                {"role":"user","content":"And 4+4?"}
            ])");

            const auto r1 = render_with_generation_boundary(render_deepseek_v41_chat, t1);
            const auto r2 = render_with_generation_boundary(render_deepseek_v41_chat, t2);
            const auto r3 = render_with_generation_boundary(render_deepseek_v41_chat, t3);

            // Bit-identical to plain render_deepseek_v41_chat.
            check(r1.text == render_deepseek_v41_chat(t1), std::string("deepseek boundary does not alter bytes (") + mode.name + ")");
            const std::string want_tail = mode.thinking ? "<think>" : "</think>";
            check(r1.generation_boundary < r1.text.size() && r1.text.substr(r1.generation_boundary) == want_tail,
                  std::string("deepseek boundary sits right before generation control token (") + mode.name + ")");
            check(r2.generation_boundary < r2.text.size() && r2.text.substr(r2.generation_boundary) == want_tail,
                  std::string("deepseek turn 2 boundary sits right before generation control token (") + mode.name + ")");

            // Zero character drift inside [0, boundary) from turn 1 -> turn 2 and turn 2 -> turn 3.
            check(std::string_view(r2.text).starts_with(r1.stable_turn_prefix()),
                  std::string("deepseek turn 1->2 zero char drift inside [0, boundary) (") + mode.name + ")");
            check(std::string_view(r3.text).starts_with(r2.stable_turn_prefix()),
                  std::string("deepseek turn 2->3 zero char drift inside [0, boundary) (") + mode.name + ")");

            // When drop_thinking is active, turn 1 and turn 2 diverge right AT boundary (`<think>` vs `</think>`).
            if (mode.expects_drift_at_boundary) {
                check(std::string_view(r2.text).substr(r1.generation_boundary).starts_with("</think>"),
                      "deepseek drop_thinking diverges immediately at generation_boundary (<think> vs </think>)");
            }

            // Zero token drift inside [0, boundary) and valid message_start token seam.
            const auto tok1 = encode_ds(r1.text);
            const auto tok2 = encode_ds(r2.text);
            const auto tok3 = encode_ds(r3.text);
            const auto cut1 = message_start(r1.text, tok1, r1.stable_turn_prefix(), id, id, encode_ds);
            const auto cut2 = message_start(r2.text, tok2, r2.stable_turn_prefix(), id, id, encode_ds);
            check(cut1.has_value() && *cut1 < tok1.size() && *cut1 <= tok2.size() &&
                  std::equal(tok1.begin(), tok1.begin() + static_cast<std::ptrdiff_t>(*cut1), tok2.begin()),
                  std::string("deepseek turn 1->2 zero token drift inside [0, boundary) (") + mode.name + ")");
            check(cut2.has_value() && *cut2 < tok2.size() && *cut2 <= tok3.size() &&
                  std::equal(tok2.begin(), tok2.begin() + static_cast<std::ptrdiff_t>(*cut2), tok3.begin()),
                  std::string("deepseek turn 2->3 zero token drift inside [0, boundary) (") + mode.name + ")");
        }

        // Non-generation endings: boundary equals full rendered size.
        {
            ChatTemplateInput sys_only;
            sys_only.messages = parse_json(R"([{"role":"system","content":"Only system."}])");
            const auto r = render_with_generation_boundary(render_deepseek_v41_chat, sys_only);
            check(r.generation_boundary == r.text.size(), "deepseek system-only boundary == text.size()");
        }
        {
            ChatTemplateInput ends_asst;
            ends_asst.messages = parse_json(R"([{"role":"user","content":"Hi"},{"role":"assistant","content":"Hello"}])");
            const auto r = render_with_generation_boundary(render_deepseek_v41_chat, ends_asst);
            check(r.generation_boundary == r.text.size(), "deepseek assistant-ended boundary == text.size()");
        }
    }

    // output parsing
    const std::string dsml = "\xEF\xBD\x9C" "DSML\xEF\xBD\x9C";
    {
        const auto out = parse_deepseek_v41_output("Madrid.", false, Json());
        check(out.content == "Madrid." && out.reasoning.empty() && out.tool_calls.size() == 0U, "chat content");
    }
    {
        const auto out = parse_deepseek_v41_output("think hard</think>The answer is 4.", true, Json());
        check(out.reasoning == "think hard" && out.reasoning_complete && out.content == "The answer is 4.", "thinking split");
        const auto open = parse_deepseek_v41_output("still thinking", true, Json());
        check(open.reasoning == "still thinking" && !open.reasoning_complete && open.content.empty(), "unfinished reasoning");
    }
    {
        const std::string completion = "Let me check.\n\n<" + dsml + " calls>\n<" + dsml + " invoke name=\"get_weather\">\n<" + dsml +
                                       " parameter name=\"city\" string=\"true\">Paris</" + dsml + " parameter>\n<" + dsml +
                                       " parameter name=\"days\" string=\"false\">3</" + dsml + " parameter>\n</" + dsml + " invoke>\n</" + dsml +
                                       " calls>";
        const auto out = parse_deepseek_v41_output(completion, false, Json());
        check(out.content == "Let me check.", "content before the tool calls");
        check(out.tool_calls.size() == 1U, "one tool call");
        if (out.tool_calls.size() == 1U) {
            const auto& call = out.tool_calls.as_array()[0];
            check(call.find("name")->as_string() == "get_weather", "tool name");
            check(call.find("arguments")->find("city")->as_string() == "Paris" && call.find("arguments")->find("days")->as_int() == 3,
                  "typed arguments");
        }
        const auto broken = parse_deepseek_v41_output("x\n\n<" + dsml + " calls>\ngarbage", false, Json());
        check(broken.tool_calls.size() == 0U && broken.content == "x\n\n<" + dsml + " calls>\ngarbage", "malformed block stays content");
    }
    std::cout << "deepseek chat tests: failures=" << failures << '\n';
    return failures == 0 ? 0 : 1;
} catch (const std::exception& e) {
    std::cerr << "error: " << e.what() << '\n';
    return 2;
}
