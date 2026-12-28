// Host tests of the serving front end: JSON, chat template (against Jinja renderings of the
// model's template), assistant output parsing, pre-tokenizer and streaming UTF-8 decoding.
// usage: strix-serve-frontend-tests CASES.json [MODEL.gguf]
#include "strix/serve/bpe_tokenizer.hpp"
#include "strix/serve/chat_template.hpp"
#include "strix/serve/json.hpp"
#include "strix/serve/message_starts.hpp"
#include "strix/serve/tool_call_stream.hpp"

#include <algorithm>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <iterator>
#include <sstream>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace {
using namespace strix::serve;
int failures = 0;
void check(bool ok, const std::string& what) {
    if (!ok) { ++failures; std::cerr << "FAIL: " << what << '\n'; }
}
std::string read_file(const char* path) {
    std::ifstream file(path, std::ios::binary);
    if (!file) throw std::runtime_error(std::string("cannot read ") + path);
    return {std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>()};
}

void json_tests() {
    check(parse_json("\"\xff\"").as_string() == "\xff", "legacy JSON preserves raw bytes");
    check(parse_json(R"("\ud800")").as_string() == "\xef\xbf\xbd", "legacy JSON replaces lone surrogate");
    check(parse_json(R"("\udfff")").as_string() == "\xef\xbf\xbd", "legacy JSON replaces lone low surrogate");
    const auto value = parse_json(R"({"b":1,"a":[true,false,null,-2.5e3,"x\"\\\n\u00e9\ud83d\ude00"],"b":2})");
    check(value.as_object().size() == 2U && value.as_object()[0].first == "b", "JSON keeps first key position");
    check(value.find("b")->as_int() == 2, "JSON duplicate key keeps the last value");
    check(value.dump() == "{\"b\":2,\"a\":[true,false,null,-2.5e3,\"x\\\"\\\\\\n\xC3\xA9\xF0\x9F\x98\x80\"]}", "JSON compact dump");
    check(value.dump_spaced() == "{\"b\": 2, \"a\": [true, false, null, -2.5e3, \"x\\\"\\\\\\n\xC3\xA9\xF0\x9F\x98\x80\"]}",
        "JSON spaced dump");
    for (const char* bad : {"", "{", "[1,]", "{\"a\" 1}", "01", "\"\\x\"", "tru", "1 2", "\"a\nb\""}) {
        bool thrown = false;
        try { (void)parse_json(bad); } catch (const JsonError&) { thrown = true; }
        check(thrown, std::string("JSON rejects ") + bad);
    }
    check(parse_json("123456789012").as_int() == 123456789012LL, "JSON integer");
    check(Json(std::string("\x01")).dump() == "\"\\u0001\"", "JSON control escape");
}

void template_tests(const char* cases_path) {
    const auto cases = parse_json(read_file(cases_path));
    unsigned passed = 0;
    for (const auto& c : cases.as_array()) {
        ChatTemplateInput input;
        input.messages = *c.find("messages");
        if (const auto* tools = c.find("tools")) input.tools = *tools;
        if (const auto* v = c.find("add_generation_prompt")) input.add_generation_prompt = v->as_bool();
        if (const auto* v = c.find("enable_thinking")) input.enable_thinking = v->as_bool();
        if (const auto* v = c.find("preserve_thinking")) input.preserve_thinking = v->as_bool();
        if (const auto* v = c.find("reasoning_effort")) input.reasoning_effort = v->as_string();
        const auto rendered = render_chat_template(input);
        const auto& expected = c.find("expected")->as_string();
        if (rendered == expected) { ++passed; continue; }
        std::size_t at = 0;
        while (at < rendered.size() && at < expected.size() && rendered[at] == expected[at]) ++at;
        check(false, "chat template case " + c.find("name")->as_string() + " differs at byte " + std::to_string(at) +
            ": ours [" + rendered.substr(at, 60) + "] expected [" + expected.substr(at, 60) + "]");
    }
    std::cout << "chat template: " << passed << " of " << cases.size() << " cases equal the Jinja renderings\n";
    // A JSON-string arguments field is parsed into the same object.
    ChatTemplateInput a, b;
    a.messages = parse_json(R"([{"role":"user","content":"x"},{"role":"assistant","content":"","tool_calls":[{"function":{"name":"f","arguments":{"k":"v","n":2}}}]}])");
    b.messages = parse_json(R"([{"role":"user","content":"x"},{"role":"assistant","content":"","tool_calls":[{"function":{"name":"f","arguments":"{\"k\":\"v\",\"n\":2}"}}]}])");
    check(render_chat_template(a) == render_chat_template(b), "string tool arguments render as the parsed object");
    bool thrown = false;
    try {
        ChatTemplateInput image;
        image.messages = parse_json(R"([{"role":"user","content":[{"type":"image_url","image_url":{"url":"x"}}]}])");
        (void)render_chat_template(image);
    } catch (const ChatTemplateError&) { thrown = true; }
    check(thrown, "image content is rejected");
    thrown = false;
    try { ChatTemplateInput late; late.messages = parse_json(R"([{"role":"user","content":"a"},{"role":"system","content":"b"}])");
          (void)render_chat_template(late); } catch (const ChatTemplateError&) { thrown = true; }
    check(thrown, "system message after the start is rejected");

    // Multi-turn generation boundary: zero character & token drift inside [0, boundary) across turns
    // for all thinking / preserve_thinking combinations (`<think>\n` vs `<think>\n\n</think>\n\n` vs stripped reasoning).
    {
        const auto encode_qwen = [](std::string_view text) {
            static constexpr std::pair<std::string_view, std::uint32_t> words[] = {
                {"<|im_start|>", 1000}, {"<|im_end|>", 1001}, {"<think>", 1002}, {"</think>", 1003}, {"\n\n", 300}};
            std::vector<std::uint32_t> ids;
            while (!text.empty()) {
                bool matched = false;
                for (const auto& [tok, id] : words) {
                    if (text.starts_with(tok)) {
                        ids.push_back(id);
                        text.remove_prefix(tok.size());
                        matched = true;
                        break;
                    }
                }
                if (!matched) {
                    ids.push_back(static_cast<unsigned char>(text.front()));
                    text.remove_prefix(1);
                }
            }
            return ids;
        };

        struct Mode {
            const char* name;
            bool thinking;
            bool preserve;
        };
        const Mode modes[] = {
            {"thinking+preserve", true, true},
            {"thinking+drop", true, false},
            {"no-thinking+preserve", false, true},
            {"no-thinking+drop", false, false},
        };
        const MessageStartIdentity id{"qwen3.8", {}};

        for (const auto& mode : modes) {
            ChatTemplateInput t1;
            t1.messages = parse_json(R"([{"role":"system","content":"You add numbers."},{"role":"user","content":"What is 2+2?"}])");
            t1.enable_thinking = mode.thinking;
            t1.preserve_thinking = mode.preserve;

            ChatTemplateInput t2 = t1;
            t2.messages = parse_json(R"([
                {"role":"system","content":"You add numbers."},
                {"role":"user","content":"What is 2+2?"},
                {"role":"assistant","reasoning_content":"2+2=4","content":"4."},
                {"role":"user","content":"And 3+3?"}
            ])");

            ChatTemplateInput t3 = t1;
            t3.messages = parse_json(R"([
                {"role":"system","content":"You add numbers."},
                {"role":"user","content":"What is 2+2?"},
                {"role":"assistant","reasoning_content":"2+2=4","content":"4."},
                {"role":"user","content":"And 3+3?"},
                {"role":"assistant","reasoning_content":"3+3=6","content":"6."},
                {"role":"user","content":"And 4+4?"}
            ])");

            const auto r1 = render_with_generation_boundary(render_chat_template, t1);
            const auto r2 = render_with_generation_boundary(render_chat_template, t2);
            const auto r3 = render_with_generation_boundary(render_chat_template, t3);

            check(r1.text == render_chat_template(t1), std::string("qwen boundary does not alter bytes (") + mode.name + ")");
            const std::string want_tail = mode.thinking
                ? std::string("<think>\n")
                : std::string("<think>\n\n</think>") + std::string(thinking_answer_separator);
            check(r1.generation_boundary < r1.text.size() && r1.text.substr(r1.generation_boundary) == want_tail,
                  std::string("qwen turn 1 boundary sits right before generation thinking suffix (") + mode.name + ")");
            check(r2.generation_boundary < r2.text.size() && r2.text.substr(r2.generation_boundary) == want_tail,
                  std::string("qwen turn 2 boundary sits right before generation thinking suffix (") + mode.name + ")");

            // Zero character drift inside [0, boundary) across turns.
            check(std::string_view(r2.text).starts_with(r1.stable_turn_prefix()),
                  std::string("qwen turn 1->2 zero char drift inside [0, boundary) (") + mode.name + ")");
            check(std::string_view(r3.text).starts_with(r2.stable_turn_prefix()),
                  std::string("qwen turn 2->3 zero char drift inside [0, boundary) (") + mode.name + ")");

            // When preserve_thinking is false, turn 1 has `<think>...` while turn 2 has assistant content right at boundary.
            if (!mode.preserve) {
                check(std::string_view(r2.text).substr(r1.generation_boundary).starts_with("4."),
                      std::string("qwen drop-thinking diverges immediately at generation_boundary (") + mode.name + ")");
            }

            // Zero token drift inside [0, boundary) and valid message_start token seam.
            const auto tok1 = encode_qwen(r1.text);
            const auto tok2 = encode_qwen(r2.text);
            const auto tok3 = encode_qwen(r3.text);
            const auto cut1 = message_start(r1.text, tok1, r1.stable_turn_prefix(), id, id, encode_qwen);
            const auto cut2 = message_start(r2.text, tok2, r2.stable_turn_prefix(), id, id, encode_qwen);
            check(cut1.has_value() && *cut1 < tok1.size() && *cut1 <= tok2.size() &&
                  std::equal(tok1.begin(), tok1.begin() + static_cast<std::ptrdiff_t>(*cut1), tok2.begin()),
                  std::string("qwen turn 1->2 zero token drift inside [0, boundary) (") + mode.name + ")");
            check(cut2.has_value() && *cut2 < tok2.size() && *cut2 <= tok3.size() &&
                  std::equal(tok2.begin(), tok2.begin() + static_cast<std::ptrdiff_t>(*cut2), tok3.begin()),
                  std::string("qwen turn 2->3 zero token drift inside [0, boundary) (") + mode.name + ")");
        }

        // add_generation_prompt == false: boundary equals full rendered size.
        ChatTemplateInput no_gen;
        no_gen.messages = parse_json(R"([{"role":"user","content":"Hi"}])");
        no_gen.add_generation_prompt = false;
        const auto r = render_with_generation_boundary(render_chat_template, no_gen);
        check(r.generation_boundary == r.text.size(), "qwen add_generation_prompt=false boundary == text.size()");
    }
}

void output_tests() {
    const auto tools = parse_json(R"([{"type":"function","function":{"name":"get_weather","parameters":{"type":"object",
        "properties":{"city":{"type":"string"},"days":{"type":"integer"},"opts":{"type":"object"}}}}}])");
    const auto out = parse_assistant_output("Let me check.\n</think>\n\nSure.\n\n<tool_call>\n<function=get_weather>\n"
        "<parameter=city>\n42\n</parameter>\n<parameter=days>\n3\n</parameter>\n<parameter=opts>\n{\"u\": \"c\"}\n</parameter>\n"
        "</function>\n</tool_call>\n<tool_call>\n<function=get_weather>\n<parameter=city>\nOslo\nNorth\n</parameter>\n</function>\n</tool_call>",
        true, tools);
    check(out.reasoning == "Let me check." && out.reasoning_complete, "reasoning before </think>");
    check(out.content == "Sure.", "content before the first tool call");
    check(out.tool_calls.size() == 2U, "two tool calls");
    if (out.tool_calls.size() == 2U) {
        const auto& args = *out.tool_calls.as_array()[0].find("arguments");
        check(args.find("city")->is_string() && args.find("city")->as_string() == "42", "string parameter stays text");
        check(args.find("days")->is_number() && args.find("days")->as_int() == 3, "integer parameter is typed");
        check(args.find("opts")->is_object(), "object parameter is parsed");
        check(out.tool_calls.as_array()[1].find("arguments")->find("city")->as_string() == "Oslo\nNorth", "multi-line value");
    }
    const auto plain = parse_assistant_output("Just text.\n", false, Json());
    check(plain.content == "Just text." && plain.reasoning.empty() && plain.tool_calls.size() == 0U, "no thinking, no tools");
    const auto partial = parse_assistant_output("still thinking", true, Json());
    check(!partial.reasoning_complete && partial.reasoning == "still thinking" && partial.content.empty(), "unterminated reasoning");
}

void tool_stream_tests() {
    const auto tools = parse_json(R"([{"function":{"name":"f","parameters":{"properties":{"n":{"type":"number"}}}}}])");
    const std::string header = "<tool_call><function= f >";
    const std::string first = header + "<parameter=n>1</parameter><parameter=s>\ncaf\xc3\xa9\n\"x\\\n</parameter>"
        "<parameter=n>2</parameter></function></tool_call>";
    const std::string second = "<tool_call><function=g></function></tool_call>";
    const std::string broken = "<tool_call><function=missing</tool_call><tool_call>no function</tool_call>";
    const std::string partial = "<tool_call><function=h><parameter=z>\nopen";
    const auto text = first + broken + second + partial;
    const auto expected = parse_assistant_output(text, false, tools);
    check(expected.tool_calls.size() == 3 && expected.unfinished_call, "mixed tool frame fixture");
    // Test every transport split, then a byte at a time (including a split UTF-8 character).
    for (std::size_t split = 0; split <= text.size(); ++split) {
        ToolCallStream stream;
        std::string buffer;
        std::vector<std::string> names, args;
        const auto append = [&](std::span<const ToolCallStream::Part> parts) {
            for (const auto& part : parts) {
                if (part.name) {
                    check(part.index == names.size(), "one tool header per index");
                    names.push_back(*part.name);
                    args.emplace_back();
                }
                check(part.index < args.size(), "arguments follow their own name");
                args.at(part.index) += part.arguments;
            }
        };
        const auto feed = [&](std::size_t n) {
            buffer = text.substr(0, n);
            append(stream.push(buffer, tools));
            check(stream.push(buffer, tools).empty(), "an empty delta emits nothing");
        };
        if (split) feed(split);
        else for (std::size_t n = 0; n < text.size(); ++n) feed(n);
        feed(text.size());
        check(stream.completed() == 2 && names.size() == 3 && args.back().empty(), "closed calls before finish");
        const auto tail = stream.finish(expected.tool_calls);
        check(tail.has_value(), "stream reconciles with the final parse");
        if (tail) append(*tail);
        for (std::size_t i = 0; i < expected.tool_calls.size(); ++i) {
            const auto& call = expected.tool_calls.as_array()[i];
            check(names.at(i) == call.find("name")->as_string() && args.at(i) == call.find("arguments")->dump(),
                  "tool fragments reproduce the typed, escaped arguments");
        }
        check(!stream.finish(expected.tool_calls), "no duplicate final arguments");
    }
    ToolCallStream early;
    check(early.push(header.substr(0, header.size() - 1U), tools).empty(), "no partial function name");
    const auto name = early.push(header, tools);
    check(name.size() == 1 && name[0].name == "f" && name[0].arguments.empty(), "early stable function name");
    check(early.push(header + "<parameter=n>1</parameter>", tools).empty(), "parameter still replaceable");
    const auto done = early.push(first, tools);
    check(done.size() == 1 && !done[0].name && parse_json(done[0].arguments).find("n")->as_int() == 2,
          "only canonical argument values are sent");
    check(!early.finish(parse_assistant_output(header + "</tool_call>", false, tools).tool_calls),
          "refuse a different final argument object");
    ToolCallStream truncated;
    (void)truncated.push(header, tools);
    check(!truncated.finish(Json::array()), "refuse a missing pending call");
    ToolCallStream renamed;
    (void)renamed.push(header, tools);
    check(!renamed.finish(parse_assistant_output(second, false, tools).tool_calls), "refuse a renamed call");
    ToolCallStream malformed;
    check(!malformed.finish(parse_json("[{}]")), "malformed final output fails closed");
}

void tokenizer_tests(const char* model) {
    const auto pieces = BpeTokenizer::pre_tokenize("Hello world's 123  \n\n x\tdon'T 😀!!\n");
    const std::vector<std::string> expected{"Hello", " world", "'s", " ", "1", "2", "3", "  \n\n", " x", "\tdon", "'T", " 😀!!\n"};
    std::string got;
    for (const auto& piece : pieces) got += "[" + piece + "]";
    check(pieces == expected, "pre-tokenizer pieces " + got);
    // DeepSeek V3/V4 pre-tokenizer: pieces of the reference implementation (tokenizer.json of DeepSeek V4.1)
    const std::vector<std::pair<std::string, std::vector<std::string>>> deepseek{
        {"Hello world's 123456  \n\n x\tdon'T 😀!!\n", {"Hello", " world", "'s", " ", "123", "456", "  \n\n", " x", "\tdon", "'T", " 😀!!\n"}},
        {"x=a.b(c,d); // ünïcödé ÄÖÜ\r\n\r\n  end", {"x", "=a", ".b", "(c", ",d", ");", " //", " ünïcödé", " ÄÖÜ", "\r\n\r\n", " ", " end"}},
        {"日本語のテキストabc中文12漢字 カタカナ", {"日本語のテキスト", "abc", "中文", "12", "漢字", " ", "カタカナ"}},
        {"€100 and $5.99, (test) [x] {y} @user #tag",
         {"€", "100", " and", " $", "5", ".", "99", ",", " (", "test", ")", " [", "x", "]", " {", "y", "}", " @", "user", " #", "tag"}},
        {"naïve café \xCC\x81" "e \xC2\xA0nbsp", {"naïve", " café", " \xCC\x81" "e", " ", "\xC2\xA0nbsp"}},
        {"\x01\x02" "abc\xE2\x80\x8B" "def  ", {"\x01", "\x02" "abc", "\xE2\x80\x8B" "def", "  "}},
    };
    for (const auto& [text, want] : deepseek) {
        const auto ds = BpeTokenizer::pre_tokenize(text, "joyai-llm");
        std::string seen;
        for (const auto& piece : ds) seen += "[" + piece + "]";
        check(ds == want, "DeepSeek pre-tokenizer pieces " + seen);
    }
    Utf8StreamDecoder decoder;
    std::string text;
    for (const char* part : {"a\xF0\x9F", "\x98", "\x80" "b", "\xC3"}) text += decoder.push(part);
    check(text == "a\xF0\x9F\x98\x80" "b" && decoder.pending() == 1U, "streaming UTF-8 holds incomplete sequences");
    check(decoder.flush() == "\xEF\xBF\xBD", "flush replaces an incomplete tail");
    if (!model) return;
    const auto tokenizer = BpeTokenizer::load_gguf(model);
    for (const std::string& sample : {std::string("<|im_start|>user\nHola, ¿qué tal? 😀<|im_end|>\n"), std::string("def f(x):\n\treturn x**2\r\n")}) {
        const auto ids = tokenizer->encode(sample);
        check(tokenizer->decode(ids) == sample, "decode(encode(text)) == text");
    }
    check(tokenizer->find("<|im_end|>") == tokenizer->eos_token(), "EOS is <|im_end|>");
    std::cout << "tokenizer: vocabulary " << tokenizer->vocab_size() << ", pre " << tokenizer->pre() << '\n';
}
}  // namespace

int main(int argc, char** argv) try {
    if (argc < 2) { std::cerr << "usage: strix-serve-frontend-tests CASES.json [MODEL.gguf]\n"; return 2; }
    json_tests();
    template_tests(argv[1]);
    output_tests();
    tool_stream_tests();
    tokenizer_tests(argc > 2 ? argv[2] : nullptr);
    std::cout << "serve front-end tests: failures=" << failures << '\n';
    return failures ? 1 : 0;
} catch (const std::exception& error) {
    std::cerr << "serve front-end tests: " << error.what() << '\n';
    return 1;
}
