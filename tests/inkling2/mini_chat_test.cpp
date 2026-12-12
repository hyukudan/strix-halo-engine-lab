#include "strix/serve/inkling2_chat.hpp"
#include "strix/serve/api.hpp"
#include "strix/serve/chat_template_kit.hpp"
#include "strix/serve/engine.hpp"

#include <algorithm>
#include <cstdint>
#include <iostream>
#include <memory>
#include <span>
#include <stdexcept>
#include <vector>
#include <string>
#include <string_view>

namespace {

using namespace strix::serve;

bool matches(std::string_view label, std::string_view rendered, std::string_view expected) {
    if (rendered == expected) return true;
    std::cerr << label << " differs\nExpected: " << expected << "\nRendered: " << rendered << '\n';
    return false;
}

bool check_template() {
    // Rendered with the checkpoint's chat_template.jinja.
    const auto messages = parse_json(R"([
        {"role":"system","content":"Be brief."},
        {"role":"user","content":["Find ",{"type":"input_text","text":"this"},{"text":"."}]},
        {"role":"assistant","name":"lookup","reasoning_content":"Checking","content":"","tool_calls":[
            {"id":"call-1","function":{"name":"lookup","arguments":{"z":0.00,"a":{"b":1e-5,"a":true}}}}]},
        {"role":"tool","tool_call_id":"call-1","content":"Found"},
        {"role":"tool","name":"override","tool_call_id":"call-1","content":""},
        {"role":"assistant","content":"Done"}
    ])");
    const auto tools = parse_json("[{\"type\":\"function\",\"function\":{\"name\":\"lookup\",\"description\":\"caf\\u00e9 <&>\","
                                  "\"parameters\":{\"z\":1.00,\"a\":{\"b\":true,\"a\":false}}}}]");
    constexpr std::string_view expected =
        "<|message_system|>tool_declare<|content_xml|>"
        "[{\"description\":\"caf\xC3\xA9 <&>\",\"name\":\"lookup\",\"parameters\":{\"a\":{\"a\":false,\"b\":true},\"z\":1.0},"
        "\"type\":\"function\"}]<|end_message|>"
        "<|message_system|><|content_text|>Be brief.<|end_message|>"
        "<|message_system|><|content_text|>Thinking effort level: 0.2<|end_message|>"
        "<|message_user|><|content_text|>Find <|end_message|><|message_user|><|content_text|>this<|end_message|>"
        "<|message_user|><|content_text|>.<|end_message|>"
        "<|message_model|>lookup<|content_thinking|>Checking<|end_message|>"
        "<|message_model|>lookup<|content_invoke_tool_json|>{\"name\":\"lookup\",\"args\":{\"a\":{\"b\":1e-05,\"a\":true},\"z\":0.0}}"
        "<|end_message|><|content_model_end_sampling|>"
        "<|message_tool|>lookup<|content_text|>Found<|end_message|>"
        "<|message_tool|>override<|content_text|><|end_message|>"
        "<|message_model|><|content_text|>Done<|end_message|><|content_model_end_sampling|>";
    return matches("tool conversation", render_inkling2_chat(messages, tools, " low "), expected) &&
           matches("bare request array (the model's chat default effort)", render_inkling2_chat_request("[]"),
                   "<|message_system|><|content_text|>Thinking effort level: 0<|end_message|>") &&
           matches("request object", render_inkling2_chat_request(R"({"messages":[],"reasoning_effort":"none"})"),
                   "<|message_system|><|content_text|>Thinking effort level: 0<|end_message|>") &&
           matches("empty chat", render_inkling2_chat(Json::array()),
                   "<|message_system|><|content_text|>Thinking effort level: 0.9<|end_message|>") &&
           matches("system only", render_inkling2_chat(parse_json(R"([{"role":"system","content":""}])"), {}, "none"),
                   "<|message_system|><|content_text|><|end_message|>"
                   "<|message_system|><|content_text|>Thinking effort level: 0<|end_message|>") &&
           matches("numeric effort", render_inkling2_chat(Json::array(), {}, parse_json("1e-4")),
                   "<|message_system|><|content_text|>Thinking effort level: 0.0001<|end_message|>");
}

bool check_errors() {
    for (const auto input : {R"([{"role":"unknown"}])", R"([{"role":"user","content":[{"type":"image_url"}]}])",
                             R"([{"role":"assistant","tool_calls":[{"function":{"name":"lookup","arguments":"{}"}}]}])"}) {
        try {
            (void)render_inkling2_chat(parse_json(input));
            std::cerr << "accepted an unsupported message: " << input << '\n';
            return false;
        } catch (const ChatTemplateError&) {}
    }
    for (const auto& effort : {Json("unknown"), Json(1), Json(-0.1)}) {
        try {
            (void)render_inkling2_chat(Json::array(), {}, effort);
            std::cerr << "accepted invalid reasoning effort\n";
            return false;
        } catch (const ChatTemplateError&) {}
    }
    return true;
}

// With images: the checkpoint template's image frame, user and tool messages only; audio refused.
bool check_images() {
    const auto msgs = parse_json(
        R"([{"role":"user","content":[{"type":"text","text":"What is this?"},{"type":"image_url","image_url":{"url":"data:image/png;base64,AA=="}}]}])");
    const std::string got = render_inkling2_chat(msgs, {}, {}, true);
    const std::string frame = "<|message_user|><|content_image|><|unused_200054|><|end_message|>";
    if (got.find(frame) == std::string::npos || got.find("What is this?") > got.find(frame)) {
        std::cerr << "image frame missing or out of order: " << got << '\n';
        return false;
    }
    for (const auto input : {R"([{"role":"assistant","content":[{"type":"image"}]}])",
                             R"([{"role":"user","content":[{"type":"input_audio"}]}])"}) {
        try {
            (void)render_inkling2_chat(parse_json(input), {}, {}, true);
            std::cerr << "accepted: " << input << '\n';
            return false;
        } catch (const ChatTemplateError&) {}
    }
    return true;
}

}  // namespace

// The command line (--messages FILE: render_inkling2_chat_request) and the server (prepare_chat) resolve the effort
// through one resolver (inkling2_reasoning_effort: the request's field, else the TOML's [chat] default "none") and
// share one render, so a body without reasoning_effort gives the served prompt on both sides (q61 measured 658 CLI
// tokens vs 656 served when the command line rendered the template default 0.9). An explicit effort still overrides.
bool check_cli_server_parity() {
    constexpr std::string_view messages = R"([{"role":"user","content":"Rename `summarise`.\n\n```python\nx = 1\n```"}])";
    const auto resolved = inkling2_reasoning_effort(nullptr);
    if (!resolved.is_string() || resolved.as_string() != "none") {
        std::cerr << "resolved default reasoning effort is not \"none\"\n";
        return false;
    }
    const auto served = render_inkling2_chat(parse_json(messages), {}, resolved);
    const auto cli_default = render_inkling2_chat_request(std::string(R"({"messages":)") + std::string(messages) + "}");
    const auto cli_array = render_inkling2_chat_request(messages);
    const auto cli_high =
        render_inkling2_chat_request(std::string(R"({"reasoning_effort":"high","messages":)") + std::string(messages) + "}");
    std::string expected_high = served;
    const auto at = expected_high.find("Thinking effort level: 0");
    if (at == std::string::npos) {
        std::cerr << "served render: no effort line\n";
        return false;
    }
    expected_high.replace(at, std::string_view("Thinking effort level: 0").size(), "Thinking effort level: 0.9");
    return matches("CLI request without reasoning_effort vs served render", cli_default, served) &&
           matches("CLI messages array vs served render", cli_array, served) &&
           matches("CLI request with reasoning_effort high (explicit override)", cli_high, expected_high);
}

bool check_http_image_frames() {
    const auto source = parse_json(R"([{"role":"user","content":[{"type":"text","text":"Look"},{"type":"image_url","image_url":{"url":"unused"}},{"type":"text","text":"Again"},{"type":"image_url","image_url":{"url":"unused"}}]}])");
    const auto normalized = parse_json(R"([{"role":"user","content":[{"type":"text","text":"Look"},{"type":"text","text":"<|unused_200054|>"},{"type":"text","text":"Again"},{"type":"text","text":"<|unused_200054|>"}]}])");
    const auto before = normalized.dump();
    const auto http = render_inkling2_http_chat(normalized, {}, Json("none"));
    if (!matches("HTTP/CLI image frame parity", http, render_inkling2_chat(source, {}, Json("none"), true)) ||
        normalized.dump() != before) return false;
    try { (void)render_inkling2_http_chat(source); return false; }
    catch (const ChatTemplateError&) {}
    const auto text = parse_json(R"([{"role":"user","content":"hello"}])");
    // Only a part that is exactly the placeholder (what the media normalizer writes) is an image frame. Text that
    // merely contains it stays a text frame; the service refuses the reserved token in a prompt without rows.
    const auto holds = parse_json(R"([{"role":"user","content":[{"type":"text","text":"see <|unused_200054|> here"}]}])");
    const auto plain = parse_json(R"([{"role":"user","content":"<|unused_200054|>"}])");
    for (const auto* literal : {&holds, &plain}) {
        const auto rendered = render_inkling2_http_chat(*literal, {}, Json("none"));
        if (rendered.find("<|content_image|>") != std::string::npos ||
            !matches("HTTP literal placeholder text", rendered, render_inkling2_chat(*literal, {}, Json("none"))))
            return false;
    }
    return matches("HTTP text unchanged", render_inkling2_http_chat(text), render_inkling2_chat(text));
}

namespace {

// The checkpoint's reply grammar (make_inkling2_output / parse_inkling2_output). A fixture vocabulary holds the markers
// as control tokens next to a few ordinary tokens, so ids stay explicit.
namespace reply {

enum Id : std::uint32_t {
    model, thinking, text, invoke, end, sampling_end, stop, unused, plan, answer, hi, a_tilde, copyright, end_head,
    end_tail, call, lookup, user, system_role, tool_role, other, other_call
};
using Ids = std::vector<std::uint32_t>;

// roles: the vocabulary holds the headers of the other roles as control tokens (the checkpoint's does).
std::shared_ptr<const BpeTokenizer> tokenizer(bool complete = true, bool roles = true) {
    using Type = BpeTokenizer::TokenType;
    std::vector<std::string> tokens{"<|message_model|>", "<|content_thinking|>", "<|content_text|>",
                                    "<|content_invoke_tool_json|>", complete ? "<|end_message|>" : "<|oops|>",
                                    "<|content_model_end_sampling|>", "<|eos|>", "<|unused|>", "plan", "answer", "hi",
                                    "\xC3\x83", "\xC2\xA9", "<|end_", "message|>", R"({"name":"lookup","args":{"q":1}})",
                                    "lookup", roles ? "<|message_user|>" : "<|role_a|>",
                                    roles ? "<|message_system|>" : "<|role_b|>", roles ? "<|message_tool|>" : "<|role_c|>",
                                    "other", R"({"name":"other","args":{"q":2}})"};
    std::vector<std::int32_t> types(tokens.size(), static_cast<std::int32_t>(Type::normal));
    for (std::size_t i = 0; i <= unused; ++i) types[i] = static_cast<std::int32_t>(Type::control);
    for (const auto id : {user, system_role, tool_role}) types[id] = static_cast<std::int32_t>(Type::control);
    return BpeTokenizer::from_parts(std::move(tokens), std::move(types), {}, "o200k");
}

struct Reply {
    std::string content, reasoning;
    AssistantOutput parsed;
};

// Feeds the ids in the given pieces (each a count), then finishes and drains like the shared HTTP drain.
Reply stream(const std::shared_ptr<const BpeTokenizer>& tok, const Ids& ids, const std::vector<std::size_t>& pieces,
             const Json& tools = {}) {
    const auto output = make_inkling2_output(tok, {stop}, tools);
    std::size_t at = 0;
    for (const auto count : pieces) {
        const auto n = std::min(count, ids.size() - at);
        if (!output->consume_tokens(std::span<const std::uint32_t>(ids).subspan(at, n))) throw std::runtime_error("stopped");
        at += n;
    }
    output->finish_tokens();
    Reply result;
    for (auto& delta : output->drain()) {
        result.content += delta.content;
        result.reasoning += delta.reasoning;
    }
    result.parsed = output->parsed;
    return result;
}

// The published deltas in order, adjacent deltas of one kind joined: "c:<content>" / "r:<reasoning>" per run. What a
// client sees as the order of content and reasoning, independent of how many deltas carry each run.
std::string order(const std::shared_ptr<const BpeTokenizer>& tok, const Ids& ids, const std::vector<std::size_t>& pieces) {
    const auto output = make_inkling2_output(tok, {stop}, {});
    std::size_t at = 0;
    for (const auto count : pieces) {
        const auto n = std::min(count, ids.size() - at);
        if (!output->consume_tokens(std::span<const std::uint32_t>(ids).subspan(at, n))) throw std::runtime_error("stopped");
        at += n;
    }
    output->finish_tokens();
    std::string out;
    char last = 0;
    const auto add = [&](char kind, const std::string& text) {
        if (text.empty()) return;
        if (kind != last) {
            if (!out.empty()) out += '|';
            out += kind;
            out += ':';
        }
        out += text;
        last = kind;
    };
    for (const auto& delta : output->drain()) {
        if (!delta.content.empty() && !delta.reasoning.empty()) return "mixed delta";  // one delta, two kinds: no order
        add('r', delta.reasoning);
        add('c', delta.content);
    }
    return out;
}

// Every chunking of the generation (one id at a time, fixed sizes, every two-piece split) agrees with the expectation;
// with text_path, the decoded text through the non-streaming parser gives the same split.
bool agrees(std::string_view label, const Ids& ids, std::string_view content, std::string_view reasoning,
            bool text_path = true, const Json& tools = {}) {
    const auto tok = tokenizer();
    std::vector<std::vector<std::size_t>> shapes;
    for (const std::size_t size : {std::size_t{1}, std::size_t{2}, std::size_t{3}, std::size_t{5}, ids.size() + 1})
        shapes.push_back(std::vector<std::size_t>(ids.size() / size + 2, size));
    for (std::size_t split = 0; split <= ids.size(); ++split) shapes.push_back({split, ids.size() + 1});
    for (const auto& shape : shapes) {
        const auto got = stream(tok, ids, shape, tools);
        if (got.content != content || got.reasoning != reasoning) {
            std::cerr << label << ": streamed content [" << got.content << "] reasoning [" << got.reasoning
                      << "] expected [" << content << "] [" << reasoning << "]\n";
            return false;
        }
    }
    if (!text_path) return true;
    Ids visible;
    for (const auto id : ids)
        if (id != stop) visible.push_back(id);
    const auto parsed = parse_inkling2_output(tok->decode(visible), false, tools);
    if (parsed.content != content || parsed.reasoning != reasoning) {
        std::cerr << label << ": non-streaming content [" << parsed.content << "] reasoning [" << parsed.reasoning << "]\n";
        return false;
    }
    return true;
}

}  // namespace reply

bool check_reply_parser() {
    using namespace reply;
    bool ok = true;
    // thinking on: reasoning only in reasoning, the answer only in content, no marker or stop text anywhere
    ok &= agrees("thinking on", {model, thinking, plan, end, model, text, answer, end, stop}, "answer", "plan");
    // effort none: the empty thinking frame
    ok &= agrees("effort none", {model, thinking, end, model, text, answer, end, stop}, "answer", "");
    ok &= agrees("several text frames", {model, text, answer, end, model, text, hi, end, stop}, "answerhi", "");
    ok &= agrees("sampling end marker", {model, text, answer, end, sampling_end}, "answer", "");
    ok &= agrees("stop ends the reply", {model, text, answer, end, stop, model, text, hi, end}, "answer", "", false);
    ok &= agrees("unknown control token is never text", {model, text, answer, unused, hi, end, stop}, "answerhi", "", false);
    // unterminated frames keep what was produced (length or cancel)
    ok &= agrees("unterminated thinking", {model, thinking, plan}, "", "plan");
    ok &= agrees("unterminated text", {model, thinking, plan, end, model, text, answer}, "answer", "plan");
    // UTF-8 split across tokens is held, never emitted as broken bytes
    ok &= agrees("split UTF-8", {model, text, a_tilde, copyright, end, stop}, "\xC3\xA9", "");
    ok &= agrees("split UTF-8 in reasoning", {model, thinking, a_tilde, copyright, end, model, text, hi, end, stop},
                 "hi", "\xC3\xA9");
    ok &= agrees("cut UTF-8 at the end", {model, text, answer, a_tilde}, "answer\xEF\xBF\xBD", "", false);
    // literal marker text typed inside content is content on the token-id path
    ok &= agrees("literal marker text", {model, text, end_head, end_tail, hi, end, stop}, "<|end_message|>hi", "", false);
    ok &= agrees("literal marker text in thinking", {model, thinking, end_head, end_tail, end, model, text, hi, end, stop},
                 "hi", "<|end_message|>", false);

    // tool frames never reach content; a declared tool becomes a call
    const auto tools = parse_json(R"([{"type":"function","function":{"name":"lookup","parameters":{}}}])");
    const Ids frame{model, lookup, invoke, call, end, stop};
    ok &= agrees("tool frame, no tools", frame, "", "");
    ok &= agrees("tool frame, declared", frame, "", "", true, tools);
    const auto called = stream(tokenizer(), frame, {1, 1, 1, 1, 1, 1}, tools);
    if (called.parsed.tool_calls.size() != 1 || called.parsed.unfinished_call ||
        called.parsed.tool_calls.as_array()[0].dump() != R"({"name":"lookup","arguments":{"q":1}})") {
        std::cerr << "declared tool call not parsed: " << called.parsed.tool_calls.dump() << '\n';
        ok = false;
    }
    if (called.parsed.tool_calls.size() != parse_inkling2_output(tokenizer()->decode(std::span<const std::uint32_t>(frame.data(), 5)), false, tools).tool_calls.size()) {
        std::cerr << "text path and token path disagree on tool calls\n";
        ok = false;
    }
    const auto undeclared = stream(tokenizer(), frame, {6}, parse_json(R"([{"function":{"name":"other"}}])"));
    if (undeclared.parsed.tool_calls.size() != 0) { std::cerr << "undeclared tool call parsed\n"; ok = false; }
    const auto cut = stream(tokenizer(), {model, lookup, invoke, call}, {4}, tools);
    if (cut.parsed.tool_calls.size() != 0 || !cut.parsed.unfinished_call || !cut.content.empty()) {
        std::cerr << "unterminated tool frame mishandled\n";
        ok = false;
    }
    // A tool frame headed by one tool whose body names another is no call of either, on both parser paths
    // (regression: the header was never read, so the body's tool was published under another tool's frame).
    {
        const auto both = parse_json(R"([{"type":"function","function":{"name":"lookup","parameters":{}}},
                                         {"type":"function","function":{"name":"other","parameters":{}}}])");
        const auto calls_of = [&](const Ids& ids) {
            const auto streamed = stream(tokenizer(), ids, std::vector<std::size_t>(ids.size(), 1U), both);
            Ids visible;
            for (const auto id : ids)
                if (id != stop) visible.push_back(id);
            const auto parsed = parse_inkling2_output(tokenizer()->decode(visible), false, both);
            if (streamed.parsed.tool_calls.dump() != parsed.tool_calls.dump() || !streamed.content.empty() ||
                !parsed.content.empty() || streamed.parsed.unfinished_call || parsed.unfinished_call)
                return std::string("paths disagree: ") + streamed.parsed.tool_calls.dump() + " / " + parsed.tool_calls.dump();
            return streamed.parsed.tool_calls.dump();
        };
        const std::pair<Ids, std::string> cases[] = {
            {{model, lookup, invoke, call, end, stop}, R"([{"name":"lookup","arguments":{"q":1}}])"},
            {{model, other, invoke, other_call, end, stop}, R"([{"name":"other","arguments":{"q":2}}])"},
            {{model, lookup, invoke, other_call, end, stop}, "[]"},   // header lookup, body other
            {{model, other, invoke, call, end, stop}, "[]"},          // header other, body lookup
            {{model, invoke, call, end, stop}, "[]"},                 // no header
            {{model, lookup, other, invoke, call, end, stop}, "[]"},  // a longer header
            // The header of an earlier message does not carry over, and a mismatch does not hide a later call.
            {{model, lookup, text, hi, end, model, invoke, call, end, stop}, "paths disagree"},
            {{model, lookup, invoke, other_call, end, model, other, invoke, other_call, end, stop},
             R"([{"name":"other","arguments":{"q":2}}])"},
        };
        for (const auto& [ids, expected] : cases) {
            auto got = calls_of(ids);
            // The text case holds content ("hi"): only its calls are compared.
            if (expected == "paths disagree") {
                const auto streamed = stream(tokenizer(), ids, {ids.size()}, both);
                got = streamed.parsed.tool_calls.size() == 0 && streamed.content == "hi" ? expected : "carried header";
            }
            if (got != expected) {
                std::cerr << "tool frame header/body name: got " << got << " expected " << expected << '\n';
                ok = false;
            }
        }
    }

    // A message of another role that the model goes on to write is not the assistant's: its frames reach neither
    // content, reasoning nor a tool call on both parser paths, and the next model message is parsed as usual
    // (regression: the role header was skipped and the frame after it became assistant content).
    for (const auto role : {user, system_role, tool_role}) {
        ok &= agrees("another role's text frame", {model, text, answer, end, role, text, hi, end, stop}, "answer", "");
        ok &= agrees("another role's thinking frame", {model, thinking, plan, end, role, thinking, hi, end, stop}, "", "plan");
        ok &= agrees("another role, then the model again",
                     {model, text, answer, end, role, text, plan, end, model, text, hi, end, stop}, "answerhi", "");
        ok &= agrees("another role first", {role, text, plan, end, model, thinking, plan, end, model, text, hi, end, stop},
                     "hi", "plan");
        ok &= agrees("another role with a speaker name", {model, text, answer, end, role, lookup, text, hi, end, stop},
                     "answer", "");
        ok &= agrees("another role, unterminated", {model, text, answer, end, role, text, hi}, "answer", "");
        ok &= agrees("another role cuts a model frame", {model, text, answer, role, text, hi, end, stop}, "answer", "");
        ok &= agrees("several frames of another role", {role, text, hi, end, role, text, plan, end, model, text, answer, end, stop},
                     "answer", "");
        // A tool frame inside another role's message is no call, and it does not count as an unfinished one.
        const Ids foreign_call{model, text, answer, end, role, lookup, invoke, call, end, stop};
        ok &= agrees("another role's tool frame", foreign_call, "answer", "", true, tools);
        const auto foreign = stream(tokenizer(), foreign_call, {foreign_call.size()}, tools);
        if (foreign.parsed.tool_calls.size() != 0 || foreign.parsed.unfinished_call) {
            std::cerr << "a tool frame of another role became a call\n";
            ok = false;
        }
        // An unfinished call of the model is still reported when another role's header cuts it.
        const auto cut_call = stream(tokenizer(), {model, lookup, invoke, call, role, text, hi, end, stop}, {9}, tools);
        if (cut_call.parsed.tool_calls.size() != 0 || !cut_call.parsed.unfinished_call || !cut_call.content.empty()) {
            std::cerr << "a tool frame cut by another role's header was mishandled\n";
            ok = false;
        }
    }
    // The bare-text fallback stays: text outside every message is content, also after another role's message ended.
    ok &= agrees("bare text", {answer, hi}, "answerhi", "");
    ok &= agrees("bare text after a model frame", {model, text, answer, end, hi, stop}, "answerhi", "");
    ok &= agrees("bare text after another role's message", {user, text, plan, end, hi, stop}, "hi", "");
    // A vocabulary without the other role headers still binds: the model's own grammar is what the parser requires.
    {
        const auto plain = tokenizer(true, false);
        const auto got = stream(plain, {model, thinking, plan, end, model, text, answer, end, stop}, {9});
        if (got.content != "answer" || got.reasoning != "plan") {
            std::cerr << "a vocabulary without the other role headers was not parsed\n";
            ok = false;
        }
    }

    const auto text_reply = stream(tokenizer(), {model, thinking, plan, end, model, text, answer, end, stop}, {9});
    if (!text_reply.parsed.reasoning_complete || text_reply.parsed.unfinished_call) { std::cerr << "parsed flags wrong\n"; ok = false; }

    // Frame order survives batching: a text frame, then a thinking frame, then text again streams content, reasoning,
    // content for every chunking, as one-token delivery does (regression: a batch published reasoning first).
    {
        const Ids mixed{model, text, answer, end, model, thinking, plan, end, model, text, hi, end, stop};
        const auto tok = tokenizer();
        const std::string expected = "c:answer|r:plan|c:hi";
        std::vector<std::vector<std::size_t>> shapes{std::vector<std::size_t>(mixed.size(), 1U), {mixed.size()}};
        for (std::size_t split = 1; split < mixed.size(); ++split) shapes.push_back({split, mixed.size()});
        for (const std::size_t size : {std::size_t{2}, std::size_t{3}, std::size_t{5}, std::size_t{7}})
            shapes.push_back(std::vector<std::size_t>(mixed.size() / size + 1U, size));
        for (const auto& shape : shapes) {
            const auto got = order(tok, mixed, shape);
            if (got != expected) {
                std::cerr << "frame order with pieces of " << shape.front() << ": [" << got << "] expected [" << expected << "]\n";
                ok = false;
                break;
            }
        }
        // Within one kind a batch is still one delta.
        const auto output = make_inkling2_output(tok, {stop}, {});
        const Ids one_kind{model, text, answer, hi, answer};
        (void)output->consume_tokens(one_kind);
        if (output->drain().size() != 1U) { std::cerr << "a one-kind batch was split into several deltas\n"; ok = false; }
    }

    try {
        (void)make_inkling2_output(tokenizer(false), {stop});
        std::cerr << "accepted a tokenizer without an atomic marker\n";
        ok = false;
    } catch (const std::invalid_argument&) {}
    return ok;
}

// Binding: chat routes get a token-level presentation and the text parser; completions stay raw.
bool check_reply_binding() {
    ApiConfig config;
    bool previous_called = false;
    config.prepare_job = [&](const HttpRequest&, const Json&, GenerationJob&) { previous_called = true; };
    bind_inkling2_chat(config, reply::tokenizer(), {reply::stop});
    if (!config.output_parser) { std::cerr << "no output parser bound\n"; return false; }
    const auto parsed = config.output_parser("<|message_model|><|content_text|>ok<|end_message|>", false, Json{});
    if (parsed.content != "ok") { std::cerr << "bound parser content: " << parsed.content << '\n'; return false; }
    for (const auto* path : {"/v1/chat/completions", "/v1/completions"}) {
        HttpRequest request;
        request.path = path;
        GenerationJob job;
        config.prepare_job(request, Json::object(), job);
        const bool chat = std::string_view(path) == "/v1/chat/completions";
        if (!previous_called || static_cast<bool>(job.output) != chat) {
            std::cerr << "presentation binding wrong for " << path << '\n';
            return false;
        }
    }
    return true;
}

// "none", 0 and 0.0 are one level: the served effort, rendering the same prompt; others keep their meaning.
bool check_effort_equivalence() {
    for (const auto& zero : {Json("none"), Json(" none "), Json(0), Json(0.0), parse_json("0.0"), parse_json("0"), Json(false)}) {
        if (!inkling2_effort_is_none(zero) ||
            render_inkling2_chat(Json::array(), {}, zero) != render_inkling2_chat(Json::array(), {}, Json("none"))) {
            std::cerr << "effort " << zero.dump() << " is not the served level\n";
            return false;
        }
    }
    for (const auto& other : {Json("low"), Json("high"), Json(0.5), Json(0.001)})
        if (inkling2_effort_is_none(other)) { std::cerr << "effort " << other.dump() << " taken for none\n"; return false; }
    for (const auto& invalid : {Json("unknown"), Json(1), Json(-0.1), Json::array()}) {
        try {
            (void)inkling2_effort_is_none(invalid);
            std::cerr << "accepted invalid effort " << invalid.dump() << '\n';
            return false;
        } catch (const ChatTemplateError&) {}
    }
    return true;
}

}  // namespace

int main() {
    return check_template() && check_effort_equivalence() && check_reply_parser() && check_reply_binding() &&
           check_errors() && check_http_image_frames() && check_images() && check_cli_server_parity() &&
           matches("shared compact JSON", chat_kit::compact_json(parse_json(R"({"z":[1e-4,1e-5,1e15,1e16,-0.0,-0],"a":0})"),
                                                                 chat_kit::JsonKeyOrder::recursive),
                   R"({"a":0,"z":[0.0001,1e-05,1000000000000000.0,1e+16,-0.0,0]})") ? 0 : 1;
}
