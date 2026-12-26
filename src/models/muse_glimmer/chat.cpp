#include "strix/models/muse_glimmer/plan.hpp"
#include "strix/serve/tool_parameter.hpp"

namespace strix::models::muse_glimmer {
namespace {
using namespace std::string_view_literals;

bool consume(std::string_view& text, std::string_view prefix) {
    if (!text.starts_with(prefix)) return false;
    text.remove_prefix(prefix.size());
    return true;
}

bool parse_call(std::string_view body, const std::string& recipient,
                const serve::Json& tools, serve::AssistantOutput& out) {
    if (!consume(body,"<atem:function_calls>\n<atem:invoke name=\"") ||
        !consume(body,recipient) || !consume(body,"\">\n")) return false;
    auto args = serve::Json::object();
    while (consume(body,"<atem:parameter name=\"")) {
        const auto end = body.find("\">");
        if (!end || end == body.npos) return false;
        const std::string key(body.substr(0,end));
        if (args.find(key) || key.find_first_of("\"<>\r\n") != key.npos) return false;
        body.remove_prefix(end+2);
        constexpr auto close = "</atem:parameter>\n"sv;
        const auto pos = body.find(close);
        if (pos == body.npos) return false;
        args.set(key,serve::tool_parameter(tools,recipient,key,std::string(body.substr(0,pos))));
        body.remove_prefix(pos+close.size());
    }
    if (body != "</atem:invoke>\n</atem:function_calls>") return false;
    auto call = serve::Json::object();
    call.set("name",recipient);
    call.set("arguments",std::move(args));
    out.tool_calls.push(std::move(call));
    return true;
}
} // namespace

// The prompt already contains the first assistant prefix. Never route a
// truncated header or an unknown recipient into user-visible answer text.
serve::AssistantOutput parse_turn(std::string_view text, const serve::Json& tools) {
    serve::AssistantOutput out;
    out.tool_calls = serve::Json::array();
    consume(text,"<|start|>assistant");
    while (consume(text," to=")) {
        constexpr auto message = "<|message|>"sv;
        const auto end = text.find(message);
        if (end == text.npos || end == 0) break;
        const std::string recipient(text.substr(0,end));
        if (recipient.find_first_of("<>\r\n\"") != recipient.npos) break;
        text.remove_prefix(end+message.size());
        const auto pos = text.find("<|");
        const auto body = text.substr(0,pos);
        text.remove_prefix(body.size());
        const bool more = consume(text,"<|eom|>");
        const bool closed = more || consume(text,"<|eot|>");
        if (recipient == "self") {
            out.reasoning += body;
            out.reasoning_complete = closed;
        } else if (recipient == "user" || recipient == "commentary") {
            out.content += body;
        } else if (!closed || !parse_call(body,recipient,tools,out)) {
            out.unfinished_call = true;
            break;
        }
        if (!more || !consume(text,"<|start|>assistant")) break;
    }
    return out;
}
} // namespace strix::models::muse_glimmer
