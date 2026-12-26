#include "strix/cli/chat_repl.hpp"
#include "strix/serve/json.hpp"

#include <algorithm>
#include <cctype>
#include <charconv>
#include <sstream>

namespace strix::cli {
namespace {

std::string_view trim_view(std::string_view s) noexcept {
    while (!s.empty() && std::isspace(static_cast<unsigned char>(s.front()))) s.remove_prefix(1);
    while (!s.empty() && std::isspace(static_cast<unsigned char>(s.back()))) s.remove_suffix(1);
    return s;
}

std::optional<std::uint64_t> json_u64(const serve::Json* val) {
    if (!val || !val->is_number()) return std::nullopt;
    const auto i = val->as_int();
    if (i < 0) return std::nullopt;
    return static_cast<std::uint64_t>(i);
}

void parse_error_field(const serve::Json& err_val, ChatSseEvent& ev) {
    ChatError err;
    if (err_val.is_string()) {
        err.message = err_val.as_string();
    } else if (err_val.is_object()) {
        if (const auto* msg = err_val.find("message"); msg && msg->is_string()) err.message = msg->as_string();
        if (const auto* type = err_val.find("type"); type && type->is_string()) err.type = type->as_string();
        if (const auto* code = err_val.find("code")) {
            if (code->is_string()) err.code = code->as_string();
            else if (code->is_number()) err.code = code->number_source();
        }
    } else {
        err.message = err_val.dump();
    }
    ev.error = std::move(err);
}

std::optional<std::uint32_t> parse_u32(std::string_view token) {
    token = trim_view(token);
    if (token.empty()) return std::nullopt;
    std::uint32_t value = 0;
    const auto* begin = token.data();
    const auto* end = token.data() + token.size();
    const auto [ptr, ec] = std::from_chars(begin, end, value);
    if (ec != std::errc{} || ptr != end) return std::nullopt;
    return value;
}

std::optional<std::string> append_prompt_ids_tokens(std::string_view raw, std::vector<std::uint32_t>& out) {
    const std::string_view trimmed = trim_view(raw);
    if (trimmed.empty()) {
        return std::string("--prompt-ids requires at least one non-negative integer token id");
    }
    std::size_t pos = 0;
    while (pos < trimmed.size()) {
        while (pos < trimmed.size() && (trimmed[pos] == ',' || std::isspace(static_cast<unsigned char>(trimmed[pos])))) ++pos;
        if (pos >= trimmed.size()) break;
        std::size_t end = pos;
        while (end < trimmed.size() && trimmed[end] != ',' && !std::isspace(static_cast<unsigned char>(trimmed[end]))) ++end;
        const std::string_view part = trimmed.substr(pos, end - pos);
        auto id = parse_u32(part);
        if (!id.has_value()) {
            out.clear();
            return std::string("invalid token id in --prompt-ids: '") + std::string(part) + "'";
        }
        out.push_back(*id);
        pos = end;
    }
    if (out.empty()) {
        return std::string("--prompt-ids requires at least one non-negative integer token id");
    }
    return std::nullopt;
}

std::optional<ChatSseEvent> parse_chat_sse_payload(std::string_view raw_payload) {
    const std::string_view payload = trim_view(raw_payload);
    if (payload.empty()) return std::nullopt;

    if (payload == "[DONE]") {
        ChatSseEvent ev;
        ev.done = true;
        return ev;
    }

    ChatSseEvent ev;
    try {
        const serve::Json root = serve::parse_json(payload);
        if (!root.is_object()) {
            ev.error = ChatError{"unexpected non-object SSE JSON payload", "parse_error", ""};
            return ev;
        }
        if (const auto* err = root.find("error"); err && !err->is_null()) {
            parse_error_field(*err, ev);
            return ev;
        }
        if (const auto* id = root.find("id"); id && id->is_string()) ev.id = id->as_string();
        if (const auto* model = root.find("model"); model && model->is_string()) ev.model = model->as_string();

        if (const auto* choices = root.find("choices"); choices && choices->is_array() && !choices->as_array().empty()) {
            const auto& c0 = choices->as_array().front();
            if (c0.is_object()) {
                if (const auto* delta = c0.find("delta"); delta && delta->is_object()) {
                    if (const auto* content = delta->find("content"); content && content->is_string()) {
                        ev.content_delta = content->as_string();
                    }
                    if (const auto* reasoning = delta->find("reasoning_content"); reasoning && reasoning->is_string()) {
                        ev.reasoning_delta = reasoning->as_string();
                    }
                }
                if (const auto* finish = c0.find("finish_reason"); finish && finish->is_string()) {
                    ev.finish_reason = finish->as_string();
                }
            }
        }

        if (const auto* usage = root.find("usage"); usage && usage->is_object()) {
            ChatUsage u;
            u.present = true;
            if (auto v = json_u64(usage->find("prompt_tokens"))) u.prompt_tokens = *v;
            if (auto v = json_u64(usage->find("completion_tokens"))) u.completion_tokens = *v;
            if (auto v = json_u64(usage->find("total_tokens"))) u.total_tokens = *v;
            ev.usage = u;
        }
        return ev;
    } catch (const serve::JsonError& e) {
        ev.error = ChatError{e.what(), "parse_error", ""};
        return ev;
    }
}

} // namespace

std::string build_chat_completions_request(const ChatRequestOptions& options) {
    serve::Json root = serve::Json::object();
    root.set("model", options.model);

    serve::Json msgs = serve::Json::array();
    for (const auto& m : options.messages) {
        serve::Json mj = serve::Json::object();
        mj.set("role", m.role);
        mj.set("content", m.content);
        msgs.push(std::move(mj));
    }
    root.set("messages", std::move(msgs));
    root.set("stream", options.stream);
    if (options.stream && options.include_usage) {
        serve::Json stream_opts = serve::Json::object();
        stream_opts.set("include_usage", true);
        root.set("stream_options", std::move(stream_opts));
    }
    if (options.temperature.has_value()) {
        root.set("temperature", *options.temperature);
    }
    if (options.max_tokens.has_value()) {
        root.set("max_tokens", static_cast<std::uint64_t>(*options.max_tokens));
    }
    return root.dump();
}

std::optional<ChatSseEvent> parse_chat_sse_line(std::string_view line) {
    if (!line.empty() && line.back() == '\r') line.remove_suffix(1);
    const std::string_view trimmed = trim_view(line);
    if (trimmed.empty() || trimmed.front() == ':') return std::nullopt;
    if (!trimmed.starts_with("data:")) return std::nullopt;

    std::string_view payload = trimmed.substr(5);
    if (!payload.empty() && payload.front() == ' ') payload.remove_prefix(1);
    return parse_chat_sse_payload(payload);
}

void SseChatParser::dispatch_event(std::vector<ChatSseEvent>& out) {
    if (!has_event_data_) return;
    if (auto ev = parse_chat_sse_payload(event_data_)) {
        out.push_back(std::move(*ev));
    }
    event_data_.clear();
    has_event_data_ = false;
}

void SseChatParser::process_line(std::string_view line, std::vector<ChatSseEvent>& out) {
    if (!line.empty() && line.back() == '\r') line.remove_suffix(1);
    if (line.empty()) {
        dispatch_event(out);
        return;
    }
    if (line.front() == ':') return; // SSE comment / keepalive.
    if (line.starts_with("data:")) {
        std::string_view payload = line.substr(5);
        if (!payload.empty() && payload.front() == ' ') payload.remove_prefix(1);
        const std::size_t extra = (has_event_data_ ? 1U : 0U) + payload.size();
        if (event_data_.size() > max_buffer_bytes_ || max_buffer_bytes_ - event_data_.size() < extra) {
            event_data_.clear();
            has_event_data_ = false;
            ChatSseEvent ev;
            ev.error = ChatError{"SSE event exceeds maximum buffer size", "buffer_overflow", ""};
            out.push_back(std::move(ev));
            return;
        }
        if (has_event_data_) event_data_.push_back('\n');
        event_data_.append(payload);
        has_event_data_ = true;
    }
}

std::vector<ChatSseEvent> SseChatParser::feed(std::string_view chunk) {
    std::vector<ChatSseEvent> events;
    std::size_t pos = 0;
    while (pos < chunk.size()) {
        const std::size_t nl = chunk.find('\n', pos);
        if (skipping_until_newline_) {
            if (nl == std::string_view::npos) return events;
            skipping_until_newline_ = false;
            pos = nl + 1;
            continue;
        }
        if (nl == std::string_view::npos) {
            const std::string_view tail = chunk.substr(pos);
            if (buffer_.size() > max_buffer_bytes_ || max_buffer_bytes_ - buffer_.size() < tail.size()) {
                buffer_.clear();
                skipping_until_newline_ = true;
                ChatSseEvent ev;
                ev.error = ChatError{"SSE line exceeds maximum buffer size", "buffer_overflow", ""};
                events.push_back(std::move(ev));
                return events;
            }
            buffer_.append(tail);
            return events;
        }
        const std::string_view seg = chunk.substr(pos, nl - pos);
        if (buffer_.empty()) {
            process_line(seg, events);
        } else {
            if (buffer_.size() > max_buffer_bytes_ || max_buffer_bytes_ - buffer_.size() < seg.size()) {
                buffer_.clear();
                ChatSseEvent ev;
                ev.error = ChatError{"SSE line exceeds maximum buffer size", "buffer_overflow", ""};
                events.push_back(std::move(ev));
            } else {
                buffer_.append(seg);
                process_line(buffer_, events);
                buffer_.clear();
            }
        }
        pos = nl + 1;
    }
    return events;
}

std::vector<ChatSseEvent> SseChatParser::flush() {
    std::vector<ChatSseEvent> events;
    if (!buffer_.empty()) {
        process_line(buffer_, events);
        buffer_.clear();
    }
    dispatch_event(events);
    skipping_until_newline_ = false;
    return events;
}

SlashCommand parse_slash_command(std::string_view line) {
    const std::string_view trimmed = trim_view(line);
    if (trimmed.empty() || trimmed.front() != '/') {
        return {};
    }
    const std::size_t space = trimmed.find_first_of(" \t");
    const std::string_view name = space == std::string_view::npos ? trimmed : trimmed.substr(0, space);
    const std::string_view arg = space == std::string_view::npos ? std::string_view{} : trim_view(trimmed.substr(space + 1));

    SlashCommand cmd;
    cmd.name = std::string(name);
    cmd.arg = std::string(arg);

    if (name == "/exit" || name == "/quit") cmd.kind = SlashCommandKind::exit;
    else if (name == "/clear") cmd.kind = SlashCommandKind::clear;
    else if (name == "/system") cmd.kind = SlashCommandKind::system;
    else if (name == "/stats") cmd.kind = SlashCommandKind::stats;
    else if (name == "/help") cmd.kind = SlashCommandKind::help;
    else cmd.kind = SlashCommandKind::unknown;
    return cmd;
}

ChatSession::ChatSession(std::string system_prompt) : system_prompt_(std::move(system_prompt)) {}

SlashCommandResult ChatSession::apply_slash_command(const SlashCommand& cmd) {
    SlashCommandResult res;
    switch (cmd.kind) {
    case SlashCommandKind::none:
        return res;
    case SlashCommandKind::exit:
        res.handled = true;
        res.should_exit = true;
        res.output = "bye\n";
        return res;
    case SlashCommandKind::clear:
        messages_.clear();
        res.handled = true;
        res.output = "conversation cleared\n";
        return res;
    case SlashCommandKind::system:
        res.handled = true;
        if (cmd.arg.empty()) {
            res.output = system_prompt_.empty()
                ? "system prompt is empty\n"
                : ("system prompt: " + system_prompt_ + "\n");
        } else {
            system_prompt_ = cmd.arg;
            res.output = "system prompt updated\n";
        }
        return res;
    case SlashCommandKind::stats: {
        res.handled = true;
        std::ostringstream os;
        os << "turns=" << stats_.turns
           << " prompt_tokens=" << stats_.prompt_tokens
           << " completion_tokens=" << stats_.completion_tokens
           << " total_tokens=" << stats_.total_tokens
           << " content_chars=" << stats_.content_chars
           << " reasoning_chars=" << stats_.reasoning_chars << '\n';
        res.output = os.str();
        return res;
    }
    case SlashCommandKind::help:
        res.handled = true;
        res.output = "Commands: /exit, /clear, /system [PROMPT], /stats, /help\n";
        return res;
    case SlashCommandKind::unknown:
        res.handled = true;
        res.output = "unknown command: " + cmd.name + " (try /help)\n";
        return res;
    }
    return res;
}

void ChatSession::add_user_message(std::string content) {
    messages_.push_back(ChatMessage{"user", std::move(content)});
}

bool ChatSession::rollback_last_user_message() {
    if (!messages_.empty() && messages_.back().role == "user") {
        messages_.pop_back();
        return true;
    }
    return false;
}

void ChatSession::add_assistant_message(std::string content, std::size_t reasoning_chars) {
    stats_.content_chars += content.size();
    stats_.reasoning_chars += reasoning_chars;
    ++stats_.turns;
    messages_.push_back(ChatMessage{"assistant", std::move(content)});
}

void ChatSession::record_usage(const ChatUsage& usage) {
    if (!usage.present) return;
    stats_.prompt_tokens += usage.prompt_tokens;
    stats_.completion_tokens += usage.completion_tokens;
    stats_.total_tokens += usage.total_tokens;
}

std::string ChatSession::build_request_json(const std::string& model,
                                            bool stream,
                                            std::optional<double> temperature,
                                            std::optional<std::uint32_t> max_tokens) const {
    ChatRequestOptions opts;
    opts.model = model;
    opts.stream = stream;
    opts.include_usage = true;
    opts.temperature = temperature;
    opts.max_tokens = max_tokens;
    if (!system_prompt_.empty()) {
        opts.messages.push_back(ChatMessage{"system", system_prompt_});
    }
    opts.messages.insert(opts.messages.end(), messages_.begin(), messages_.end());
    return build_chat_completions_request(opts);
}

RunInputClassification classify_run_input(const std::vector<std::string>& args) {
    RunInputClassification result;
    for (std::size_t i = 0; i < args.size(); ++i) {
        const std::string_view arg = args[i];
        if (arg == "--prompt-ids") {
            result.mode = RunInputMode::prompt_ids;
            result.has_prompt_ids_flag = true;
            if (i + 1 >= args.size() || args[i + 1].starts_with('-')) {
                result.error = "--prompt-ids requires a comma- or space-separated list of token ids";
                return result;
            }
            result.error = append_prompt_ids_tokens(args[i + 1], result.prompt_ids);
            return result;
        }
        if (arg.starts_with("--prompt-ids=")) {
            result.mode = RunInputMode::prompt_ids;
            result.has_prompt_ids_flag = true;
            result.error = append_prompt_ids_tokens(arg.substr(13), result.prompt_ids);
            return result;
        }
    }
    return result;
}

} // namespace strix::cli
