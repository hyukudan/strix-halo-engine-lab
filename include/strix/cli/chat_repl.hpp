#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace strix::cli {

struct ChatMessage {
    std::string role;
    std::string content;
};

struct ChatRequestOptions {
    std::string model;
    std::vector<ChatMessage> messages;
    bool stream = true;
    bool include_usage = true;
    std::optional<double> temperature;
    std::optional<std::uint32_t> max_tokens;
};

struct ChatUsage {
    std::uint64_t prompt_tokens = 0;
    std::uint64_t completion_tokens = 0;
    std::uint64_t total_tokens = 0;
    bool present = false;
};

struct ChatError {
    std::string message;
    std::string type;
    std::string code;
};

struct ChatSseEvent {
    std::string id;
    std::string model;
    std::string content_delta;
    std::string reasoning_delta;
    std::optional<std::string> finish_reason;
    std::optional<ChatUsage> usage;
    std::optional<ChatError> error;
    bool done = false;
};

enum class SlashCommandKind : std::uint8_t { none, exit, clear, system, stats, help, unknown };

struct SlashCommand {
    SlashCommandKind kind = SlashCommandKind::none;
    std::string name;
    std::string arg;
};

struct SlashCommandResult {
    bool handled = false;
    bool should_exit = false;
    std::string output;
};

struct ChatStats {
    std::uint64_t turns = 0;
    std::uint64_t prompt_tokens = 0;
    std::uint64_t completion_tokens = 0;
    std::uint64_t total_tokens = 0;
    std::uint64_t content_chars = 0;
    std::uint64_t reasoning_chars = 0;
};

// Separation contract for `strix run`: token IDs live behind --prompt-ids;
// plain invocations default to interactive text chat.
enum class RunInputMode : std::uint8_t { chat, prompt_ids };

struct RunInputClassification {
    RunInputMode mode = RunInputMode::chat;
    bool has_prompt_ids_flag = false;
    std::vector<std::uint32_t> prompt_ids;
    std::optional<std::string> error;
};

// Builds an OpenAI-compatible POST /v1/chat/completions JSON body.
[[nodiscard]] std::string build_chat_completions_request(const ChatRequestOptions& options);

// Parses a single SSE line (e.g. "data: {...}", "data: [DONE]", ": keepalive", or empty).
// Returns std::nullopt when the line carries no event payload.
[[nodiscard]] std::optional<ChatSseEvent> parse_chat_sse_line(std::string_view line);

// Stateful SSE parser that buffers partial lines and multi-line `data:` events
// delimited by empty lines, with a bounded buffer cap.
class SseChatParser {
public:
    static constexpr std::size_t kDefaultMaxBufferBytes = 1024U * 1024U; // 1 MiB

    explicit SseChatParser(std::size_t max_buffer_bytes = kDefaultMaxBufferBytes)
        : max_buffer_bytes_(max_buffer_bytes) {}

    std::vector<ChatSseEvent> feed(std::string_view chunk);
    std::vector<ChatSseEvent> flush();
    void reset() {
        buffer_.clear();
        event_data_.clear();
        has_event_data_ = false;
        skipping_until_newline_ = false;
    }

private:
    std::size_t max_buffer_bytes_ = kDefaultMaxBufferBytes;
    std::string buffer_;
    std::string event_data_;
    bool has_event_data_ = false;
    bool skipping_until_newline_ = false;

    void process_line(std::string_view line, std::vector<ChatSseEvent>& out);
    void dispatch_event(std::vector<ChatSseEvent>& out);
};

[[nodiscard]] SlashCommand parse_slash_command(std::string_view line);

class ChatSession {
public:
    explicit ChatSession(std::string system_prompt = {});

    SlashCommandResult apply_slash_command(const SlashCommand& cmd);
    void add_user_message(std::string content);
    // Rolls back a trailing uncommitted user message (e.g. after a stream error)
    // so a subsequent retry does not send consecutive user turns.
    bool rollback_last_user_message();
    void add_assistant_message(std::string content, std::size_t reasoning_chars = 0);
    void record_usage(const ChatUsage& usage);

    [[nodiscard]] const std::string& system_prompt() const noexcept { return system_prompt_; }
    [[nodiscard]] const std::vector<ChatMessage>& messages() const noexcept { return messages_; }
    [[nodiscard]] const ChatStats& stats() const noexcept { return stats_; }
    [[nodiscard]] std::string build_request_json(const std::string& model,
                                                   bool stream = true,
                                                   std::optional<double> temperature = std::nullopt,
                                                   std::optional<std::uint32_t> max_tokens = std::nullopt) const;

private:
    std::string system_prompt_;
    std::vector<ChatMessage> messages_;
    ChatStats stats_;
};

// Separates `strix run` interactive chat from explicit `--prompt-ids` token-ID execution.
[[nodiscard]] RunInputClassification classify_run_input(const std::vector<std::string>& args);

} // namespace strix::cli
