#pragma once

#include "strix/serve/chat_template.hpp"
#include "strix/serve/inkling2_chat_input.hpp"

#include <cstdint>
#include <memory>
#include <vector>

namespace strix::serve {

class GenerationOutput;
struct ApiConfig;

// Wire grammar of the model's own reply. The prompt ends after the user turn, so the model frames its answer:
//   <|message_model|><|content_thinking|>THOUGHT<|end_message|><|message_model|><|content_text|>ANSWER<|end_message|>
// followed by the sampling end (the configured stop). A thinking frame goes to reasoning only, a text frame to content
// only (several concatenate), headers, <|end_message|> and the stop are never emitted, and an unterminated frame keeps
// what was produced. A tool frame (<|message_model|>NAME<|content_invoke_tool_json|>{"name":..,"args":{..}}<|end_message|>)
// never reaches content; it becomes a tool call only when the request declared a tool of that name and the frame's
// header NAME is the name in its body. A message of another role that the model goes on to write (<|message_user|>,
// <|message_system|>, <|message_tool|> ... <|end_message|>) is not the assistant's: none of its frames reaches
// content, reasoning or a tool call, and the next model message is parsed as usual. Text outside every message
// (a reply that never framed itself) stays content.
//
// The markers are single vocabulary tokens and the streaming parser decides on token ids, so marker text typed inside
// ordinary content stays content. The construction refuses a tokenizer that lacks an atomic marker of the model's own
// grammar; the other role headers are matched when the vocabulary holds them as one control token.
[[nodiscard]] std::shared_ptr<GenerationOutput> make_inkling2_output(std::shared_ptr<const BpeTokenizer> tokenizer,
                                                                      std::vector<std::uint32_t> stop_ids,
                                                                      Json tools = {});
// The same split of the decoded text (ApiConfig::output_parser): used where no token stream is attached. It can only
// see marker text, so it agrees with the streaming parser on every generation whose content holds no literal marker.
[[nodiscard]] AssistantOutput parse_inkling2_output(const std::string& text, bool thinking, const Json& tools);
// Binds both to a family's ApiConfig: output_parser, and a token-level presentation (GenerationJob::output) for every
// chat-shaped request (never /v1/completions, which stays raw token decoding).
void bind_inkling2_chat(ApiConfig& config, std::shared_ptr<const BpeTokenizer> tokenizer, std::vector<std::uint32_t> stop_ids);

}  // namespace strix::serve
