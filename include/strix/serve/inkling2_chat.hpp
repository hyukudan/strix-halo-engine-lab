#pragma once

#include "strix/serve/bpe_tokenizer.hpp"
#include "strix/serve/chat_template.hpp"
#include "strix/serve/json.hpp"

#include <cstdint>
#include <memory>
#include <vector>

namespace strix::serve {

class GenerationOutput;
struct ApiConfig;

extern const BpeTokenizer::HfIdentity inkling2_mini_tokenizer_identity;

// Text binding of the Inkling 2 Mini checkpoint's chat_template.jinja. Effort is an
// alias, a number in [0, 0.99], or null for the default. Messages support text parts
// and the template's tool protocol. With images, an image part (image, input_image, image_url) of a user or tool
// message renders the template's frame <|content_image|><|unused_200054|><|end_message|>; the placeholder is expanded
// to the tower rows by the vision path (src/inkling2/inkling2_vision.hpp). Without images they are refused.
// The checkpoint template emits no BOS or assistant generation prefix.
[[nodiscard]] std::string render_inkling2_chat(const Json& messages, const Json& tools = {},
                                              const Json& reasoning_effort = {}, bool images = false);

inline constexpr std::string_view kInkling2ImagePlaceholder = "<|unused_200054|>";

// HTTP media normalization replaces each loaded image part with one placeholder text part. Restore its model
// frame before rendering. Raw image parts still refuse when no loaded adapter normalized them.
[[nodiscard]] std::string render_inkling2_http_chat(const Json& messages, const Json& tools = {},
                                                   const Json& reasoning_effort = {});

// The reasoning effort a request renders with: its own reasoning_effort when present and not null, else the model's
// chat default (models/inkling2-mini.toml [chat] reasoning_effort, "none" = the served effort). The one resolver of the
// command line (render_inkling2_chat_request) and the server (inkling2_mini_serve.cpp prepare_chat).
[[nodiscard]] Json inkling2_reasoning_effort(const Json* requested);

// True when the effort renders as the template's level 0: the alias "none" and the numbers 0 / 0.0 (and false). It reads
// the same alias table and numeric rule as the renderer; an invalid effort throws the template's own ChatTemplateError.
// The served effort is level 0 (the model's chat default), so the server admits exactly what this accepts.
[[nodiscard]] bool inkling2_effort_is_none(const Json& reasoning_effort);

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

// A request body (a messages array, or an object with messages and optional tools / reasoning_effort), rendered with
// inkling2_reasoning_effort: the command line's --messages file.
[[nodiscard]] std::string render_inkling2_chat_request(std::string_view json);
// The same request with images on: image parts (as the shared media layer normalizes them) render the frame.
[[nodiscard]] std::string render_inkling2_chat_media_request(std::string_view json);

}  // namespace strix::serve
