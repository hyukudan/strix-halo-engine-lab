#include "strix/serve/inkling2_chat.hpp"

#include "strix/model/bind.hpp"
#include "strix/model_data/inkling2_mini.hpp"
#include "strix/serve/api.hpp"
#include "strix/serve/chat_template_kit.hpp"
#include "strix/serve/engine.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <optional>
#include <span>
#include <stdexcept>
#include <string_view>
#include <utility>

// Native text binding of chat_template.jinja from the Inkling 2 Mini checkpoint.
// The role and content markers, effort aliases and tool envelopes belong to the checkpoint.
namespace strix::serve {

namespace inkling_dims = model_data::inkling2_mini::dims;

const BpeTokenizer::HfIdentity inkling2_mini_tokenizer_identity{
    "o200k", model::narrow<unsigned>(inkling_dims::vocab_out), model::narrow<unsigned>(inkling_dims::eos_token),
    "<|begin_of_text|>", 200028U};

namespace {

using chat_kit::compact_json;
using chat_kit::JsonKeyOrder;
using chat_kit::py_str;
using chat_kit::raise;
using chat_kit::truthy;

constexpr auto kModel = "<|message_model|>";
constexpr auto kSystem = "<|message_system|>";
constexpr auto kUser = "<|message_user|>";
constexpr auto kTool = "<|message_tool|>";
constexpr auto kText = "<|content_text|>";
constexpr auto kEnd = "<|end_message|>";
constexpr auto kThinking = "<|content_thinking|>";
constexpr auto kInvoke = "<|content_invoke_tool_json|>";
constexpr auto kSamplingEnd = "<|content_model_end_sampling|>";

void frame(std::string& out, std::string_view header, std::string_view kind, std::string_view body) {
    out.append(header).append(kind).append(body).append(kEnd);
}

std::string_view role_marker(std::string_view role) {
    if (role == "user") return kUser;
    if (role == "assistant") return kModel;
    if (role == "system") return kSystem;
    if (role == "tool") return kTool;
    raise("Unknown message role: " + std::string(role));
}

// The one effort rule: alias table and numeric range of the checkpoint template (null: its default 0.9).
double effort_number(const Json& effort) {
    double number = 0.9;
    if (effort.is_string()) {
        using Alias = std::pair<std::string_view, double>;
        constexpr std::array aliases{Alias{"none", 0.0}, Alias{"minimal", 0.1}, Alias{"low", 0.2},
                                     Alias{"medium", 0.7}, Alias{"high", 0.9}, Alias{"xhigh", 0.99}, Alias{"max", 0.99}};
        const auto key = strip(effort.as_string());
        bool found = false;
        for (const auto& [name, value] : aliases) {
            if (key != name) continue;
            number = value;
            found = true;
            break;
        }
        if (!found) raise("Unknown reasoning_effort: " + effort.as_string());
    } else if (effort.is_number()) {
        number = effort.as_double();
    } else if (effort.is_bool()) {
        number = effort.as_bool() ? 1.0 : 0.0;
    } else if (!effort.is_null()) {
        raise("reasoning_effort must be an alias or a number");
    }
    if (!std::isfinite(number) || number < 0.0 || number > 0.99)
        raise("reasoning_effort must be in [0.0, 0.99]");
    return number;
}

std::string effort_text(const Json& effort) {
    const double number = effort_number(effort);
    return number == 0.0 ? "0" : chat_kit::python_float(number);
}

void tool_declarations(std::string& out, const Json& tools) {
    if (!truthy(&tools)) return;
    if (!tools.is_array()) raise("tools must be an array");
    Json specs = Json::array();
    for (const auto& tool : tools.as_array()) {
        const auto& fn = chat_kit::tool_spec(tool);
        const auto* name = fn.find("name");
        if (!name || !name->is_string()) raise("tool declaration function name must be a string");
        const auto* description = fn.find("description");
        const auto* parameters = fn.find("parameters");
        const auto* type = tool.find("type");
        specs.push(Json(Json::Object{{"description", truthy(description) ? *description : Json("")},
                                    {"name", *name}, {"parameters", truthy(parameters) ? *parameters : Json::object()},
                                    {"type", truthy(type) ? *type : Json("function")}}));
    }
    frame(out, "<|message_system|>tool_declare", "<|content_xml|>", compact_json(specs, JsonKeyOrder::recursive));
}

void append_tool_name(std::string& header, const Json* id, const Json::Array& messages) {
    if (!id || !id->is_string() || id->as_string().empty()) return;
    for (const auto& message : messages) {
        const auto* role = message.find("role");
        const auto* calls = message.find("tool_calls");
        if (!role || !role->is_string() || role->as_string() != "assistant" || !calls || !calls->is_array()) continue;
        for (const auto& call : calls->as_array()) {
            const auto* call_id = call.find("id");
            const auto* fn = call.find("function");
            if (fn && call_id && call_id->is_string() && call_id->as_string() == id->as_string())
                header += py_str(fn->find("name"), "tool call name");
        }
    }
}

// images: the checkpoint template's image part, one <|content_image|> frame holding the placeholder the vision path
// expands to the tower rows (user and tool messages only). Off: image parts are refused as before.
void content_parts(std::string& out, std::string_view header, const Json& content, std::string_view role, bool images) {
    if (!content.is_array()) raise("message content must be text or an array of parts");
    for (const auto& part : content.as_array()) {
        if (part.is_string()) {
            frame(out, header, kText, part.as_string());
            continue;
        }
        const auto* type = part.find("type");
        const auto kind = py_str(type, "content part type");
        if (images && type && (kind == "image" || kind == "input_image" || kind == "image_url")) {
            if (role != "user" && role != "tool") raise("Image content is only supported for user and tool messages");
            frame(out, header, "<|content_image|>", kInkling2ImagePlaceholder);
            continue;
        }
        if (images && type && (kind == "audio" || kind == "input_audio" || kind == "audio_url"))
            raise("Inkling 2 does not accept audio input");
        if (type && kind != "text" && kind != "input_text")
            raise("Unsupported Inkling 2 Mini text content part type: " + kind);
        const auto* text = part.find("text");
        frame(out, header, kText, text && text->is_string() ? std::string_view(text->as_string()) : std::string_view{});
    }
}

void tool_calls(std::string& out, const Json& calls, const Json* assistant_name) {
    if (!calls.is_array()) raise("tool_calls must be an array");
    for (const auto& call : calls.as_array()) {
        const auto* fn = call.find("function");
        const auto* name = fn ? fn->find("name") : nullptr;
        if (!name || !name->is_string()) raise("tool call function name must be a string");
        if (truthy(assistant_name) && (!assistant_name->is_string() || assistant_name->as_string() != name->as_string()))
            raise("assistant name does not match its tool call name");
        const auto* args = fn->find("arguments");
        if (truthy(args) && !args->is_object()) raise("tool call arguments must be a parsed object");
        const auto args_text = truthy(args) ? compact_json(*args, JsonKeyOrder::top_level) : "{}";
        const auto body = "{\"name\":" + name->dump() + ",\"args\":" + args_text + "}";
        frame(out, std::string(kModel) + name->as_string(), kInvoke, body);
    }
}

}  // namespace

std::string render_inkling2_chat(const Json& messages, const Json& tools, const Json& reasoning_effort, bool images) {
    if (!messages.is_array()) raise("messages must be an array");
    std::string out;
    tool_declarations(out, tools);
    const auto effort = "Thinking effort level: " + effort_text(reasoning_effort);
    bool effort_emitted = false;
    for (const auto& message : messages.as_array()) {
        const auto role = py_str(message.find("role"), "message role");
        std::string header(role_marker(role));
        if (!effort_emitted && role != "system") {
            frame(out, kSystem, kText, effort);
            effort_emitted = true;
        }

        const bool assistant = role == "assistant";
        const auto* name = message.find("name");
        if ((assistant || role == "tool") && truthy(name)) header += py_str(name, "message name");
        else if (role == "tool") append_tool_name(header, message.find("tool_call_id"), messages.as_array());

        const auto* reasoning = message.find("reasoning_content");
        const auto* calls = message.find("tool_calls");
        const auto* content = message.find("content");
        if (assistant && truthy(reasoning)) frame(out, header, kThinking, py_str(reasoning, "reasoning content"));
        if (content && content->is_string()) {
            if (truthy(content) || !(assistant && (truthy(calls) || truthy(reasoning))))
                frame(out, header, kText, content->as_string());
        } else if (truthy(content)) {
            content_parts(out, header, *content, role, images);
        }
        if (assistant) {
            if (truthy(calls)) tool_calls(out, *calls, name);
            out += kSamplingEnd;
        }
    }
    if (!effort_emitted) frame(out, kSystem, kText, effort);
    return out;
}

std::string render_inkling2_http_chat(const Json& messages, const Json& tools, const Json& reasoning_effort) {
    if (!messages.is_array()) return render_inkling2_chat(messages, tools, reasoning_effort);
    auto normalized = Json::array();
    for (const auto& message : messages.as_array()) {
        const auto* content = message.find("content");
        if (!content || !content->is_array()) { normalized.push(message); continue; }
        auto parts = Json::array();
        for (const auto& part : content->as_array()) {
            const auto* type = part.find("type");
            if (type && type->is_string() &&
                (type->as_string() == "image" || type->as_string() == "input_image" || type->as_string() == "image_url"))
                raise("Inkling image input requires loaded vision weights and projector");
            const auto* text = part.find("text");
            if (type && type->is_string() && type->as_string() == "text" && text && text->is_string() &&
                text->as_string() == kInkling2ImagePlaceholder)
                parts.push(Json(Json::Object{{"type", Json("image")}}));
            else parts.push(part);
        }
        Json copy(Json::Object(message.as_object()));
        copy.set("content", std::move(parts));
        normalized.push(std::move(copy));
    }
    return render_inkling2_chat(normalized, tools, reasoning_effort, true);
}

namespace {
std::string render_request(std::string_view json, bool images) {
    const auto request = parse_request_json(json);
    const Json absent;
    if (request.is_array()) return render_inkling2_chat(request, absent, inkling2_reasoning_effort(nullptr), images);
    const auto* messages = request.find("messages");
    if (!messages) throw std::invalid_argument("expected a messages array or an object with messages");
    const auto* tools = request.find("tools");
    return render_inkling2_chat(*messages, tools ? *tools : absent,
                                inkling2_reasoning_effort(request.find("reasoning_effort")), images);
}
}  // namespace

Json inkling2_reasoning_effort(const Json* requested) {
    if (requested && !requested->is_null()) return *requested;
    return Json(std::string(model_data::inkling2_mini::chat::reasoning_effort));
}

bool inkling2_effort_is_none(const Json& reasoning_effort) { return effort_number(reasoning_effort) == 0.0; }

std::string render_inkling2_chat_request(std::string_view json) { return render_request(json, false); }

std::string render_inkling2_chat_media_request(std::string_view json) { return render_request(json, true); }

// ---- Reply wire grammar -----------------------------------------------------------------------------------------

namespace {

// other_role: the header of a message that is not the model's (the template's user, system and tool roles,
// role_marker above). A reply that goes on to write such a turn is not answering: its frames are never the
// assistant's content, reasoning or tool calls.
enum class Marker : std::uint8_t { model, thinking, text, invoke, end_message, stop, other_role };

// The first kRequiredMarkers entries are the model's own grammar: every Inkling 2 tokenizer must hold them as one
// token. The other role headers are bound when the vocabulary holds them as one control token.
constexpr std::size_t kRequiredMarkers = 6;
constexpr std::array<std::pair<Marker, std::string_view>, 9> kMarkerTexts{{
    {Marker::model, kModel}, {Marker::thinking, kThinking}, {Marker::text, kText},
    {Marker::invoke, kInvoke}, {Marker::end_message, kEnd}, {Marker::stop, kSamplingEnd},
    {Marker::other_role, kUser}, {Marker::other_role, kSystem}, {Marker::other_role, kTool}}};

// The frame state machine, shared by the token-id parser and the text parser: both only feed it markers and bytes.
class FrameParser {
public:
    explicit FrameParser(Json tools) : tools_(std::move(tools)) {}

    void marker(Marker kind) {
        if (phase_ == Phase::done) return;
        // Inside a message of another role only a message boundary counts: its content markers open no frame of
        // the assistant, so a generated user, system or tool turn reaches neither content, reasoning nor a call.
        if (phase_ == Phase::suppressed &&
            (kind == Marker::thinking || kind == Marker::text || kind == Marker::invoke))
            return;
        switch (kind) {
        case Marker::stop:
            abandon_call();
            phase_ = Phase::done;
            break;
        case Marker::model:
            abandon_call();
            phase_ = Phase::header;
            header_.clear();
            break;
        case Marker::other_role:
            abandon_call();
            phase_ = Phase::suppressed;
            header_.clear();
            break;
        case Marker::thinking:
            abandon_call();
            phase_ = Phase::thinking;
            break;
        case Marker::text:
            abandon_call();
            phase_ = Phase::text;
            reasoning_complete_ = true;
            break;
        case Marker::invoke:
            abandon_call();
            body_.clear();
            phase_ = Phase::invoke;
            break;
        case Marker::end_message:
            if (phase_ == Phase::invoke) close_call();
            else if (phase_ == Phase::thinking) reasoning_complete_ = true;
            phase_ = Phase::idle;
            header_.clear();  // the speaker name belongs to the message that just ended
            break;
        }
    }

    // Bytes outside any frame keep the model's framing mistakes visible as content (the bare-text fallback); header
    // bytes (the speaker name), a message of another role and anything after the stop are dropped.
    void bytes(std::string_view data) {
        switch (phase_) {
        case Phase::idle:
        case Phase::text: content_.append(data); break;
        case Phase::thinking: reasoning_.append(data); break;
        case Phase::header: header_.append(data); break;
        case Phase::invoke: body_.append(data); break;
        case Phase::suppressed:
        case Phase::done: break;
        }
    }

    void take(GenerationOutput::Delta& delta) {
        delta.reasoning = std::move(reasoning_);
        delta.content = std::move(content_);
        reasoning_.clear();
        content_.clear();
    }

    void finish(AssistantOutput& out) {
        abandon_call();
        out.tool_calls = calls_;
        out.call_complete.assign(calls_.size(), true);
        out.unfinished_call = unfinished_;
        out.reasoning_complete = reasoning_complete_;
    }

private:
    enum class Phase { idle, header, thinking, text, invoke, suppressed, done };

    void abandon_call() {
        if (phase_ != Phase::invoke) return;
        unfinished_ = true;
        body_.clear();
    }

    [[nodiscard]] bool declared(const std::string& name) const {
        if (!tools_.is_array()) return false;
        for (const auto& tool : tools_.as_array()) {
            try {
                const auto* declared_name = chat_kit::tool_spec(tool).find("name");
                if (declared_name && declared_name->is_string() && declared_name->as_string() == name) return true;
            } catch (const std::exception&) {}
        }
        return false;
    }

    // A closed tool frame becomes a call only for a declared tool with a well-formed body whose name is the frame's
    // own header (the template writes <|message_model|>NAME before the body that names NAME, tool_calls above): a
    // frame headed by one tool with a body that names another is dropped, like any other malformed frame.
    void close_call() {
        try {
            const auto body = parse_json(body_);
            const auto* name = body.find("name");
            const auto* args = body.find("args");
            if (name && name->is_string() && header_ == name->as_string() && declared(name->as_string()) &&
                (!args || args->is_object())) {
                Json call = Json::object();
                call.set("name", *name);
                call.set("arguments", args ? *args : Json::object());
                calls_.push(std::move(call));
            }
        } catch (const std::exception&) {}
        body_.clear();
    }

    Json tools_;
    Phase phase_ = Phase::idle;
    std::string header_, body_, reasoning_, content_;
    Json calls_ = Json::array();
    bool unfinished_ = false, reasoning_complete_ = false;
};

struct MarkerTable {
    std::array<std::uint32_t, kMarkerTexts.size()> ids{};
    std::vector<std::uint32_t> stops;

    MarkerTable(const BpeTokenizer& tokenizer, std::vector<std::uint32_t> stop_ids) : stops(std::move(stop_ids)) {
        for (std::size_t i = 0; i < ids.size(); ++i) {
            const auto text = kMarkerTexts[i].second;
            ids[i] = tokenizer.find(text);
            const bool atomic = ids[i] != UINT32_MAX && tokenizer.encode(text) == std::vector<std::uint32_t>{ids[i]} &&
                                (tokenizer.type(ids[i]) == BpeTokenizer::TokenType::control ||
                                 tokenizer.type(ids[i]) == BpeTokenizer::TokenType::user_defined);
            if (atomic) continue;
            if (i < kRequiredMarkers)
                throw std::invalid_argument("Inkling 2 tokenizer lacks an atomic marker: " + std::string(text));
            ids[i] = UINT32_MAX;  // a role header this vocabulary does not hold as one token: never matched
        }
        if (stops.empty()) throw std::invalid_argument("Inkling 2 reply parser needs a stop token");
    }

    [[nodiscard]] std::optional<Marker> find(std::uint32_t id) const {
        if (std::ranges::find(stops, id) != stops.end()) return Marker::stop;
        if (id == UINT32_MAX) return std::nullopt;
        for (std::size_t i = 0; i < ids.size(); ++i)
            if (ids[i] == id) return kMarkerTexts[i].first;
        return std::nullopt;
    }
};

class Inkling2Completion {
public:
    Inkling2Completion(std::shared_ptr<const BpeTokenizer> tokenizer, MarkerTable markers, Json tools)
        : tokenizer_(std::move(tokenizer)), markers_(std::move(markers)), frames_(std::move(tools)) {}

    void push(std::span<const std::uint32_t> ids, GenerationOutput& output) {
        for (const auto id : ids) {
            if (const auto kind = markers_.find(id)) {
                frames_.bytes(utf8_.flush());
                frames_.marker(*kind);
            } else if (id >= tokenizer_->vocab_size() || tokenizer_->type(id) == BpeTokenizer::TokenType::control) {
                continue;  // an unknown control token is never text
            } else {
                frames_.bytes(utf8_.push(tokenizer_->token_bytes(id)));
            }
            collect(output);
        }
        flush(output);
    }

    void finish(GenerationOutput& output) {
        frames_.bytes(utf8_.flush());
        collect(output);
        flush(output);
        frames_.finish(output.parsed);
    }

private:
    // Deltas leave in frame order whatever the batch size: the text of one token joins the pending delta of its own
    // kind, and a pending delta of the other kind is published first. A batch that holds a text frame and then a
    // thinking frame therefore streams content before reasoning, as one-token delivery does; within a kind the
    // batch is still one delta.
    void collect(GenerationOutput& output) {
        GenerationOutput::Delta delta;
        frames_.take(delta);
        if (!delta.reasoning.empty()) {
            if (!pending_.content.empty()) flush(output);
            pending_.reasoning += delta.reasoning;
        }
        if (!delta.content.empty()) {
            if (!pending_.reasoning.empty()) flush(output);
            pending_.content += delta.content;
        }
    }
    void flush(GenerationOutput& output) {
        output.publish({std::move(pending_.content), std::move(pending_.reasoning)});
        pending_.content.clear();
        pending_.reasoning.clear();
    }

    std::shared_ptr<const BpeTokenizer> tokenizer_;
    MarkerTable markers_;
    FrameParser frames_;
    Utf8StreamDecoder utf8_;
    GenerationOutput::Delta pending_;  // text of one kind (content or reasoning), not yet published
};

std::shared_ptr<GenerationOutput> make_output(std::shared_ptr<const BpeTokenizer> tokenizer, MarkerTable markers, Json tools) {
    auto output = std::make_shared<GenerationOutput>();
    output->tool_frames_parsed = true;
    auto parser = std::make_shared<Inkling2Completion>(std::move(tokenizer), std::move(markers), std::move(tools));
    const std::weak_ptr<GenerationOutput> weak = output;
    output->consume_tokens = [parser, weak](std::span<const std::uint32_t> ids) {
        if (const auto presentation = weak.lock()) parser->push(ids, *presentation);
        return true;
    };
    output->finish_tokens = [parser, weak] {
        if (const auto presentation = weak.lock()) parser->finish(*presentation);
    };
    return output;
}

bool chat_route(std::string_view path) {
    return path == "/v1/chat/completions" || path == "/v1/messages" || path == "/v1/responses";
}

}  // namespace

std::shared_ptr<GenerationOutput> make_inkling2_output(std::shared_ptr<const BpeTokenizer> tokenizer,
                                                       std::vector<std::uint32_t> stop_ids, Json tools) {
    if (!tokenizer) throw std::invalid_argument("Inkling 2 tokenizer is required");
    MarkerTable markers(*tokenizer, std::move(stop_ids));
    return make_output(std::move(tokenizer), std::move(markers), std::move(tools));
}

AssistantOutput parse_inkling2_output(const std::string& text, bool, const Json& tools) {
    FrameParser frames(tools);
    GenerationOutput::Delta delta;
    AssistantOutput out;
    std::string_view rest = text;
    while (!rest.empty()) {
        std::size_t at = std::string_view::npos;
        std::optional<Marker> kind;
        std::size_t length = 0;
        for (const auto& [marker, marker_text] : kMarkerTexts) {
            const auto hit = rest.find(marker_text);
            if (hit == std::string_view::npos || hit >= at) continue;
            at = hit;
            kind = marker;
            length = marker_text.size();
        }
        if (!kind) {
            frames.bytes(rest);
            break;
        }
        frames.bytes(rest.substr(0, at));
        frames.marker(*kind);
        rest.remove_prefix(at + length);
    }
    frames.take(delta);
    frames.finish(out);
    out.reasoning = std::move(delta.reasoning);
    out.content = std::move(delta.content);
    return out;
}

void bind_inkling2_chat(ApiConfig& config, std::shared_ptr<const BpeTokenizer> tokenizer, std::vector<std::uint32_t> stop_ids) {
    if (!tokenizer) throw std::invalid_argument("Inkling 2 tokenizer is required");
    const MarkerTable markers(*tokenizer, std::move(stop_ids));
    config.output_parser = [](const std::string& text, bool thinking, const Json& tools) {
        return parse_inkling2_output(text, thinking, tools);
    };
    config.prepare_job = [tokenizer, markers, previous = std::move(config.prepare_job)](
        const HttpRequest& request, const Json& body, GenerationJob& job) {
        if (previous) previous(request, body, job);
        if (!chat_route(request.path)) return;  // raw completions keep plain token decoding
        const auto* tools = body.find("tools");
        job.output = make_output(tokenizer, markers, tools ? *tools : Json{});
    };
}

}  // namespace strix::serve
