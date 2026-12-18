#pragma once

#include "strix/serve/chat_template.hpp"
#include "strix/serve/json.hpp"

#include <string>
#include <string_view>

// Pieces shared by the natively rendered chat templates (the Jinja semantics HF transformers applies) and the
// key/value tool-call grammar that several templates use with their own spellings:
//   CALL_START name KEY_START k KEY_END VALUE_START v VALUE_END ... CALL_END
// GLM-5 writes it with <tool_call>/<arg_key>/<arg_value>, another dialect with the ":opensource" forms inside an outer
// <tool_calls:opensource> block.
namespace strix::serve::chat_kit {

[[noreturn]] void raise(const std::string& message);  // throws ChatTemplateError

// Python truthiness of a value (absent = Jinja undefined = false).
[[nodiscard]] bool truthy(const Json* v);
// {{ value }}: Python str() of a scalar ("None", "True", the number's source text); undefined prints nothing.
// An object or array would print as a Python repr: rejected with `what` in the message.
[[nodiscard]] std::string py_str(const Json* v, const char* what);
// A tool as the template sees it: its `function` member when it has one.
[[nodiscard]] const Json& tool_spec(const Json& tool);
// The tool's members in order without defer_loading and strict, as '"k": ' + tojson(v, ensure_ascii=False) joined by ", ".
[[nodiscard]] std::string tool_to_json(const Json& tool);
// A tool call's arguments as an object: an object, or a JSON string holding one (empty text = {}).
[[nodiscard]] Json call_arguments(const Json& call, const std::string& name);

// Python float text for finite values (shortest round-trip with Python's fixed/exponent cutoffs).
[[nodiscard]] std::string python_float(double value);

// Compact Jinja tojson output with UTF-8 kept, Python number spelling and optional object-key sorting.
// Top-level sorting leaves the order of members in nested objects intact.
enum class JsonKeyOrder { preserve, top_level, recursive };
[[nodiscard]] std::string compact_json(const Json& value, JsonKeyOrder order = JsonKeyOrder::preserve);

// Jinja-style JSON with comma/colon spacing and the same number and key semantics.
[[nodiscard]] std::string spaced_json(const Json& value, JsonKeyOrder order = JsonKeyOrder::preserve);

// The spellings of one template's key/value tool-call grammar.
struct KvToolGrammar {
    std::string_view think_end;    // ends the reasoning block
    std::string_view calls_start;  // optional outer block opener ("" = none); content also ends at it
    std::string_view call_start, call_end, key_start, key_end, value_start, value_end;
};

// The generated text of one assistant turn. reasoning_open: generation starts inside the reasoning block (the text
// before think_end is the reasoning; without think_end all of it is). Otherwise all text is content. The content
// ends at the first calls_start / call_start; each call's values are typed by its request tool's parameter schema
// (JSON-parsed when the schema type is not string and the value parses, else kept as text).
[[nodiscard]] AssistantOutput parse_kv_tool_output(const std::string& text, bool reasoning_open, const KvToolGrammar& grammar,
                                                   const Json& tools);

// Namespaced XML invoke tool-call grammar:
//   NS<tool_call> NS<invoke name="fn"> NS<param>val NS</param> ... NS</invoke> NS</tool_call>
// Nested elements recursively decode into JSON objects, and sequences of NS<item>...</item> into JSON arrays.
// Leaves are typed against the matching tool parameter schema (JSON-parsed when non-string and valid JSON, else string).
[[nodiscard]] AssistantOutput parse_namespaced_xml_output(const std::string& text, bool reasoning_open,
                                                          std::string_view think_begin, std::string_view think_end,
                                                          std::string_view ns, const Json& tools);

}  // namespace strix::serve::chat_kit
