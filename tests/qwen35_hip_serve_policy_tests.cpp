// Host-only HTTP requests through the dense HIP binding, session owner and packed cohort.
#include "../apps/hip_qwen35_serve_policy.hpp"
#include "strix/serve/api.hpp"
#include "strix/serve/packed_slot_cohort.hpp"

#include <algorithm>
#include <cstdint>
#include <iostream>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

namespace {
namespace q = strix::qwen35;
namespace sv = strix::serve;
using Ids = std::vector<std::uint32_t>;
using sv::Json;

void check(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}
const Json& at(const Json& value, std::string_view key) {
    if (const auto* field = value.find(key)) return *field;
    throw std::runtime_error("missing field " + std::string(key) + " in " + value.dump());
}

// Byte IDs equal their byte values. The separator encodes as two separate rows.
std::shared_ptr<const sv::BpeTokenizer> tokenizer(bool closing_control) {
    std::vector<std::string> tokens;
    std::vector<std::int32_t> types;
    unsigned extra = 0;
    for (unsigned b = 0; b < 256; ++b) {
        const auto cp = (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || b >= 174 ? b : 256 + extra++;
        if (cp < 128) tokens.emplace_back(1, static_cast<char>(cp));
        else tokens.push_back({static_cast<char>(0xc0 | (cp >> 6)), static_cast<char>(0x80 | (cp & 63))});
        types.push_back(1);
    }
    for (const auto* special : {"<|endoftext|>", "<|im_start|>", "<|im_end|>", "<think>", "</think>"}) {
        tokens.emplace_back(special);
        types.push_back(3);
    }
    if (!closing_control) types.back() = 1;
    return sv::BpeTokenizer::from_parts(std::move(tokens), std::move(types), {}, "qwen35");
}

enum class Script { repeat, natural, early_eos };

// The target keeps thinking until it actually receives the closing ID. A committed answer
// must be preceded by the entire forced separator, even when a context draft crosses the limit.
struct Slot {
    const sv::BpeTokenizer& tokens;
    Script script;
    Ids pending{}, committed{}, winners{};
    std::size_t widest = 0;
    unsigned resets = 0;
    std::uint32_t vocab() const { return static_cast<std::uint32_t>(tokens.vocab_size()); }
    void configure_slots(std::uint32_t n) { check(n == 1, "wrong slot count"); }
    void reset_slot(std::uint32_t) { ++resets; committed.clear(); }
    void release_slot(std::uint32_t) { check(pending.empty(), "pending rows on release"); }
    void forward_slots(std::span<const strix::session::SlotRows> groups, std::span<const std::uint32_t> ids,
                       std::uint32_t eager, std::span<std::uint32_t> top) {
        check(groups.size() == 1 && pending.empty(), "unexpected packed group");
        winners.assign(ids.size(), 'R');
        if (!eager) {
            pending.assign(ids.begin(), ids.end());
            widest = std::max(widest, ids.size());
            for (std::size_t i = 0; i < ids.size(); ++i) {
                if (ids[i] == 'A' || script == Script::early_eos) winners[i] = tokens.find("<|im_end|>");
                else if (ids[i] == tokens.find("</think>") || ids[i] == '\n') winners[i] = 'A';
                else if (script == Script::natural) winners[i] = tokens.find("</think>");
            }
        }
        std::ranges::copy(winners, top.begin());
    }
    void read_slot_logits(std::uint32_t row, std::span<float> out) const {
        std::ranges::fill(out, -30.0F);
        out[winners.at(row)] = 30.0F;
    }
    void commit_slots(std::span<const std::uint32_t> keep) {
        check(keep.size() == 1 && keep[0] <= pending.size(), "invalid commit");
        committed.insert(committed.end(), pending.begin(), pending.begin() + keep[0]);
        pending.clear();
    }
};

struct Response final : sv::HttpResponseWriter {
    using Headers = std::vector<std::pair<std::string, std::string>>;
    int status = 0;
    std::string body;
    void send(int code, std::string_view, std::string_view text, const Headers&) override {
        status = code;
        body = text;
    }
    bool begin_stream(int code, std::string_view, const Headers&) override { status = code; return true; }
    bool write(std::string_view text) override { body += text; return true; }
    void end_stream() override {}
    bool client_gone() const override { return false; }
};

Json request(int limit = 16, int room = 8, int maximum = 32) {
    auto body = sv::parse_json(R"({"messages":[{"role":"user","content":"Hi"}],"enable_thinking":true})");
    body.set("max_tokens", maximum);
    Json policy = Json::object();
    policy.set("thinking_policy", "thinking-budget-v1");
    policy.set("max_thinking_tokens", limit);
    policy.set("answer_room_tokens", room);
    body.set("strix", std::move(policy));
    return body;
}

void exercise(Script script, bool drafts, bool sampled, bool control = true) {
    auto tok = tokenizer(control);
    Slot slot{*tok, script};
    sv::PackedSlotCohort<Slot> backend(slot, 1, 128, 512);
    backend.set_prompt_passes({512, 1, true});
    sv::CohortConfig plan;
    plan.prompt_slice = 512;
    plan.context_draft = plan.sampled_drafts = drafts;
    if (!drafts) plan.max_draft = 0;
    sv::GenerationQueue queue(8);
    sv::CohortSession session(queue, backend, plan, q::dense_packed_job_hooks(slot.vocab()));
    session.set_fake_clock(1.0);
    sv::ApiConfig config;
    session.configure_api(config);
    config.model_id = "qwen3.8-27b";
    config.infer_filter_temperature = true;
    config.stop_tokens = q::dense_stop_tokens(*tok);
    sv::ApiService api(std::move(config), tok, queue, backend.max_positions(), backend.supports_final_logits());
    std::jthread worker([&](std::stop_token stop) {
        const std::stop_callback shutdown(stop, [&] { queue.shutdown(); });
        session.runtime().run();
    });
    const auto call = [&](Json body, int expected = 200) {
        sv::HttpRequest http;
        http.method = body.is_null() ? "GET" : "POST";
        http.target = http.path = body.is_null() ? "/v1/capabilities" : "/v1/chat/completions";
        http.headers.emplace_back("content-type", "application/json");
        if (!body.is_null()) http.body = body.dump();
        Response response;
        api.handle(http, response);
        if (response.status != expected) throw std::runtime_error("unexpected HTTP response " + response.body);
        return sv::parse_json(response.body);
    };
    const auto capabilities = call({});
    check(at(capabilities, "thinking_budget").as_bool() == control &&
          at(at(capabilities, "sampling"), "sampled_thinking_budget").as_bool() == control,
          "budget capabilities disagree with tokenizer");
    const auto& policy = at(capabilities, "thinking_budget_policy");
    if (!control) {
        check(policy.is_null(), "invalid closing control still advertised");
        call(request(), 400);
        check(slot.resets == 0, "unusable closing token reached the model");
        return;
    }
    check(policy.as_string() == "thinking-budget-v1", "wrong thinking policy");
    check(at(at(capabilities, "logit_transforms"), "execution").as_string() == (drafts ? "mtp-host" : "serial-host"),
          "host selection capability ignored the draft switch");
    auto disabled = request();
    disabled.set("enable_thinking", false);
    call(disabled, 400);
    call(request(0), 400);
    call(request(1, 30, 32), 400);
    check(slot.resets == 0, "invalid budget reached the model");

    auto body = request();
    body.set("temperature", sampled ? 0.7 : 0.0);
    if (sampled) {
        body.set("seed", 181);
        body.set("top_p", 0.95);
        body.set("top_k", 20);
        body.set("presence_penalty", 1.5);
    }
    const auto result = call(body);
    const auto& receipt = at(result, "strix");
    const auto& budget = at(receipt, "thinking");
    const auto& ids = at(budget, "forced_ids").as_array();
    const auto& message = at(at(result, "choices").as_array().at(0), "message");
    if (script == Script::early_eos) {
        check(ids.empty() && at(budget, "status").as_string() == "incomplete" &&
              at(budget, "reason").as_string() == "reasoning_eos", "EOS during reasoning");
        return;
    }
    const bool forced = script == Script::repeat;
    check(at(budget, "status").as_string() == "complete" &&
          at(budget, "closure").as_string() == (forced ? "forced" : "natural") &&
          at(budget, "reasoning_tokens").as_int() == (forced ? 16 : 1), "wrong budget verdict");
    const auto closing = tok->find("</think>");
    const Ids closure{closing, '\n', '\n'};
    check(ids.size() == (forced ? closure.size() : 0U), "wrong forced length");
    for (std::size_t i = 0; i < ids.size(); ++i) check(ids[i].as_int() == closure[i], "wrong forced ID");
    Ids expected(forced ? 16U : 1U, 'R');
    expected.push_back(closing);
    if (forced) expected.insert(expected.end(), 2, '\n');
    expected.push_back('A');
    check(slot.committed == expected, "model did not consume the exact closing sequence");
    check(at(message, "reasoning_content").as_string() == std::string(forced ? 16U : 1U, 'R'),
          "reasoning content did not end at the committed control");
    check(at(message, "content").as_string() == (forced ? "\n\nA" : "A"), "answer split at wrong boundary");
    if (forced) {
        check((slot.widest > 1) == drafts &&
              (at(receipt, "mtp_proposed").as_int() > 0) == drafts &&
              (at(receipt, "mtp_accepted").as_int() > 0) == drafts &&
              at(receipt, "selection_execution").as_string() == (drafts ? "mtp-host" : "serial-host"),
              "draft receipt disagrees with verified rows");
        if (sampled) check(at(at(receipt, "transform"), "presence").as_double() == 1.5 &&
                           at(receipt, "sampling_effective").as_string() == "sample", "lost penalty or sampling");
        // Explicit answer room can move the budget boundary to the prompt's first output.
        const auto immediate = call(request(20, 2, 5));
        const auto& early = at(at(immediate, "strix"), "thinking");
        check(at(early, "reasoning_tokens").as_int() == 0 && slot.committed == Ids{closing, '\n', '\n', 'A'},
              "answer reservation did not force immediate closure");
    }
}
}  // namespace

int main() try {
    for (const bool drafts : {false, true}) {
        exercise(Script::repeat, drafts, false);
        exercise(Script::repeat, drafts, true);
    }
    exercise(Script::natural, true, true);
    exercise(Script::early_eos, true, false);
    exercise(Script::repeat, true, false, false);
    return 0;
} catch (const std::exception& error) {
    std::cerr << "FAIL: " << error.what() << '\n';
    return 1;
}
