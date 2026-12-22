#include "strix/cli/chat_repl.hpp"
#include "strix/cli/launch_planner.hpp"
#include "strix/serve/json.hpp"

#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <string>
#include <string_view>
#include <vector>

namespace {

int g_failures = 0;

void check(bool condition, std::string_view label, const char* file, int line) {
    if (!condition) {
        std::cerr << "FAIL [" << file << ":" << line << "] " << label << '\n';
        ++g_failures;
    }
}

#define CHECK(cond) check((cond), #cond, __FILE__, __LINE__)

constexpr std::uint64_t GiB(std::uint64_t n) {
    return n * 1024ULL * 1024ULL * 1024ULL;
}

void test_single_fit() {
    strix::cli::LaunchPlanInput in;
    in.model_name = "qwen3.8-flash";
    in.memory.weights_bytes = GiB(20);
    in.memory.kv_per_slot_bytes = GiB(4);
    in.memory.workspace_bytes = GiB(2);
    in.memory.safety_margin_bytes = GiB(2);
    in.memory.supports_drafter = true;
    in.memory.drafter_bytes = GiB(1);
    in.memory.default_context = 16384;
    in.memory.default_slots = 1;
    in.nodes.push_back({"node-0", "Strix-A", GiB(128), GiB(96), true, "id-abc", 0});

    const auto plan = strix::cli::build_launch_plan(in);
    CHECK(plan.admitted());
    CHECK(plan.mode == strix::cli::LaunchMode::single);
    CHECK(plan.model_name == "qwen3.8-flash");
    CHECK(plan.profile == strix::cli::LaunchProfile::exact);
    CHECK(plan.context == 16384);
    CHECK(plan.slots == 1);
    CHECK(plan.drafter);
    CHECK(!plan.disk_tier);
    CHECK(plan.api_url == "http://127.0.0.1:8080");
    CHECK(plan.whole_required_bytes == GiB(29));
    CHECK(plan.nodes.size() == 1);
    CHECK(plan.nodes[0].role == strix::cli::NodeRole::single);
    CHECK(plan.nodes[0].fits);

    const auto banner = plan.format_startup_banner();
    CHECK(banner.find("qwen3.8-flash") != std::string::npos);
    CHECK(banner.find("profile exact") != std::string::npos);
    CHECK(banner.find("single node") != std::string::npos);
    CHECK(banner.find("http://127.0.0.1:8080") != std::string::npos);

    const auto json = plan.to_json();
    CHECK(json.find("schema")->as_string() == "strix-launch-plan/v1");
    CHECK(json.find("model")->as_string() == "qwen3.8-flash");
    CHECK(json.find("mode")->as_string() == "single");
    CHECK(json.find("admitted")->as_bool());
    CHECK(json.find("profile")->as_string() == "exact");
    CHECK(json.find("reason")->as_string() == plan.reason);
    CHECK(json.find("api_url")->as_string() == plan.api_url);
}

void test_replica_selection() {
    strix::cli::LaunchPlanInput in;
    in.model_name = "qwen4-35b-a3b";
    in.memory.weights_bytes = GiB(40);
    in.memory.kv_per_slot_bytes = GiB(8);
    in.memory.workspace_bytes = GiB(4);
    in.memory.safety_margin_bytes = GiB(4);
    in.overrides.profile = strix::cli::LaunchProfile::fast;
    in.overrides.slots = 2;
    in.overrides.pair_requested = true;
    in.nodes.push_back({"node-0", "Strix-A", GiB(128), GiB(110), true, "exec-hash-1", 0});
    in.nodes.push_back({"node-1", "Strix-B", GiB(128), GiB(110), true, "exec-hash-1", 0});
    in.link = {"usb4", 2, true, 32.0, true, true, ""};

    const auto plan = strix::cli::build_launch_plan(in);
    CHECK(plan.admitted());
    CHECK(plan.mode == strix::cli::LaunchMode::replica);
    CHECK(plan.profile == strix::cli::LaunchProfile::fast);
    CHECK(plan.slots == 2);
    CHECK(plan.api_url == "http://127.0.0.1:8090"); // router default port
    CHECK(plan.nodes.size() == 2);
    CHECK(plan.nodes[0].role == strix::cli::NodeRole::replica);
    CHECK(plan.nodes[1].role == strix::cli::NodeRole::replica);
    CHECK(plan.reason.find("2 nodes") != std::string::npos);

    const auto banner = plan.format_startup_banner();
    CHECK(banner.find("replica across 2 nodes") != std::string::npos);
    CHECK(banner.find("usb4, 2 streams, measured") != std::string::npos);
    CHECK(banner.find("http://127.0.0.1:8090") != std::string::npos);
}

void test_split_fallback_and_tcp_notice() {
    strix::cli::LaunchPlanInput in;
    in.model_name = "deepseek-v4.1-flash";
    in.memory.weights_bytes = GiB(140);
    in.memory.kv_per_slot_bytes = GiB(8);
    in.memory.workspace_bytes = GiB(6);
    in.memory.safety_margin_bytes = GiB(4);
    in.memory.supports_split = true;
    in.memory.supports_drafter = true;
    in.memory.drafter_bytes = GiB(2);
    in.overrides.profile = strix::cli::LaunchProfile::fast;
    in.nodes.push_back({"node-0", "Strix-A", GiB(128), GiB(112), true, "ds41-id-9", 0});
    in.nodes.push_back({"node-1", "Strix-B", GiB(128), GiB(112), true, "ds41-id-9", 0});
    in.link = {"usb4", 2, true, 30.5, true, true, ""};

    const auto plan = strix::cli::build_launch_plan(in);
    CHECK(plan.admitted());
    CHECK(plan.mode == strix::cli::LaunchMode::split);
    CHECK(plan.model_name == "deepseek-v4.1-flash");
    CHECK(plan.api_url == "http://127.0.0.1:8080");
    CHECK(plan.reason == "does not fit on one node");
    CHECK(plan.nodes[0].role == strix::cli::NodeRole::split);
    CHECK(plan.nodes[1].role == strix::cli::NodeRole::split);
    CHECK(plan.nodes[0].fits && plan.nodes[1].fits);

    const auto explain = plan.format_explain();
    CHECK(explain.find("Launch plan explanation") != std::string::npos);
    CHECK(explain.find("model:          deepseek-v4.1-flash") != std::string::npos);
    CHECK(explain.find("mode:           split") != std::string::npos);
    CHECK(explain.find("reason:         does not fit on one node") != std::string::npos);
    CHECK(explain.find("profile:        fast") != std::string::npos);
    CHECK(explain.find("whole_required:") != std::string::npos);
    CHECK(explain.find("split_per_node:") != std::string::npos);
    CHECK(explain.find("identity=ds41-id-9") != std::string::npos);

    // TCP transport should warn about slow link.
    in.link = {"tcp", 1, true, 1.0, true, true, ""};
    const auto tcp_plan = strix::cli::build_launch_plan(in);
    CHECK(tcp_plan.mode == strix::cli::LaunchMode::split);
    CHECK(tcp_plan.reason.find("slow link") != std::string::npos);
    CHECK(tcp_plan.format_startup_banner().find("slow link") != std::string::npos);
}

void test_identity_mismatch_refusal() {
    strix::cli::LaunchPlanInput in;
    in.model_name = "qwen4-35b-a3b";
    in.memory.weights_bytes = GiB(30);
    in.memory.kv_per_slot_bytes = GiB(4);
    in.memory.safety_margin_bytes = GiB(2);
    in.overrides.pair_requested = true;
    in.nodes.push_back({"rtx-0", "RTX-6000", GiB(96), GiB(90), false, "cuda-fp8-v1", 0});
    in.nodes.push_back({"strix-0", "Strix-Halo", GiB(128), GiB(110), true, "hip-mxf8-v1", 0});

    const auto plan = strix::cli::build_launch_plan(in);
    CHECK(!plan.admitted());
    CHECK(plan.mode == strix::cli::LaunchMode::refuse_does_not_fit);
    CHECK(plan.refusal_code == "identity_mismatch");
    CHECK(plan.model_name == "qwen4-35b-a3b"); // never switched models
    CHECK(plan.reason.find("cuda-fp8-v1") != std::string::npos);
    CHECK(plan.reason.find("hip-mxf8-v1") != std::string::npos);
    CHECK(plan.nodes[0].role == strix::cli::NodeRole::refused);
    CHECK(plan.nodes[1].role == strix::cli::NodeRole::refused);

    // Without --pair, auto mode falls back to a single fitting node instead of pairing mismatched identities.
    in.overrides.pair_requested = false;
    const auto auto_plan = strix::cli::build_launch_plan(in);
    CHECK(auto_plan.admitted());
    CHECK(auto_plan.mode == strix::cli::LaunchMode::single);
    CHECK(auto_plan.reason.find("mismatched execution_identity") != std::string::npos);
}

void test_does_not_fit_refusal() {
    strix::cli::LaunchPlanInput in;
    in.model_name = "huge-model";
    in.memory.weights_bytes = GiB(300);
    in.memory.kv_per_slot_bytes = GiB(16);
    in.memory.workspace_bytes = GiB(16);
    in.memory.safety_margin_bytes = GiB(8);
    in.memory.supports_split = true;
    in.nodes.push_back({"node-0", "A", GiB(128), GiB(110), true, "id-1", 0});
    in.nodes.push_back({"node-1", "B", GiB(128), GiB(110), true, "id-1", 0});

    const auto plan = strix::cli::build_launch_plan(in);
    CHECK(!plan.admitted());
    CHECK(plan.mode == strix::cli::LaunchMode::refuse_does_not_fit);
    CHECK(plan.refusal_code == "does_not_fit");
    CHECK(plan.model_name == "huge-model");
    CHECK(!plan.nodes[0].fits && !plan.nodes[1].fits);
    CHECK(plan.format_explain().find("refusal_code:   does_not_fit") != std::string::npos);
    CHECK(plan.to_json().find("admitted")->as_bool() == false);
    CHECK(plan.to_json().find("refusal_code")->as_string() == "does_not_fit");
}

void test_chat_request_builder_and_sse_parser() {
    strix::cli::ChatSession session("You are concise.");
    session.add_user_message("Hello!");
    const std::string body = session.build_request_json("qwen3.8-flash", true, 0.2, 256);
    const auto parsed_req = strix::serve::parse_json(body);
    CHECK(parsed_req.find("model")->as_string() == "qwen3.8-flash");
    CHECK(parsed_req.find("stream")->as_bool() == true);
    CHECK(parsed_req.find("max_tokens")->as_int() == 256);
    CHECK(parsed_req.find("stream_options")->find("include_usage")->as_bool() == true);
    const auto& msgs = parsed_req.find("messages")->as_array();
    CHECK(msgs.size() == 2);
    CHECK(msgs[0].find("role")->as_string() == "system");
    CHECK(msgs[1].find("role")->as_string() == "user");
    CHECK(msgs[1].find("content")->as_string() == "Hello!");

    // Multi-chunk SSE stream with reasoning_content, content, finish_reason, usage, error, and [DONE].
    strix::cli::SseChatParser parser;
    const std::string_view part1 =
        ": keepalive\r\n"
        "\r\n"
        "data: {\"id\":\"c1\",\"model\":\"qwen3.8-flash\",\"choices\":[{\"delta\":{\"reasoning_content\":\"think \"}}]}\r\n"
        "data: {\"id\":\"c1\",\"choices\":[{\"delta\":{\"content\":\"Hi";
    const std::string_view part2 =
        " there\"},\"finish_reason\":\"stop\"}],\"usage\":{\"prompt_tokens\":10,\"completion_tokens\":5,\"total_tokens\":15}}\n"
        "data: {\"error\":{\"message\":\"context limit exceeded\",\"type\":\"invalid_request_error\",\"code\":\"ctx_overflow\"}}\n"
        "data: {\"error\":\"upstream unavailable\"}\n"
        "data: {not-json}\n"
        "data: [DONE]\n";

    auto events = parser.feed(part1);
    const auto more = parser.feed(part2);
    events.insert(events.end(), more.begin(), more.end());
    const auto tail = parser.flush();
    events.insert(events.end(), tail.begin(), tail.end());

    CHECK(events.size() == 6);
    CHECK(events[0].reasoning_delta == "think ");
    CHECK(events[0].content_delta.empty());
    CHECK(events[0].model == "qwen3.8-flash");

    CHECK(events[1].content_delta == "Hi there");
    CHECK(events[1].finish_reason.has_value() && *events[1].finish_reason == "stop");
    CHECK(events[1].usage.has_value() && events[1].usage->prompt_tokens == 10 &&
          events[1].usage->completion_tokens == 5 && events[1].usage->total_tokens == 15);

    CHECK(events[2].error.has_value());
    CHECK(events[2].error->message == "context limit exceeded");
    CHECK(events[2].error->type == "invalid_request_error");
    CHECK(events[2].error->code == "ctx_overflow");

    CHECK(events[3].error.has_value());
    CHECK(events[3].error->message == "upstream unavailable");

    CHECK(events[4].error.has_value());
    CHECK(events[4].error->type == "parse_error");

    CHECK(events[5].done);

    // Record turn + usage and verify slash commands.
    session.add_assistant_message("Hi there", events[0].reasoning_delta.size());
    session.record_usage(*events[1].usage);

    const auto stats_cmd = strix::cli::parse_slash_command("/stats");
    CHECK(stats_cmd.kind == strix::cli::SlashCommandKind::stats);
    const auto stats_res = session.apply_slash_command(stats_cmd);
    CHECK(stats_res.handled && !stats_res.should_exit);
    CHECK(stats_res.output.find("turns=1") != std::string::npos);
    CHECK(stats_res.output.find("total_tokens=15") != std::string::npos);
    CHECK(stats_res.output.find("reasoning_chars=6") != std::string::npos);

    const auto sys_res = session.apply_slash_command(strix::cli::parse_slash_command("/system Be brief."));
    CHECK(sys_res.handled && session.system_prompt() == "Be brief.");

    const auto clr_res = session.apply_slash_command(strix::cli::parse_slash_command("/clear"));
    CHECK(clr_res.handled && session.messages().empty());

    const auto exit_res = session.apply_slash_command(strix::cli::parse_slash_command("/exit"));
    CHECK(exit_res.handled && exit_res.should_exit);
}

void test_prompt_ids_separation_contract() {
    const auto chat_mode = strix::cli::classify_run_input({"--generate", "128"});
    CHECK(chat_mode.mode == strix::cli::RunInputMode::chat);
    CHECK(!chat_mode.has_prompt_ids_flag);

    const auto ids_eq = strix::cli::classify_run_input({"--prompt-ids=1,2,42"});
    CHECK(ids_eq.mode == strix::cli::RunInputMode::prompt_ids);
    CHECK(ids_eq.has_prompt_ids_flag);
    CHECK(ids_eq.prompt_ids.size() == 3);
    CHECK(ids_eq.prompt_ids[0] == 1 && ids_eq.prompt_ids[1] == 2 && ids_eq.prompt_ids[2] == 42);

    const auto ids_sep = strix::cli::classify_run_input({"--prompt-ids", "10, 20"});
    CHECK(ids_sep.mode == strix::cli::RunInputMode::prompt_ids);
    CHECK(ids_sep.prompt_ids.size() == 2);
    CHECK(ids_sep.prompt_ids[0] == 10 && ids_sep.prompt_ids[1] == 20);
}

} // namespace

int main() {
    test_single_fit();
    test_replica_selection();
    test_split_fallback_and_tcp_notice();
    test_identity_mismatch_refusal();
    test_does_not_fit_refusal();
    test_chat_request_builder_and_sse_parser();
    test_prompt_ids_separation_contract();

    if (g_failures > 0) {
        std::cerr << g_failures << " test check(s) failed.\n";
        return 1;
    }
    std::cout << "planner_chat_tests: all checks passed\n";
    return 0;
}
