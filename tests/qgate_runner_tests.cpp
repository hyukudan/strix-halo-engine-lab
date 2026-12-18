// Host tests of the Q-gate multi-prompt runner (strix/serve/qgate_runner.hpp) with a fake decoder and a fake lever.

#include "strix/serve/json.hpp"
#include "strix/serve/qgate_runner.hpp"
#include "strix/serve/scl_quality_lever.hpp"
#include "strix/serve/serial_generation_cli.hpp"

#include <algorithm>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace strix::serve;
namespace fs = std::filesystem;

void check(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

constexpr std::uint32_t kVocab = 8, kEos = 7;
unsigned loads = 0, lever_calls_ref = 0, rewinds = 0;
bool can_rewind = true;

// Deterministic rows from (previous token, position); EOS only wins late.
class FakeDecoder final : public SerialGenerationDecoder {
public:
    std::uint32_t prefill(std::span<const std::uint32_t> ids, std::span<float> row) override {
        check(position_ == 0, "prefill after a request without rewind");
        position_ = static_cast<std::uint32_t>(ids.size());
        return emit(ids.back(), row);
    }
    std::uint32_t decode(std::uint32_t token, std::span<float> row) override {
        ++position_;
        return emit(token, row);
    }
    bool scl_tap_scores(std::uint32_t layer, std::span<float> scores) override {
        check(layer == 5U && position_ > 0U, "tap uses the declared layer after prefill");
        std::fill(scores.begin(), scores.end(), 0.0f);
        scores[plain_] = 10.0f;  // make contrast choose the runner-up
        return true;
    }
    bool rewind() override {
        if (!can_rewind) return false;
        ++rewinds;
        position_ = 0;
        return true;
    }

private:
    std::uint32_t emit(std::uint32_t last, std::span<float> row) {
        std::uint32_t best = 0;
        float best_value = -1e30F;
        for (std::uint32_t v = 0; v < kVocab; ++v) {
            float value = static_cast<float>(((last * 5U + position_ * 3U + v * 7U) % 11U)) * 0.25F;
            if (v == kEos) value = position_ > 12U ? 100.0F : -5.0F;
            if (!row.empty()) row[v] = value;
            if (value > best_value) { best_value = value; best = v; }
        }
        plain_ = best;
        return best;
    }
    std::uint32_t plain_ = 0;
    std::uint32_t position_ = 0;
};

// Triggers on odd rows (Cand), exactly where forced (Null-Rand), never for Null-Pass0.
class FakeLever final : public QualityLever {
public:
    std::string describe(QualityArm arm) const override { return "fake lever " + std::string(quality_arm_name(arm)); }
    QualityOutcome step(SerialGenerationDecoder&, const QualityStep& step, std::span<float> row,
                        std::uint32_t pick) override {
        if (step.arm == QualityArm::ref) ++lever_calls_ref;
        check(row.size() == kVocab, "the lever sees the full row");
        bool trigger = false;
        if (step.arm == QualityArm::cand) trigger = step.index % 2U == 1U;
        if (step.arm == QualityArm::null_rand) trigger = *step.forced;
        if (!trigger) return {};
        const auto token = (pick + 1U) % (kVocab - 1U);
        row[token] += 10.0F;
        return {true, token};
    }
};

SerialGenerationFamily family(bool bind_lever = true) {
    SerialGenerationFamily f{"fake-qgate", "fake-qgate", "CHECKPOINT", kVocab, kVocab, 64, kEos,
                             [](const SerialGenerationLoad& load) -> std::unique_ptr<SerialGenerationDecoder> {
                                 ++loads;
                                 check(load.speculation == CliSpeculation::off && load.verify_rows == 0,
                                       "the runner loads plain serial");
                                 check(load.positions == 3U + 20U, "positions = the longest request");
                                 return std::make_unique<FakeDecoder>();
                             }};
    if (bind_lever) f.quality_lever = [](SerialGenerationDecoder&, const SerialGenerationLoad&) { return std::make_unique<FakeLever>(); };
    return f;
}

const std::string kSetup(64, 'a');

fs::path write_prompts(const fs::path& dir) {
    fs::create_directories(dir);
    const auto path = dir / "prompts.jsonl";
    std::ofstream(path) << "{\"case\":\"t1\",\"kind\":\"task\",\"prompt\":[1,2,3],\"generate\":20}\n"
                        << "\n"
                        << "{\"case\":\"w1\",\"kind\":\"window\",\"context\":[4],\"labels\":[1,2,3,4,5,6,0,1,2,3]}\n"
                        << "{\"case\":\"t2\",\"prompt\":[5],\"generate\":4}\n";
    return path;
}

std::vector<Json> read_rows(const fs::path& path) {
    std::ifstream in(path);
    std::vector<Json> rows;
    for (std::string line; std::getline(in, line);) rows.push_back(parse_json(line));
    return rows;
}

std::vector<std::uint32_t> ids(const Json& array) {
    std::vector<std::uint32_t> out;
    for (const auto& v : array.as_array()) out.push_back(static_cast<std::uint32_t>(v.as_int()));
    return out;
}

int run(const std::vector<std::string>& args, const SerialGenerationFamily& f, std::string* output = nullptr) {
    std::vector<std::string> owned{"fake-qgate", "checkpoint"};
    owned.insert(owned.end(), args.begin(), args.end());
    std::vector<char*> argv;
    for (auto& s : owned) argv.push_back(s.data());
    std::ostringstream out, err;
    const int rc = run_serial_generation_cli(static_cast<int>(argv.size()), argv.data(), f, out, err);
    if (output) *output = out.str() + err.str();
    return rc;
}

void test_scl_parity() {
    const auto dir = fs::temp_directory_path() / "strix-qgate-scl";
    fs::create_directories(dir);
    const auto prompts = dir / "prompts.jsonl";
    std::ofstream(prompts) << R"({"case":"one","prompt":[1],"generate":1})" << '\n'
                           << R"({"case":"many","prompt":[1],"generate":4})" << '\n';
    auto f = family(false);
    f.scl_bound = true;
    bind_scl_quality_lever(f);
    f.load = [](const SerialGenerationLoad& request) {
        check(request.speculation == CliSpeculation::off, "SCL loads serially");
        if (request.scl)
            check(request.scl_params.on && request.scl_params.tap_layer == 5U && request.verify_rows == 2U &&
                      request.scl_params.loopcd_beta == 0.0f, "CLI and gate load the same SCL parameters");
        return std::make_unique<FakeDecoder>();
    };
    const std::string policy = "on:tau=4,tau_branch=0,tap=5,d=3,beta=0";
    const auto gate = [&](const std::string& value, std::string& out) {
        return run({"--qgate", prompts.string(), "--qgate-out", dir.string(), "--qgate-setup", kSetup,
                    "--scl", value}, f, &out);
    };
    std::string output;
    check(gate(policy, output) == 0, "SCL gate accepts beta zero");
    const auto cases = read_rows(dir / "tasks.jsonl");
    check(cases.size() == 2U, "single and multiple token requests");
    for (const auto& task : cases) {
        const auto& arms = *task.find("arms");
        const auto cand = ids(*arms.find("Cand")->find("ids"));
        const auto ref = ids(*arms.find("Ref")->find("ids"));
        check(cand.size() == (task.find("case")->as_string() == "one" ? 1U : 4U) &&
                  cand.front() == 0U && ref.front() == 5U, "contrast changes token zero");
        check(ids(*arms.find("Null-Pass0")->find("ids")) == ref, "SCL structural bypass");
        const auto count = std::to_string(cand.size());
        const auto compare = [&](const std::string& value, const std::vector<std::uint32_t>& expected) {
            check(run({"1", "--generate", count, "--scl", value}, f, &output) == 0, "CLI generation succeeds");
            std::string line = "next_token " + std::to_string(expected.front()) + "\ngenerated";
            for (const auto id : expected) line += " " + std::to_string(id);
            check(output.find(line + "\n") != std::string::npos, "CLI first pick and continuation match gate");
        };
        compare(policy, cand);
        check(output.find("strix-scl/v1 tokens " + count + " contrast " + count) != std::string::npos,
              "SCL counts the prefill row exactly once");
        compare("off", ref);
    }
    check(gate("on:beta=0.25", output) == 1 && output.find("LoopCD") != std::string::npos,
          "gate refuses nonzero beta");
    check(run({"1", "--generate", "1", "--scl", "on:beta=0.25"}, f, &output) == 1 &&
              output.find("LoopCD") != std::string::npos, "CLI refuses nonzero beta");
    fs::remove_all(dir);
}

void test_helpers() {
    check(qgate_random_positions("w1", 10, 3, 7) == std::vector<std::uint32_t>{1, 2, 5}, "random_positions = q_gate (w1)");
    check(qgate_random_positions("task-a", 20, 5, 123456789) == std::vector<std::uint32_t>{1, 3, 5, 12, 13},
          "random_positions = q_gate (task-a)");
    check(qgate_random_positions("x", 4, 0, 1).empty(), "zero triggers select nothing");
    const std::uint32_t pair[] = {1, 2};
    check(qgate_ids_sha256(pair) == "34fb5c825de7ca4aea6e712f19d439c1da0c92c37b423936c5f618545ca4fa1f",
          "ids digest = gate_v2.ids_digest");
    // The Q-gate hashes little-endian u32 bytes via core::Sha256. Check padding/block boundaries.
    check(qgate_ids_sha256(std::vector<std::uint32_t>(13U, 0x61616161U)) ==
          "6c1b3dc7a706b9dc81352a6716b9c666c608d8626272c64b914ab05572fc6e84", "SHA-256 known answer: 52 bytes");
    check(qgate_ids_sha256(std::vector<std::uint32_t>(14U, 0x61616161U)) ==
          "b35439a4ac6f0948b6d6f9e3c6af0f5f590ce20f1bde7090ef7970686ec6738a", "SHA-256 known answer: 56 bytes");
    check(qgate_ids_sha256(std::vector<std::uint32_t>(15U, 0x61616161U)) ==
          "11ee391211c6256460b6ed375957fadd8061cafbb31daf967db875aebd5aaad4", "SHA-256 known answer: 60 bytes");
    check(qgate_ids_sha256(std::vector<std::uint32_t>(16U, 0x61616161U)) ==
          "ffe054fe7ae0cb6dc65c3af9b61d5209f439851db43d0ba5997337df154668eb", "SHA-256 known answer: 64 bytes");
    check(qgate_ids_sha256(std::vector<std::uint32_t>(17U, 0x61616161U)) ==
          "574c61e5f2aad36ec528ecf4c6de44793f9dab06b38d1c5a41f8a9d64b4ed53b", "SHA-256 known answer: 68 bytes");
    const float row[] = {0.0F, 0.0F};
    check(std::abs(qgate_row_nll(row, 1) - std::log(2.0)) < 1e-12, "nll of a uniform pair");
    for (std::size_t n = 0; n < 6; ++n) {
        const auto order = qgate_order(n);
        const auto at = [&](QualityArm arm) { return std::find(order.begin(), order.end(), arm) - order.begin(); };
        check(at(QualityArm::cand) < at(QualityArm::null_rand), "Cand runs before Null-Rand");
    }
    check(qgate_order(0) != qgate_order(1) && qgate_order(1) != qgate_order(2), "orders rotate");
}

void test_run(bool rewind) {
    const fs::path dir = fs::temp_directory_path() / (rewind ? "strix-qgate-rewind" : "strix-qgate-reload");
    fs::remove_all(dir);
    const auto prompts = write_prompts(dir);
    loads = rewinds = lever_calls_ref = 0;
    can_rewind = rewind;
    std::string output;
    const int rc = run({"--qgate", prompts.string(), "--qgate-out", (dir / "out").string(), "--qgate-setup", kSetup,
                        "--qgate-seed", "7"}, family(), &output);
    if (rc != 0) std::cerr << output;
    check(rc == 0, "the Q-gate run succeeds");
    check(output.find("strix-qgate/v2 tasks 2 windows 1 warmup 1") != std::string::npos, "receipt line");
    // 4 warm-up + 12 measured arm runs: one load and 15 rewinds, or 16 loads.
    check(rewind ? (loads == 1U && rewinds == 15U) : (loads == 16U && rewinds == 0U), "load once, rewind between runs");
    check(lever_calls_ref == 0U, "Ref never calls the lever");

    const auto tasks = read_rows(dir / "out" / "tasks.jsonl");
    const auto tokens = read_rows(dir / "out" / "tokens.jsonl");
    check(tasks.size() == 2U && tokens.size() == 1U, "rows split by kind");
    std::set<std::string> configs;
    for (const auto& row : tasks) {
        check(row.find("setup_sha256")->as_string() == kSetup && row.find("warm")->as_bool(), "task setup + warm");
        check(row.find("order")->size() == 4U, "task order");
        const auto& arms = *row.find("arms");
        const auto& ref = *arms.find("Ref");
        const auto& pass0 = *arms.find("Null-Pass0");
        check(ids(*ref.find("ids")) == ids(*pass0.find("ids")), "Null-Pass0 emits Ref's ids here");
        check(ref.find("triggered")->size() == 0U && pass0.find("triggered")->size() == 0U, "no Ref/Pass0 triggers");
        check(ref.find("tokens")->as_int() == static_cast<std::int64_t>(ref.find("ids")->size()), "tokens = ids");
        check(ref.find("wall_ms_to_answer")->as_double() >= 0.0, "wall time");
        check(ref.find("correct") == nullptr, "correct is the scorer's");
        for (const auto& name : kQualityArmNames) configs.insert(arms.find(name)->find("config_sha256")->as_string());
    }
    check(configs.size() == 4U, "one config digest per arm");
    const auto& t1 = *tasks[0].find("arms");
    check(tasks[0].find("case")->as_string() == "t1" &&
          tasks[0].find("input_sha256")->as_string() == qgate_ids_sha256(std::vector<std::uint32_t>{1, 2, 3}),
          "task input digest = ids digest of the prompt");
    check(ids(*t1.find("Ref")->find("ids")).size() < 20U, "EOS ends the task");
    const auto cand_rows = static_cast<std::uint32_t>(t1.find("Cand")->find("ids")->size()) + 1U;  // + the EOS row
    const auto cand_k = static_cast<std::uint32_t>(t1.find("Cand")->find("triggered")->size());
    check(cand_k > 0U, "Cand triggers");
    check(ids(*t1.find("Null-Rand")->find("triggered")) == qgate_random_positions("t1", cand_rows, cand_k, 7),
          "Null-Rand = seeded selection at Cand's rate");

    const auto& window = tokens[0];
    check(window.find("warm") == nullptr && window.find("input_sha256")->as_string() ==
          "1761ab833d5e798bbc36179a47b41bf2d163cdddcb6854322462ca1fd26f316f" &&
          window.find("window_input_sha256")->as_string() == window.find("input_sha256")->as_string() &&
          window.find("context_length")->as_int() == 1 && window.find("labels_length")->as_int() == 10 &&
          window.find("context_ids_sha256")->as_string() == qgate_ids_sha256(std::vector<std::uint32_t>{4}) &&
          window.find("labels_sha256")->as_string() == qgate_ids_sha256(std::vector<std::uint32_t>{1, 2, 3, 4, 5, 6, 0, 1, 2, 3}),
          "window binds context and labels using the evaluator's v2 vector");
    const auto& arms = *window.find("arms");
    const auto field = [&](const char* arm, const char* key) { return arms.find(arm)->find(key); };
    const std::vector<std::uint32_t> cand_triggers = ids(*field("Cand", "triggered"));
    check(cand_triggers == std::vector<std::uint32_t>{1, 3, 5, 7, 9}, "Cand triggers on odd rows");
    check(ids(*field("Null-Rand", "triggered")) == qgate_random_positions("w1", 10, 5, 7), "window Null-Rand selection");
    for (const char* arm : {"Cand", "Null-Rand", "Null-Pass0"}) {
        const auto active = ids(*field(arm, "triggered"));
        for (std::uint32_t i = 0; i < 10; ++i) {
            const bool on = std::find(active.begin(), active.end(), i) != active.end();
            const bool same = field(arm, "logits_sha256")->as_array()[i].as_string() ==
                                  field("Ref", "logits_sha256")->as_array()[i].as_string() &&
                              field(arm, "top1")->as_array()[i].as_int() == field("Ref", "top1")->as_array()[i].as_int() &&
                              field(arm, "nll")->as_array()[i].number_source() ==
                                  field("Ref", "nll")->as_array()[i].number_source();
            check(on != same, "bit parity exactly off the triggered rows (teacher forcing)");
        }
    }
    fs::remove_all(dir);
}

void test_refusals() {
    const fs::path dir = fs::temp_directory_path() / "strix-qgate-refuse";
    fs::remove_all(dir);
    const auto prompts = write_prompts(dir);
    const std::vector<std::string> base{"--qgate", prompts.string(), "--qgate-out", (dir / "out").string()};
    auto with = [&](std::vector<std::string> extra) {
        auto args = base;
        args.insert(args.end(), extra.begin(), extra.end());
        return args;
    };
    std::string output;
    check(run(base, family(), &output) == 1 && output.find("--qgate-setup") != std::string::npos, "setup digest required");
    check(run(with({"--qgate-setup", "ABC"}), family()) == 1, "malformed setup digest refused");
    check(run(with({"--qgate-setup", kSetup, "--generate", "3"}), family()) == 1, "no --generate with --qgate");
    check(run(with({"--qgate-setup", kSetup, "1", "2"}), family()) == 1, "no prompt ids with --qgate");
    check(run(with({"--qgate-setup", kSetup}), family(false), &output) == 1 &&
          output.find("binds no quality lever") != std::string::npos, "an engine without a lever refuses");
    {
        const auto before = loads;
        check(run(with({"--qgate-setup", kSetup, "--qgate-dry"}), family()) == 0 && loads == before &&
                  read_rows(dir / "out" / "inputs.jsonl").size() == 3U,
              "dry: input digests of every case, no model load");
    }
    // Route probes need scored windows and a route tap (the fake has neither; w1 has Cand triggers).
    check(run(with({"--qgate-setup", kSetup, "--qgate-routes", (dir / "routes").string()}), family(), &output) == 1 &&
              output.find("--qgate-routes") != std::string::npos,
          "route probes without scored windows refused");
    std::ofstream(prompts) << "{\"case\":\"a\",\"prompt\":[1],\"generate\":2}\n{\"case\":\"a\",\"prompt\":[1],\"generate\":2}\n";
    check(run(with({"--qgate-setup", kSetup}), family(), &output) == 1 && output.find("twice") != std::string::npos,
          "duplicate case refused");
    std::ofstream(prompts) << "{\"case\":\"a\",\"prompt\":[9],\"generate\":2}\n";
    check(run(with({"--qgate-setup", kSetup}), family()) == 1, "token id out of range refused");
    fs::remove_all(dir);
}

void set_env(const char* name, const char* value) {
#ifdef _WIN32
    _putenv_s(name, value ? value : "");
#else
    if (value) setenv(name, value, 1);
    else unsetenv(name);
#endif
}

void test_env_resolver() {
    set_env("STRIX_QGATE", "p.jsonl");
    set_env("STRIX_QGATE_OUT", "outdir");
    set_env("STRIX_QGATE_SETUP", kSetup.c_str());
    set_env("STRIX_QGATE_SEED", "42");
    auto options = resolve_qgate_options({});
    check(options.on() && options.prompts == "p.jsonl" && options.out_dir == "outdir" && options.seed == 42U &&
          options.warmup == 1U && !options.think_end, "environment resolves like the CLI");
    QgateCli cli;
    cli.prompts = "cli.jsonl";
    cli.seed = "3";
    cli.think_end = "5";
    options = resolve_qgate_options(cli);
    check(options.prompts == "cli.jsonl" && options.seed == 3U && options.think_end == 5U, "CLI wins over env");
    for (const char* name : {"STRIX_QGATE", "STRIX_QGATE_OUT", "STRIX_QGATE_SETUP", "STRIX_QGATE_SEED"})
        set_env(name, nullptr);
    check(!resolve_qgate_options({}).on(), "off by default");
}

}  // namespace

int main() {
    try {
        test_helpers();
        test_run(true);
        test_run(false);
        test_scl_parity();
        test_refusals();
        test_env_resolver();
    } catch (const std::exception& failure) {
        std::cerr << "qgate runner tests: " << failure.what() << '\n';
        return 1;
    }
    std::cout << "qgate runner tests passed\n";
    return 0;
}
