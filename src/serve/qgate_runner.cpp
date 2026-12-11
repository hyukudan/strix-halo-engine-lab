#include "strix/serve/qgate_runner.hpp"

#include "core/sha256.hpp"
#include "strix/env_flags.hpp"
#include "strix/moe/route_file.hpp"
#include "strix/spec/block/block_drafter.hpp"
#include "strix/serve/bpe_tokenizer.hpp"
#include "strix/serve/json.hpp"
#include "strix/serve/serial_generation_cli.hpp"
#include "strix/session/cli_output.hpp"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <limits>
#include <memory>
#include <ostream>
#include <set>
#include <sstream>
#include <stdexcept>
#include <utility>

namespace strix::serve {
namespace {

namespace fs = std::filesystem;
using Clock = session::CliClock;

std::uint32_t parse_count(std::string_view text, const char* what) {
    std::uint32_t value = 0;
    const auto* end = text.data() + text.size();
    const auto [ptr, ec] = std::from_chars(text.data(), end, value);
    if (text.empty() || ec != std::errc{} || ptr != end) throw std::invalid_argument(std::string("invalid ") + what);
    return value;
}

std::string_view pick(std::string_view cli, const char* env) {
    if (!cli.empty()) return cli;
    if (const char* value = envcfg::text(env)) return value;
    return {};
}

bool is_digest(std::string_view text) {
    return text.size() == 64U && std::all_of(text.begin(), text.end(), [](char c) {
        return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f');
    });
}

std::vector<std::uint32_t> id_array(const Json* value, const std::string& where, std::uint32_t vocabulary) {
    if (!value || !value->is_array()) throw std::invalid_argument(where + " needs an array of token ids");
    std::vector<std::uint32_t> ids;
    ids.reserve(value->size());
    for (const auto& item : value->as_array()) {
        if (!item.is_number()) throw std::invalid_argument(where + ": token ids must be numbers");
        const auto id = item.as_int();
        if (id < 0 || id >= static_cast<std::int64_t>(vocabulary)) throw std::invalid_argument(where + ": token id out of range");
        ids.push_back(static_cast<std::uint32_t>(id));
    }
    return ids;
}

struct Prompt {
    std::string id;
    bool window = false;
    std::vector<std::uint32_t> ids;     // task prompt or window context
    std::vector<std::uint32_t> labels;  // window labels
    std::uint32_t generate = 0;
    [[nodiscard]] std::uint64_t positions() const {
        return ids.size() + (window ? labels.size() : generate);
    }

    void write_input(Json& row) const {
        const auto context = qgate_ids_sha256(ids);
        if (!window) {
            row.set("input_sha256", Json(context));
            return;
        }
        const auto target = qgate_ids_sha256(labels);
        const auto key = "strix-qgate-window/v2\n" + std::to_string(ids.size()) + ":" + context +
                         "\n" + std::to_string(labels.size()) + ":" + target;
        const auto digest = core::sha256_hex(key.data(), key.size());
        row.set("context_length", Json(static_cast<std::uint64_t>(ids.size())));
        row.set("context_ids_sha256", Json(context));
        row.set("labels_length", Json(static_cast<std::uint64_t>(labels.size())));
        row.set("labels_sha256", Json(target));
        row.set("window_input_sha256", Json(digest));
        row.set("input_sha256", Json(digest));
    }
};

std::vector<Prompt> read_prompts(const std::string& path, const SerialGenerationOptions& options,
                                 const SerialGenerationFamily& family, const std::string& checkpoint,
                                 std::shared_ptr<const BpeTokenizer>& tokenizer) {
    std::ifstream file(path, std::ios::binary);
    if (!file) throw std::runtime_error("cannot read the Q-gate prompts file " + path);
    std::vector<Prompt> prompts;
    std::set<std::string> seen;
    std::string line;
    std::size_t number = 0;
    const auto text_tokenizer = [&]() -> const BpeTokenizer& {
        if (!family.load_tokenizer) throw std::invalid_argument("this family takes token ids only (no text prompts)");
        if (!tokenizer) {
            const fs::path asset = options.tokenizer ? fs::path(options.tokenizer)
                                                     : fs::path(checkpoint).parent_path() / "tokenizer.json";
            tokenizer = family.load_tokenizer(asset.string());
        }
        return *tokenizer;
    };
    while (std::getline(file, line)) {
        ++number;
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.find_first_not_of(" \t") == std::string::npos) continue;
        const std::string where = path + ":" + std::to_string(number);
        const auto row = parse_json_unique(line);
        const auto* id = row.find("case");
        const auto* kind = row.find("kind");
        if (!id || !id->is_string() || id->as_string().empty()) throw std::invalid_argument(where + " needs a case");
        Prompt prompt;
        prompt.id = id->as_string();
        if (!seen.insert(prompt.id).second) throw std::invalid_argument(where + ": case " + prompt.id + " twice");
        const std::string kind_name = kind && kind->is_string() ? kind->as_string() : std::string("task");
        if (kind_name == "window") {
            prompt.window = true;
            prompt.ids = id_array(row.find("context"), where + " context", family.input_vocabulary);
            prompt.labels = id_array(row.find("labels"), where + " labels", family.output_vocabulary);
            for (const auto label : prompt.labels)
                if (label >= family.input_vocabulary) throw std::invalid_argument(where + ": label is no input id");
            if (prompt.ids.empty() || prompt.labels.empty())
                throw std::invalid_argument(where + ": a window needs a context and labels");
        } else if (kind_name == "task") {
            const auto* text = row.find("text");
            const auto* messages = row.find("messages");
            const auto* ids = row.find("prompt");
            if ((text != nullptr) + (messages != nullptr) + (ids != nullptr) != 1)
                throw std::invalid_argument(where + ": a task needs one of text, messages or prompt");
            if (ids) {
                prompt.ids = id_array(ids, where + " prompt", family.input_vocabulary);
            } else if (text) {
                if (!text->is_string()) throw std::invalid_argument(where + ": text must be a string");
                prompt.ids = text_tokenizer().encode(text->as_string(), false);
            } else {
                if (!family.render_messages) throw std::invalid_argument("this family renders no messages");
                const auto body = messages->is_string() ? messages->as_string() : messages->dump();
                prompt.ids = text_tokenizer().encode(family.render_messages(body), true);
            }
            const auto* generate = row.find("generate");
            if (!generate || !generate->is_number() || generate->as_int() < 1 ||
                generate->as_int() > static_cast<std::int64_t>(family.max_context))
                throw std::invalid_argument(where + ": a task needs generate >= 1");
            prompt.generate = static_cast<std::uint32_t>(generate->as_int());
            if (prompt.ids.empty()) throw std::invalid_argument(where + ": empty prompt");
        } else {
            throw std::invalid_argument(where + ": kind must be task or window");
        }
        if (prompt.positions() > family.max_context)
            throw std::invalid_argument(where + ": prompt and generation must fit the context");
        prompts.push_back(std::move(prompt));
    }
    if (prompts.empty()) throw std::invalid_argument("the Q-gate prompts file names no case");
    return prompts;
}

struct ArmResult {
    std::vector<std::uint32_t> ids;  // task: emitted ids (EOS excluded); window: top-1 ids
    std::vector<std::uint32_t> triggered;
    std::vector<std::string> digests;
    std::vector<double> nll;
    std::optional<std::uint32_t> think_end;
    std::uint32_t rows = 0;  // emitted rows offered to the lever (Null-Rand's N)
    double wall_ms = 0.0;
};

class Runner {
public:
    Runner(const std::string& checkpoint, const SerialGenerationOptions& options, const SerialGenerationFamily& family,
           std::uint32_t positions, std::uint32_t max_prompt)
        : checkpoint_(checkpoint), options_(options), family_(family), positions_(positions), max_prompt_(max_prompt),
          row_(family.output_vocabulary) {
        load();
    }

    void load() {
        lever_.reset();
        decoder_.reset();
        const auto chunk = options_.prefill_chunk ? std::min(options_.prefill_chunk, max_prompt_) : max_prompt_;
        SerialGenerationLoad request{checkpoint_, positions_, chunk, options_.packed_decode, 0U, CliSpeculation::off,
                                     0U, max_prompt_};
        // A family that binds SCL loads as the SCL command line does (serial, the drafter for the lookahead branches,
        // depth - 1 scored window rows, the tap row): one load serves every arm; Ref stays the plain step.
        if (family_.scl_bound) request.enable_scl(options_.scl.on ? options_.scl : family_.scl_defaults);
        decoder_ = family_.load(request);
        if (!decoder_) throw std::runtime_error("the family returned no decoder");
        lever_ = family_.quality_lever(*decoder_, request);
        if (!lever_) throw std::runtime_error("the family returned no quality lever");
        dirty_ = false;
    }

    [[nodiscard]] const QualityLever& lever() const { return *lever_; }
    [[nodiscard]] unsigned rewinds() const { return rewinds_; }
    [[nodiscard]] unsigned reloads() const { return reloads_; }

    ArmResult run(const Prompt& prompt, QualityArm arm, const ArmResult* cand) {
        fresh();
        dirty_ = true;
        std::set<std::uint32_t> forced;
        if (arm == QualityArm::null_rand) {
            if (!cand) throw std::logic_error("Null-Rand runs after Cand");
            for (const auto p : qgate_random_positions(prompt.id, cand->rows,
                                                       static_cast<std::uint32_t>(cand->triggered.size()),
                                                       options_.qgate.seed))
                forced.insert(p);
        }
        if (arm != QualityArm::ref) lever_->begin(arm, prompt.id);
        ArmResult result;
        const bool full_row = prompt.window || arm != QualityArm::ref;
        const std::span<float> row = full_row ? std::span<float>(row_) : std::span<float>{};
        const auto start = Clock::now();
        auto next = decoder_->prefill(prompt.ids, row);
        const auto steps = prompt.window ? static_cast<std::uint32_t>(prompt.labels.size()) : prompt.generate;
        for (std::uint32_t i = 0; i < steps; ++i) {
            const auto token = choose(prompt, arm, i, forced, row, next, result);
            ++result.rows;
            if (prompt.window) {
                const auto label = prompt.labels[i];
                result.ids.push_back(token);
                result.digests.push_back(qgate_row_sha256(row));
                result.nll.push_back(qgate_row_nll(row, label));
                if (i + 1U < steps) next = decoder_->decode(label, row);
                continue;
            }
            if (token == family_.eos) break;
            if (options_.qgate.think_end && token == *options_.qgate.think_end && !result.think_end)
                result.think_end = static_cast<std::uint32_t>(result.ids.size());
            result.ids.push_back(token);
            if (i + 1U < steps) next = decoder_->decode(token, row);
        }
        result.wall_ms = session::cli_milliseconds(Clock::now() - start);
        return result;
    }

    // Route probes of one window (see the header): one teacher-forced pass, at each Cand-triggered row the arms' ids.
    // Returns the probes written per arm.
    std::size_t probe_routes(const Prompt& prompt, const std::array<std::optional<ArmResult>, 4>& results,
                             const std::filesystem::path& dir) {
        const auto& cand = *results[static_cast<std::size_t>(QualityArm::cand)];
        if (cand.triggered.empty()) return 0;
        fresh();
        dirty_ = true;
        auto* target = decoder_->verify_target();
        if (!target || !target->supports_scored_windows())
            throw std::invalid_argument("--qgate-routes: this decoder has no scored windows for the route probes");
        std::array<std::unique_ptr<moe::RouteTap>, 4> taps;
        for (std::size_t a = 0; a < taps.size(); ++a) {
            moe::RouteTapConfig config;
            config.out_path = (dir / (prompt.id + "." + std::string(kQualityArmNames[a]) + ".routes")).string();
            taps[a] = std::make_unique<moe::RouteTap>(config);
        }
        const std::set<std::uint32_t> at(cand.triggered.begin(), cand.triggered.end());
        std::vector<std::uint32_t> greedy;
        decoder_->prefill(prompt.ids, row_);
        const auto steps = static_cast<std::uint32_t>(prompt.labels.size());
        for (std::uint32_t i = 0; i < steps; ++i) {
            if (at.contains(i)) {
                for (std::size_t a = 0; a < taps.size(); ++a) {
                    if (!decoder_->set_route_tap(taps[a].get()))
                        throw std::invalid_argument("--qgate-routes: this engine offers no MoE route tap");
                    const std::uint32_t id = results[a]->ids.at(i);
                    target->verify_scored(std::span<const std::uint32_t>(&id, 1), greedy);
                    target->discard();
                    decoder_->set_route_tap(nullptr);
                }
            }
            if (i + 1U < steps) decoder_->decode(prompt.labels[i], row_);
        }
        return at.size();
    }

private:
    std::uint32_t choose(const Prompt& prompt, QualityArm arm, std::uint32_t index, const std::set<std::uint32_t>& forced,
                         std::span<float> row, std::uint32_t pick, ArmResult& result) {
        if (arm == QualityArm::ref) return pick;
        QualityStep step{arm, prompt.id, index, prompt.ids.size() + index, std::nullopt, prompt.positions()};
        if (arm == QualityArm::null_rand) step.forced = forced.contains(index);
        const auto outcome = lever_->step(*decoder_, step, row, pick);
        const std::string where = prompt.id + "." + std::string(quality_arm_name(arm)) + " row " + std::to_string(index);
        if (arm == QualityArm::null_pass0 && outcome.triggered)
            throw std::logic_error(where + ": Null-Pass0 must not trigger the lever");
        if (step.forced && outcome.triggered != *step.forced)
            throw std::logic_error(where + ": Null-Rand must trigger exactly at the seeded selection");
        if (!outcome.triggered) return pick;
        if (!outcome.token || *outcome.token >= family_.output_vocabulary)
            throw std::logic_error(where + ": a triggered step needs an emitted id");
        result.triggered.push_back(index);
        return *outcome.token;
    }

    void fresh() {
        if (!dirty_) return;
        if (decoder_->rewind()) {
            ++rewinds_;
            dirty_ = false;
            return;
        }
        ++reloads_;
        load();
    }

    const std::string& checkpoint_;
    const SerialGenerationOptions& options_;
    const SerialGenerationFamily& family_;
    std::uint32_t positions_, max_prompt_;
    std::vector<float> row_;
    std::unique_ptr<SerialGenerationDecoder> decoder_;
    std::unique_ptr<QualityLever> lever_;
    bool dirty_ = false;
    unsigned rewinds_ = 0, reloads_ = 0;
};

Json ids_json(const std::vector<std::uint32_t>& ids) {
    Json array = Json::array();
    for (const auto id : ids) array.push(Json(static_cast<std::uint64_t>(id)));
    return array;
}

}  // namespace

QgateOptions resolve_qgate_options(const QgateCli& cli) {
    QgateOptions options;
    options.prompts = std::string(pick(cli.prompts, "STRIX_QGATE"));
    if (!options.on()) return options;
    options.out_dir = std::string(pick(cli.out_dir, "STRIX_QGATE_OUT"));
    options.setup_sha256 = std::string(pick(cli.setup_sha256, "STRIX_QGATE_SETUP"));
    if (const auto seed = pick(cli.seed, "STRIX_QGATE_SEED"); !seed.empty()) options.seed = parse_count(seed, "--qgate-seed");
    if (const auto warm = pick(cli.warmup, "STRIX_QGATE_WARMUP"); !warm.empty()) options.warmup = parse_count(warm, "--qgate-warmup");
    options.routes = std::string(pick(cli.routes, "STRIX_QGATE_ROUTES"));
    options.dry = !pick(cli.dry, "STRIX_QGATE_DRY").empty();
    if (const auto end = pick(cli.think_end, "STRIX_QGATE_THINK_END"); !end.empty())
        options.think_end = parse_count(end, "--qgate-think-end");
    if (options.out_dir.empty()) throw std::invalid_argument("--qgate needs --qgate-out DIR");
    if (!is_digest(options.setup_sha256))
        throw std::invalid_argument("--qgate needs --qgate-setup with the plan's lowercase SHA-256 setup digest");
    return options;
}

std::vector<std::uint32_t> qgate_random_positions(std::string_view case_id, std::uint32_t size, std::uint32_t count,
                                                  std::uint32_t seed) {
    if (count > size) throw std::invalid_argument("qgate: more random positions than rows");
    std::vector<std::pair<std::array<std::uint8_t, 32>, std::uint32_t>> ranks;
    ranks.reserve(size);
    const std::string prefix = std::to_string(seed) + ":" + std::string(case_id) + ":";
    for (std::uint32_t i = 0; i < size; ++i) {
        const auto key = prefix + std::to_string(i);
        core::Sha256 hash;
        hash.update(key.data(), key.size());
        ranks.emplace_back(hash.finish(), i);
    }
    std::sort(ranks.begin(), ranks.end());
    std::vector<std::uint32_t> chosen;
    chosen.reserve(count);
    for (std::uint32_t i = 0; i < count; ++i) chosen.push_back(ranks[i].second);
    std::sort(chosen.begin(), chosen.end());
    return chosen;
}

std::string qgate_ids_sha256(std::span<const std::uint32_t> ids) {
    std::vector<std::uint8_t> bytes;
    bytes.reserve(ids.size() * 4U);
    for (const auto id : ids)
        for (unsigned b = 0; b < 4U; ++b) bytes.push_back(static_cast<std::uint8_t>(id >> (8U * b)));
    return core::sha256_hex(bytes.data(), bytes.size());
}

std::string qgate_row_sha256(std::span<const float> row) {
    std::vector<std::uint8_t> bytes;
    bytes.reserve(row.size() * 4U);
    for (const auto value : row) {
        std::uint32_t bits = 0;
        static_assert(sizeof(bits) == sizeof(value));
        std::memcpy(&bits, &value, sizeof(bits));
        for (unsigned b = 0; b < 4U; ++b) bytes.push_back(static_cast<std::uint8_t>(bits >> (8U * b)));
    }
    return core::sha256_hex(bytes.data(), bytes.size());
}

double qgate_row_nll(std::span<const float> row, std::uint32_t label) {
    if (label >= row.size()) throw std::invalid_argument("qgate: label outside the logit row");
    double top = -std::numeric_limits<double>::infinity();
    for (const auto value : row) top = std::max(top, static_cast<double>(value));
    double sum = 0.0;
    for (const auto value : row) sum += std::exp(static_cast<double>(value) - top);
    return top + std::log(sum) - static_cast<double>(row[label]);
}

std::array<QualityArm, 4> qgate_order(std::size_t n) {
    using enum QualityArm;
    static constexpr std::array<std::array<QualityArm, 4>, 3> orders{{
        {ref, cand, null_rand, null_pass0}, {cand, null_rand, null_pass0, ref}, {null_pass0, ref, cand, null_rand}}};
    return orders[n % orders.size()];
}

void run_qgate(const std::string& checkpoint, const SerialGenerationOptions& options,
               const SerialGenerationFamily& family, std::ostream& out) {
    if (!family.quality_lever) throw std::invalid_argument("--qgate: this engine binds no quality lever");
    std::shared_ptr<const BpeTokenizer> tokenizer;
    const auto prompts = read_prompts(options.qgate.prompts, options, family, checkpoint, tokenizer);
    std::uint32_t positions = 0, max_prompt = 0;
    for (const auto& prompt : prompts) {
        max_prompt = std::max(max_prompt, static_cast<std::uint32_t>(prompt.ids.size()));
        positions = std::max(positions, static_cast<std::uint32_t>(prompt.positions()));
    }
    const fs::path dir(options.qgate.out_dir);
    fs::create_directories(dir);
    // Dry: the frozen plan's input digests (q_gate items prompt_sha256 / windows) before any capture.
    if (options.qgate.dry) {
        std::ofstream inputs(dir / "inputs.jsonl", std::ios::binary | std::ios::trunc);
        for (const auto& prompt : prompts) {
            Json row = Json::object();
            row.set("case", Json(prompt.id));
            row.set("kind", Json(std::string(prompt.window ? "window" : "task")));
            prompt.write_input(row);
            row.set("prompt_tokens", Json(static_cast<std::uint64_t>(prompt.ids.size())));
            inputs << row.dump() << '\n';
        }
        if (!inputs) throw std::runtime_error("cannot write the Q-gate inputs in " + dir.string());
        out << "strix-qgate/v2 dry cases " << prompts.size() << " out " << dir.string() << '\n';
        return;
    }
    std::ofstream tasks(dir / "tasks.jsonl", std::ios::binary | std::ios::trunc);
    std::ofstream tokens(dir / "tokens.jsonl", std::ios::binary | std::ios::trunc);
    if (!tasks || !tokens) throw std::runtime_error("cannot write the Q-gate outputs in " + dir.string());

    const auto start = Clock::now();
    Runner runner(checkpoint, options, family, positions, max_prompt);
    std::array<std::string, 4> configs;
    for (std::size_t a = 0; a < configs.size(); ++a) {
        const auto arm = static_cast<QualityArm>(a);
        const std::string text = "strix-qgate-arm/v1\n" + std::string(family.executable) + "\n" +
                                 std::string(quality_arm_name(arm)) + "\n" + runner.lever().describe(arm);
        configs[a] = core::sha256_hex(text.data(), text.size());
    }
    // Warm-up: the first case under every arm, outputs discarded.
    for (std::uint32_t w = 0; w < options.qgate.warmup; ++w) {
        std::optional<ArmResult> cand;
        for (const auto arm : qgate_order(0)) {
            auto result = runner.run(prompts.front(), arm, cand ? &*cand : nullptr);
            if (arm == QualityArm::cand) cand = std::move(result);
        }
    }
    std::size_t task_rows = 0, window_rows = 0, probes = 0;
    for (std::size_t n = 0; n < prompts.size(); ++n) {
        const auto& prompt = prompts[n];
        const auto order = qgate_order(n);
        std::array<std::optional<ArmResult>, 4> results;
        for (const auto arm : order) {
            const auto& cand = results[static_cast<std::size_t>(QualityArm::cand)];
            results[static_cast<std::size_t>(arm)] = runner.run(prompt, arm, cand ? &*cand : nullptr);
        }
        Json row = Json::object();
        row.set("case", Json(prompt.id));
        prompt.write_input(row);
        row.set("setup_sha256", Json(options.qgate.setup_sha256));
        if (!prompt.window) {
            row.set("warm", Json(options.qgate.warmup > 0U));
            Json names = Json::array();
            for (const auto arm : order) names.push(Json(quality_arm_name(arm)));
            row.set("order", std::move(names));
        }
        Json arms = Json::object();
        for (std::size_t a = 0; a < results.size(); ++a) {
            const auto& r = *results[a];
            Json record = Json::object();
            record.set("config_sha256", Json(configs[a]));
            record.set("triggered", ids_json(r.triggered));
            if (prompt.window) {
                Json digests = Json::array(), nll = Json::array();
                for (const auto& d : r.digests) digests.push(Json(d));
                for (const auto v : r.nll) nll.push(Json(v));
                record.set("logits_sha256", std::move(digests));
                record.set("top1", ids_json(r.ids));
                record.set("nll", std::move(nll));
            } else {
                record.set("tokens", Json(static_cast<std::uint64_t>(r.ids.size())));
                record.set("wall_ms_to_answer", Json(r.wall_ms));
                if (r.think_end) record.set("think_end_token", Json(static_cast<std::uint64_t>(*r.think_end)));
                record.set("ids", ids_json(r.ids));
                if (tokenizer) record.set("text", Json(tokenizer->decode(r.ids, true)));
            }
            arms.set(std::string(kQualityArmNames[a]), std::move(record));
        }
        row.set("arms", std::move(arms));
        if (prompt.window && !options.qgate.routes.empty()) {
            fs::create_directories(options.qgate.routes);
            probes += runner.probe_routes(prompt, results, options.qgate.routes);
        }
        auto& stream = prompt.window ? tokens : tasks;
        stream << row.dump() << '\n';
        if (!stream) throw std::runtime_error("cannot write the Q-gate outputs in " + dir.string());
        ++(prompt.window ? window_rows : task_rows);
    }
    tasks.close();
    tokens.close();
    if (!tasks || !tokens) throw std::runtime_error("cannot finish the Q-gate outputs in " + dir.string());
    out << "strix-qgate/v2 tasks " << task_rows << " windows " << window_rows << " warmup " << options.qgate.warmup
        << " route_probes " << probes << " rewinds " << runner.rewinds() << " reloads " << runner.reloads() << " wall_ms "
        << session::cli_milliseconds(Clock::now() - start) << " out " << dir.string() << '\n';
}

}  // namespace strix::serve
