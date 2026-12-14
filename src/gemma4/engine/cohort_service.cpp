#include "gemma4/engine/cohort_service.hpp"

#include "gemma4/engine/cohort_decoder.hpp"

#include "strix/env_flags.hpp"
#include "strix/serve/co_forward_policy.hpp"
#include "strix/serve/cohort_session_cli.hpp"
#include "strix/serve/fixed_kv_cohort.hpp"
#include "strix/serve/greedy_row_selection.hpp"
#include "strix/serve/model_sampling.hpp"
#include "strix/serve/request_fields.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <utility>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace strix::gemma4::engine {
namespace {

namespace sv = strix::serve;
constexpr std::uint32_t kFrame = Gemma4CohortDecoder::kFrameRows;  // the native decode/verify frame (device launch width)
constexpr std::uint32_t kRows = Gemma4CohortDecoder::kPassRows;    // lanes of one decode round: up to four native frames
constexpr std::uint32_t kSoloPrompt = 1U;

class Slots {
public:
    explicit Slots(Backend& backend) : backend_(backend) {}

    void allocate_slots(std::uint32_t slots) { slots_.resize(slots); }
    void release_slot(std::uint32_t lane) { slots_.at(lane).state.reset(); }
    void bind_slot(std::uint32_t lane, std::uint64_t, std::span<const std::uint32_t> traits) {
        slots_.at(lane).scores = !traits.empty() && traits.front() != 0U;
    }
    void prefill_scope(const sv::CohortPrefillScope& scope) {
        admitted_ = scope.positions;
    }

    std::uint32_t prefill_slot_first(std::uint32_t lane, std::span<const std::uint32_t> ids, bool first) {
        if (!first || ids.empty()) throw std::logic_error("Gemma4 cohort requires a whole prompt");
        auto& slot = slots_.at(lane);
        auto& state = open(lane, ids.size(), admitted_);
        for (std::size_t at = 0; at + 1U < ids.size();) {
            const auto width = prompt_chunk_rows(ids.size(), at, state.frontier(), backend_.prefill_chunk_rows());
            if (width != 0U) {
                auto txn = state.begin();
                backend_.prefill_rows(*txn, ids.subspan(at, width), HiddenDemand::none, spec::TapRequest::none);
                txn->commit(width);
                at += width;
            } else {
                const auto rows = std::min<std::size_t>(kFrame, ids.size() - at - 1U);
                const sv::CohortPrompt body{lane, ids.subspan(at, rows), false};
                prefill_body(std::span(&body, 1U));
                at += rows;
            }
        }
        std::uint32_t top = 0U;
        decode_slots(std::span(&lane, 1U), ids.last(1U), std::span(&top, 1U), slot.scores);
        return top;
    }

    [[nodiscard]] sv::PrefillGroupCapacity prefill_group_capacity() const {
        const auto chunk = backend_.prefill_batch_supported() ? backend_.prefill_chunk_rows() : 0U;
        return {.members = std::min<std::size_t>(slots_.size(), kFrame), .rows = chunk != 0U ? chunk : kFrame * kFrame,
                .rejected_class_mask = kSoloPrompt, .reason = "gemma4-matched-prompt-routes"};
    }

    [[nodiscard]] std::uint32_t prefill_route_class(std::uint64_t rows) const {
        if (rows == 0U || rows > backend_.config().max_positions) return kSoloPrompt;
        const auto size = static_cast<std::size_t>(rows);
        const auto body = prompt_chunk_rows(size, 0U, 0U, backend_.prefill_chunk_rows());
        if (body == 0U && size <= kFrame + 1U) return 0U;
        if (body + 1U != size) return kSoloPrompt;
        const auto route = backend_.prefill_batch_class(body, HiddenDemand::none);
        return route != 0U ? route << 1U : kSoloPrompt;
    }

    void prefill_group_first(std::span<const sv::CohortPrompt> members, std::span<std::uint32_t> top) {
        if (members.size() < 2U || members.size() > kFrame || members.size() != top.size())
            throw std::invalid_argument("Gemma4 cohort prompt group extent");
        const auto route = prefill_route_class(members.front().tokens.size());
        if (route == kSoloPrompt) throw std::invalid_argument("Gemma4 prompt route runs alone");
        std::array<std::uint32_t, kRows> lanes{}, last_ids{};
        std::array<sv::CohortPrompt, kRows> body{};
        std::size_t body_count = 0U;
        bool scores = false;
        for (std::size_t i = 0; i < members.size(); ++i) {
            const auto& member = members[i];
            if (!member.first || prefill_route_class(member.tokens.size()) != route)
                throw std::invalid_argument("Gemma4 grouped prompts require one matching cold route");
            (void)open(member.lane, member.tokens.size(), member.positions);
            lanes[i] = member.lane;
            last_ids[i] = member.tokens.back();
            scores |= slots_[member.lane].scores;
            if (member.tokens.size() > 1U)
                body[body_count++] = {member.lane, member.tokens.first(member.tokens.size() - 1U), false};
        }
        const auto work = std::span(body).first(body_count);
        if (route == 0U) {
            std::size_t start = 0U, used = 0U;
            for (std::size_t i = 0; i < work.size(); ++i) {
                if (used + work[i].tokens.size() > kFrame) {
                    prefill_body(work.subspan(start, i - start));
                    start = i;
                    used = 0U;
                }
                used += work[i].tokens.size();
            }
            if (start != work.size()) prefill_body(work.subspan(start));
        } else {
            prefill_tiled(work);
        }
        decode_slots(std::span(lanes).first(members.size()), std::span(last_ids).first(members.size()), top, scores);
    }

    [[nodiscard]] bool final_logits_supported() const { return true; }
    [[nodiscard]] std::uint32_t logit_width() const { return backend_.config().vocab; }
    [[nodiscard]] sv::CohortVerifyWork decode_slot_work() const {
        const auto rows = static_cast<std::uint32_t>(reply_.rows);
        return {.physical_rows = rows, .passes = (rows + kFrame - 1U) / kFrame, .max_pass_rows = std::min(rows, kFrame)};
    }
    void read_slot_logits(std::uint32_t row, std::span<float> out) const {
        std::ranges::copy(logits(row), out.begin());
    }
    void decode_slots(std::span<const std::uint32_t> lanes, std::span<const std::uint32_t> ids,
                      std::span<std::uint32_t> top, bool scores) {
        if (lanes.empty() || lanes.size() > kRows || lanes.size() != ids.size() || lanes.size() != top.size())
            throw std::invalid_argument("Gemma4 cohort decode extent");
        std::array<std::unique_ptr<KvTxn>, kRows> transactions;
        std::array<RowPlan, kRows> plan{};
        for (std::size_t row = 0; row < lanes.size(); ++row) {
            auto& txn = transactions[row];
            txn = slots_.at(lanes[row]).state->begin();
            plan[row] = {lanes[row], 0U, txn->frontier(), ids[row], txn.get(), row, true, false, scores, false};
        }
        // One native frame per kFrame lanes; the frames' score rows are concatenated in lane order (read_slot_logits).
        reply_ = {};
        for (std::size_t first = 0; first < lanes.size(); first += kFrame) {
            const auto count = std::min<std::size_t>(kFrame, lanes.size() - first);
            for (std::size_t row = 0; row < count; ++row) plan[first + row].output_row = row;
            auto frame = backend_.forward_rows(std::span(plan).subspan(first, count));
            if (frame.rows != count || (first != 0U && (frame.logits.empty() != reply_.logits.empty() ||
                                                        frame.selected.empty() != reply_.selected.empty())))
                throw std::runtime_error("Gemma4 cohort: the frames of one round returned different layouts");
            reply_.vocab = frame.vocab;
            reply_.logits.insert(reply_.logits.end(), frame.logits.begin(), frame.logits.end());
            reply_.selected.insert(reply_.selected.end(), frame.selected.begin(), frame.selected.end());
            reply_.rows += count;
        }
        const bool device_picks = reply_.selected.size() == lanes.size();
        for (std::size_t row = 0; row < lanes.size(); ++row) {
            top[row] = device_picks ? sv::select_greedy_row(logit_width(), {}, reply_.selected[row])
                                    : sv::select_greedy_row(logit_width(), logits(row));
        }
        for (std::size_t row = 0; row < lanes.size(); ++row) transactions[row]->commit(1U);
    }

private:
    StreamState& open(std::uint32_t lane, std::size_t rows, std::uint64_t positions) {
        const auto max = backend_.config().max_positions;
        const auto context = positions == 0U ? max : static_cast<std::uint32_t>(std::min<std::uint64_t>(positions, max));
        auto& state = slots_.at(lane).state;
        state = backend_.create_stream(context);
        state->bind_request(static_cast<std::uint32_t>(rows), 1U);
        return *state;
    }

    void prefill_body(std::span<const sv::CohortPrompt> body) {
        std::array<std::unique_ptr<KvTxn>, kFrame> transactions;
        std::array<RowPlan, kFrame> plan{};
        std::size_t row = 0U;
        for (std::size_t i = 0; i < body.size(); ++i) {
            const auto& member = body[i];
            auto& txn = transactions[i];
            txn = slots_[member.lane].state->begin();
            for (std::size_t j = 0; j < member.tokens.size(); ++j, ++row)
                plan[row] = {member.lane, 0U, txn->frontier() + j, member.tokens[j], txn.get(), row,
                             true, false, false, false};
        }
        (void)backend_.forward_rows(std::span(plan).first(row));
        for (std::size_t i = 0; i < body.size(); ++i) transactions[i]->commit(body[i].tokens.size());
    }

    void prefill_tiled(std::span<const sv::CohortPrompt> body) {
        std::array<std::unique_ptr<KvTxn>, kRows> transactions;
        std::array<PrefillItem, kRows> items{};
        for (std::size_t i = 0; i < body.size(); ++i) {
            transactions[i] = slots_[body[i].lane].state->begin();
            items[i] = {transactions[i].get(), body[i].tokens};
        }
        if (backend_.prefill_rows_batch(std::span(items).first(body.size()), HiddenDemand::none, spec::TapRequest::none).size() != body.size())
            throw std::runtime_error("Gemma4 grouped prefill returned a different segment count");
        for (std::size_t i = 0; i < body.size(); ++i) transactions[i]->commit(body[i].tokens.size());
    }

    [[nodiscard]] std::span<const float> logits(std::size_t row) const {
        const auto vocab = logit_width();
        if (row >= reply_.rows || reply_.logits.size() != reply_.rows * vocab)
            throw std::runtime_error("Gemma4 cohort: target did not return logits");
        return std::span(reply_.logits).subspan(row * vocab, vocab);
    }
    Backend& backend_;
    struct Lane { std::unique_ptr<StreamState> state; bool scores = false; };
    std::vector<Lane> slots_;
    std::uint64_t admitted_ = 0U;
    ForwardResult reply_;
};

sv::CohortConfig schedule(std::uint32_t context) {
    sv::CohortConfig config;
    config.prompt_slice = context;
    config.context_draft = false;
    config.max_draft = 0U;
    config.prompt_group = sv::PrefillGroupPolicy::from_env([](const char* name) {
        const auto* value = envcfg::text(name);
        return std::string(value ? value : "");
    });
    config.trace_steps = envcfg::flag("STRIX_COHORT_TRACE_STEPS", false);
    return config;
}

sv::CohortSessionHooks request_hooks(std::uint32_t vocab) {
    sv::CohortSessionHooks hooks;
    hooks.validate = [vocab](const sv::GenerationJob& job) {
        if (job.prompt.empty() || job.copy_rows || job.window_rows ||
            std::ranges::any_of(job.prompt, [vocab](auto id) { return id >= vocab; }))
            throw std::invalid_argument("invalid Gemma4 cohort prompt or per-request row override");
    };
    hooks.prepare = [](const sv::GenerationJob&, sv::CohortRequest& req) {
        req.traits = {static_cast<std::uint32_t>(token_sampling_enabled(req.sampling))};
    };
    return hooks;
}

class PlainService final : public sv::SessionService {
public:
    PlainService(const ServePreparation& p, SessionAssets assets, const std::string& input)
        : assets_(std::move(assets)), settings_(p),
          stops_(gemma4::serve::Adapter(assets_.tokenizer).stop_ids()),
          backend_(std::make_unique<Slots>(*assets_.backend), assets_.backend->config().max_positions, kFrame,
                   p.deployment_slots,
                   [](Slots& slots, const sv::CohortPrefillScope& scope, bool) { slots.prefill_scope(scope); }, kRows),
          session_(queue_, backend_, schedule(backend_.max_positions()), request_hooks(assets_.backend->config().vocab)),
          api_(configure(), sv::ApiTokenizerBinding(gemma4::serve::api_tokenizer(assets_.tokenizer)), queue_,
               backend_.max_positions(), backend_.supports_final_logits()) {
        // Co-forward (STRIX_SERVE_CO_FORWARD=1, FAST / TURBO): a later prompt rides the step where the lanes verify.
        const auto phase = sv::co_forward_phase_program(p.options.profile.name, {});
        backend_.set_phase_program(phase);
        sv::print_co_forward_receipt(stderr, "gemma4", phase, backend_.forward_prompt_rows().phase_programs);
        if (!input.empty()) {
            std::cout << sv::run_token_cli(runtime(), queue_, input,
                static_cast<std::uint32_t>(p.options.request.max_tokens), stops_).dump() << '\n';
            startup_ = 0;
        }
    }

    sv::SessionRuntime& runtime() override { return session_.runtime(); }
    std::optional<int> startup() override { return startup_; }
    void handle(const sv::HttpRequest& request, sv::HttpResponseWriter& writer) override {
        api_.handle(request, writer);
    }
    void configure_listener(sv::HttpServerConfig& config) const override {
        if (settings_.bind_given) config.bind_address = settings_.options.bind;
        if (settings_.port_given) config.port = settings_.options.port;
    }

private:
    [[nodiscard]] sv::ApiConfig configure() const {
        sv::ApiConfig config;
        config.model_id = "nemotron-bolt-e4b";
        config.engine_description = "Gemma4 plain completion cohort";
        const auto& request = settings_.options.request;
        config.deployment = router_deployment(settings_.deployment, *assets_.backend, request, bool(assets_.drafts),
                                              strix::profile::name(settings_.options.profile.name));
        sv::configure_serial_sampling(config,request.sampling.policy(),request.sampling.explicit_temperature);
        config.minimum_prompt_tokens = 1U;
        config.default_max_tokens = static_cast<std::uint32_t>(request.max_tokens);
        config.strict_context_limit = true;
        config.request_timings = true;
        config.stop_tokens = stops_;
        config.responses = false;
        config.ollama_api = false;
        config.validate_request = [](const sv::HttpRequest& req, const sv::Json& body) {
            if (req.path == "/v1/chat/completions" || req.path == "/v1/messages" || req.path == "/v1/responses")
                throw sv::RequestFieldError("route", "the Gemma4 cohort serves /v1/completions");
            if (body.find("dflash")) throw sv::RequestFieldError("dflash", "the Gemma4 cohort uses plain decode");
        };
        session_.configure_api(config);
        return config;
    }

    SessionAssets assets_;
    ServePreparation settings_;
    std::vector<std::uint32_t> stops_;
    sv::FixedKvCohort<Slots> backend_;
    sv::GenerationQueue queue_;
    sv::CohortSession session_;
    sv::ApiService api_;
    std::optional<int> startup_;
};

} // namespace

std::unique_ptr<sv::SessionService> make_cohort_service(const ServePreparation& p, SessionAssets assets,
                                                       const std::string& prompt_u32) {
    return std::make_unique<PlainService>(p, std::move(assets), prompt_u32);
}

} // namespace strix::gemma4::engine
