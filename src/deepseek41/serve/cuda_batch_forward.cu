#include "strix/deepseek41/serve/cuda_batch_forward.hpp"
#include "strix/env_flags.hpp"
#include "strix/model_data/deepseek_v4_1_flash_1214.hpp"
#include "strix/serve/api.hpp"
#include "strix/serve/bpe_tokenizer.hpp"
#include "ds41_cohort.hpp"
#include "strix/serve/cohort_burst_scheduler.hpp"
#include "strix/serve/deepseek_chat.hpp"
#include "strix/serve/engine.hpp"
#include "strix/serve/http_server.hpp"
#include "strix/spec/draft/speculation_default.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <map>
#include <thread>

namespace strix::deepseek41::serve {
namespace common = ::strix::serve;
common::PrefillGroupCapacity CudaBatchForward::prompt_group_capacity() const {
    if (!reset) return CohortBackend::prompt_group_capacity();
    common::PrefillGroupCapacity cap;
    cap.members = cap.max_members_per_pass = slots;
    cap.rows = cap.max_rows_per_pass = rows;
    cap.member_rows = std::min(rows, chunk);
    cap.window_rows = rows;
    return cap;
}

void CudaBatchForward::prefill_group(std::span<const common::CohortPrompt> members) {
    // All fresh members run in one LayerCore pass. Each tail is its lane's
    // pending id, while every prompt row is committed to both KV and DSpark.
    std::array<Group, 16> groups{};
    std::array<unsigned, 32> tokens{}, top{};
    std::array<unsigned, 16> lengths{};
    unsigned at = 0, count = 0;
    for (const auto& m : members) {
        if (!m.first || !m.final || m.tokens.empty() || m.lane >= slots ||
            count >= slots || m.tokens.size() > rows - at)
            throw std::logic_error("invalid CUDA prompt group");
        reset(m.lane);
        lengths[count] = static_cast<unsigned>(m.tokens.size());
        groups[count] = {m.lane, lengths[count], false};
        groups[count].offset = at;
        std::copy(m.tokens.begin(), m.tokens.end(), tokens.begin() + at);
        at += lengths[count++];
    }
    verify(std::span(groups).first(count), std::span(tokens).first(at), std::span(top).first(at));
    commit(std::span(lengths).first(count));
    for (unsigned i = 0; i < count; ++i)
        pending[groups[i].lane] = top[groups[i].offset + lengths[i] - 1];
}

void CudaBatchForward::prefill(unsigned lane, Ids tokens, bool first) {
    pending.at(lane) = ingest(lane, tokens, first, {}, false);
}

void CudaBatchForward::prefill_request(unsigned lane, Ids tokens, bool first, const common::CohortPrefillScope& scope) {
    pending.at(lane) = ingest(lane, tokens, first, scope.prompt, store.at(lane) && !scope.final);
}

spec::ChainDrafter* CudaBatchForward::lane_chain_drafter(unsigned lane, unsigned anchor, std::uint64_t pos) {
    return lanes_binding ? lanes_binding->chain_drafter(lane, anchor, pos) : nullptr;
}

std::vector<spec::ChainArm> CudaBatchForward::lane_chain_arms(unsigned lane, unsigned anchor, std::uint64_t pos) {
    return lanes_binding ? lanes_binding->chain_arms(lane, anchor, pos) : std::vector<spec::ChainArm>{};
}

void CudaBatchForward::lane_observe_stream(unsigned lane, Ids stream) {
    if (lanes_binding) lanes_binding->observe_stream(lane, stream);
}

void CudaBatchForward::tune_lane_speculation(spec::BlockConfig& config) const {
    if (lanes_binding) lanes_binding->tune(config);
}

void CudaBatchForward::seed_lane_speculation(spec::BlockDrafter& drafter) const {
    if (lanes_binding) lanes_binding->seed(drafter);
}

bool CudaBatchForward::device_drafts() const {
    return !no_spec && !::strix::session::speculation_environment_requested_off() && bool(draft);
}

bool CudaBatchForward::proposes_in_round() const {
    return device_drafts() && bool(draft_batch);
}

void CudaBatchForward::unpack(const Draft& result, unsigned room, std::vector<unsigned>& tokens,
                              std::vector<double>& probability) {
    tokens.assign(result.tokens.begin() + 1, result.tokens.begin() + 1 + room);
    for (unsigned j = 0; j < room; ++j)
        probability.push_back(::strix::ds41::dspark::sigmoid(result.confidence[j]));
}

void CudaBatchForward::propose_round(std::span<const common::CohortProposal> proposals) {
    for (auto& offer : offers) offer.depth = 0;
    std::array<DraftRequest, 16> requests{};
    unsigned count = 0;
    for (const auto& p : proposals) {
        pending.at(p.lane) = p.pending;
        if (p.room) requests.at(count++) = {p.lane, p.pending, std::min(p.room, dspark::block_size)};
    }
    if (!draft_batch || count < 2U) return;
    const auto results = draft_batch(std::span(requests).first(count));
    if (results.size() != count) throw std::logic_error("CUDA draft batch size mismatch");
    for (unsigned i = 0; i < count; ++i)
        offers[requests[i].sequence] = {results[i], requests[i].depth};
}

void CudaBatchForward::propose(unsigned lane, unsigned room, std::vector<unsigned>& tokens,
                               std::vector<double>& probability) {
    tokens.clear();
    probability.clear();
    auto& offer = offers.at(lane);
    const auto depth = std::exchange(offer.depth, 0U);
    room = std::min(room, dspark::block_size);
    if (room && depth >= room && offer.draft.tokens[0] == pending.at(lane)) {
        unpack(offer.draft, room, tokens, probability);
    } else if (room && draft) draft(lane, pending.at(lane), room, tokens, probability);
}

void CudaBatchForward::propose(const common::CohortProposal& p, std::vector<unsigned>& tokens,
                               std::vector<double>& probability) {
    pending.at(p.lane) = p.pending;
    propose(p.lane, p.room, tokens, probability);
}

void CudaBatchForward::verify(std::span<const Group> groups, Ids tokens, std::span<unsigned> top) {
    if (groups.empty() || !staged.empty() || tokens.size() != top.size() || tokens.size() > rows)
        throw std::logic_error("invalid CUDA verify transaction");
    unsigned total = 0;
    for (const auto& g : groups) {
        if (!g.rows || g.lane >= slots || g.rows > rows - total)
            throw std::logic_error("invalid CUDA group");
        total += g.rows;
    }
    if (total != tokens.size()) throw std::logic_error("CUDA group size mismatch");
    forward(groups, tokens, top);
    for (const auto& g : groups) staged.push_back(g.rows);
}

void CudaBatchForward::commit(Ids accepted) {
    if (accepted.size() != staged.size() || staged.empty()) throw std::logic_error("missing CUDA groups");
    for (unsigned i = 0; i < staged.size(); ++i)
        if (!accepted[i] || accepted[i] > staged[i]) throw std::logic_error("invalid CUDA keep");
    keep(accepted);
    staged.clear();
}

void CudaBatchForward::run(common::GenerationQueue& queue, const std::function<void()>& ready) {
    if (!slots || slots > pending.size() || slots > rows || rows > 32 || !chunk)
        throw std::invalid_argument("invalid CUDA batch geometry");
    const bool spec_off = no_spec || ::strix::session::speculation_environment_requested_off();
    const bool model_draft = !spec_off && bool(draft);
    CohortDecoderConfig binding;
    binding.slots = slots;
    binding.capacity = context;
    binding.row_limit = rows;
    binding.window_rows = std::min(rows, dspark::block_size + 1U);
    binding.context_draft = !spec_off && ::strix::envcfg::flag("STRIX_DS41_LOOKUP", true);
    binding.max_draft = (model_draft || binding.context_draft) ? binding.window_rows - 1U : 0U;
    binding.draft_ranks = model_draft ? 1U : 0U;
    binding.price_mixed_rows = binding.dynamic_draft_gate = model_draft;
    auto config = ds41_cohort_scheduling(binding);
    config.prompt_slice = chunk;
    config.prompt_group = common::burst_policy(common::PrefillGroupPolicy::from_process_env(), slots, rows);
    config.balance_verify_windows = model_draft && bool(draft_batch);
    lanes_binding = model_draft ? std::make_shared<Ds41LaneDraft>(*this, config) : nullptr;
    common::CohortDecoder decoder(*this, config);
    if (ready) ready();
    struct Request {
        common::TakenJob owner;
        std::size_t prompt_tokens;
    };
    std::map<std::uint64_t, Request> live;
    std::uint64_t serial = 0;
    try {
        for (;;) {
            while (live.size() < slots) {
                auto req = queue.take(live.empty());
                if (!req) break;
                const auto size = req->job.prompt.size();
                auto& owner = live.emplace(++serial, Request{std::move(*req), size}).first->second.owner;
                auto& job = owner.job;
                if (job.constraint) {
                    queue.finish(owner, {}, "CUDA packed decode requires greedy text");
                    live.erase(serial);
                    continue;
                }
                common::CohortRequest request;
                request.id = serial;
                request.prompt = std::move(job.prompt);
                request.max_tokens = job.max_tokens;
                request.stop = job.stop_tokens;
                request.retain = job.cache_retention != common::CacheRetention::no_store;
                request.cancelled = [ticket = owner.ticket] { return ticket->cancelled(); };
                request.publish = job.on_tokens;
                if (job.on_admitted) job.on_admitted();
                decoder.submit(std::move(request));
            }
            if (live.empty()) break;
            if (!decoder.idle()) decoder.step();
            for (auto& result : decoder.drain_finished()) {
                auto& request = live.at(result.id);
                auto& owner = request.owner;
                common::GenerationStats stats;
                stats.prompt_tokens = request.prompt_tokens;
                stats.cached_tokens = result.restored;
                stats.generated_tokens = result.ids.size();
                stats.finish = result.finish;
                stats.cycles = result.steps;
                stats.proposed = result.drafted;
                stats.accepted = result.accepted;
                stats.queue_ms = std::chrono::duration<double, std::milli>(owner.started - owner.submitted).count();
                if (!result.ids.empty()) {
                    stats.prefill_ms = result.first_ms - result.submit_ms;
                    stats.decode_ms = result.done_ms - result.first_ms;
                    stats.first_token_ms = stats.queue_ms + stats.prefill_ms;
                }
                queue.finish(owner, stats, result.error);
                live.erase(result.id);
            }
            decoder.release_drained();
        }
    } catch (...) {
        for (auto& [id, request] : live) queue.finish(request.owner, {}, "CUDA batch failed");
        queue.shutdown();
        throw;
    }
}

void CudaBatchForward::listen(std::shared_ptr<const common::BpeTokenizer> tokenizer,
                              const std::string& host, unsigned port, const std::string& model_id,
                              unsigned request_limit) {
    if (port > 65535 || !slots || !context) throw std::invalid_argument("invalid CUDA server limits");
    common::GenerationQueue queue;
    common::ApiConfig config;
    config.model_id = model_id;
    config.http_slots = slots;
    config.engine_description = "DeepSeek V4.1 CUDA packed greedy";
    config.reasoning_closure_suffix.clear();
    config.numeric_reasoning_effort = true;
    config.chat_renderer = [](const common::ChatTemplateInput& in) { return common::render_deepseek_v41_chat(in); };
    config.output_parser = [](const std::string& t, bool thinking, const common::Json& tools) {
        return common::parse_deepseek_v41_output(t, thinking, tools);
    };
    config.tool_call_marker = common::deepseek_v41_tool_marker;
    config.stop_tokens = {tokenizer->eos_token()};
    for (auto id : model_data::deepseek_v4_1_flash_1214::sampling::stop_tokens)
        if (id != tokenizer->eos_token()) config.stop_tokens.push_back(id);
    common::ApiService api(std::move(config), tokenizer, queue, context, false);
    common::HttpServerConfig http;
    http.bind_address = host;
    http.port = static_cast<std::uint16_t>(port);
    common::HttpServer server(http, [&](const auto& req, auto& response) {
        api.handle(req, response);
        if (request_limit && queue.snapshot().completed >= request_limit) queue.shutdown();
    });
    std::exception_ptr failure;
    std::thread listener;
    try {
        run(queue, [&] {
            server.listen();
            api.set_state("ready");
            listener = std::thread([&] {
                try { server.serve(); } catch (...) { failure = std::current_exception(); }
                queue.shutdown();
            });
            std::fprintf(stderr, "READY http://%s:%u slots=%u\n", host.c_str(), unsigned(server.port()), slots);
        });
    } catch (...) {
        server.stop();
        if (listener.joinable()) listener.join();
        throw;
    }
    server.stop();
    listener.join();
    if (failure) std::rethrow_exception(failure);
}
}
