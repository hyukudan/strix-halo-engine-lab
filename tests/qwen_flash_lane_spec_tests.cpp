#include "strix/cuda/qwen_cohort.hpp"

#include <array>
#include <cstdio>
#include <cstdlib>
#include <numeric>

namespace {
namespace qc = strix::cuda::qwen_cohort;
namespace qp = strix::cuda::qwen_prefill;

void check(bool condition, const char* message) {
    if (condition) return;
    std::fprintf(stderr, "Qwen Flash lane speculation: %s\n", message);
    std::exit(1);
}

std::uint32_t predict(std::uint32_t token, std::uint64_t position) {
    return static_cast<std::uint32_t>((token * 17U + position * 13U + 7U) % 997U);
}

struct FakePrefill {
    explicit FakePrefill(std::uint32_t sessions) : lengths(sessions, 5U) {}

    std::uint32_t window_capacity() const { return qc::kMaxWindowRows; }
    std::uint64_t max_positions() const { return 64U; }
    std::uint64_t capacity(qp::SessionId) const { return max_positions(); }
    std::uint64_t length(qp::SessionId session) const { return lengths.at(session); }
    bool mtp_deferred(qp::SessionId session) const { return session < deferred.size() && deferred[session] != 0; }
    void mtp_settle(qp::SessionId) {}

    qp::Draft draft(qp::SessionId id, std::uint32_t pending, std::uint32_t depth, float) const {
        ++serial_draft_calls;
        qp::Draft out;
        auto position = length(id);
        for (std::uint32_t d = 0; d < depth; ++d, ++position) {
            pending = predict(pending, position);
            if ((id + position) % 11U == 0U) pending ^= 1U;
            out.tokens.push_back(pending);
            out.probability.push_back(1.0F);
        }
        return out;
    }

    std::vector<qp::Draft> draft_cohort(const std::vector<qp::DraftRequest>& requests) {
        check(requests.size() <= qc::kWindowRows, "MTP batch exceeds the engine owner");
        ++draft_cohort_calls;
        if (requests.size() > 1U) ++batched_draft_passes;
        std::vector<qp::Draft> out;
        for (const auto& request : requests) {
            check(request.depth != 0U, "batched MTP requests must contain only active chains");
            out.push_back(draft(request.session, request.pending, request.depth, request.min_probability));
        }
        return out;
    }

    std::vector<qp::StepResult> verify_cohort(const std::vector<qp::CohortRows>& groups, bool) {
        check(staged.empty() && groups.size() <= qc::kMaxWindowSessions, "invalid staged groups");
        std::uint32_t rows = 0;
        std::vector<qp::StepResult> out;
        for (const auto& group : groups) {
            check(group.rows != 0U && group.position == length(group.session), "wrong lane position or row count");
            auto& lane = out.emplace_back();
            for (std::uint32_t row = 0; row < group.rows; ++row)
                lane.argmax.push_back(predict(group.tokens[row], group.position + row));
            staged.emplace_back(group.session, group.rows);
            rows += group.rows;
        }
        check(rows <= qc::kMaxWindowRows, "verify exceeds the engine owner");
        return out;
    }

    void commit_cohort(const std::vector<std::uint32_t>& keep) {
        check(keep.size() == staged.size(), "commit count differs from verify");
        for (std::size_t i = 0; i < keep.size(); ++i) {
            check(keep[i] <= staged[i].second, "commit exceeds the verified group");
            lengths[staged[i].first] += keep[i];
        }
        staged.clear();
    }

    std::vector<std::uint64_t> lengths;
    std::vector<char> deferred;
    std::vector<std::pair<qp::SessionId, std::uint32_t>> staged;
    std::uint32_t batched_draft_passes = 0;
    std::uint32_t draft_cohort_calls = 0;
    mutable std::uint32_t serial_draft_calls = 0;
};

std::uint32_t target_count(std::uint32_t lane) { return 12U + lane % 7U; }

using Replies = std::vector<std::vector<std::uint32_t>>;

Replies run(std::uint32_t sessions, bool spec) {
    FakePrefill engine(sessions);
    qc::DraftRoundCost cost{0.0, 0.9, 1.0};
    qc::StepOptions opts;
    opts.mtp = spec;
    opts.budget = qc::kMaxWindowRows;
    opts.wide_rule = 0;
    opts.draft_batch = 1;
    if (spec) opts.round_cost = &cost;
    std::vector<qc::Stream> lanes;
    Replies emitted(sessions);
    for (std::uint32_t i = 0; i < sessions; ++i)
        lanes.push_back({.session = i, .pending = 30U + i, .position = engine.length(i),
                         .tokens_left = target_count(i)});
    while (!lanes.empty()) {
        const auto replies = qc::step(engine, lanes, opts);
        for (std::size_t i = 0; i < lanes.size(); ++i) {
            auto& ids = emitted[lanes[i].session];
            const auto& tokens = replies[i].tokens;
            check(!tokens.empty(), "step did not emit an ID");
            if (lanes.size() > 1U)
                check(tokens.size() <= lanes[i].tokens_left, "step missed the request's generation limit");
            const auto used = std::min<std::size_t>(lanes[i].tokens_left, tokens.size());
            ids.insert(ids.end(), tokens.begin(), tokens.begin() + static_cast<std::ptrdiff_t>(used));
            lanes[i].tokens_left -= static_cast<std::uint32_t>(used);
        }
        std::erase_if(lanes, [](const qc::Stream& stream) { return stream.tokens_left == 0U; });
    }
    if (spec && sessions > 1U)
        check(engine.batched_draft_passes > 0U, "multi-lane case did not use batched MTP");
    return emitted;
}

void cost_changes_depth() {
    std::array<strix::serve::LaneDemand, 32> demands{};
    for (std::uint32_t i = 0; i < demands.size(); ++i)
        demands[i] = {.lane = i, .remaining_tokens = 20U, .max_rows = 5U, .accept = {}};
    qc::WideModel model;
    model.wide_ms = 25.0;
    const auto cheap = qc::price_windows(demands, 16, model, 0.0);
    const auto expensive = qc::price_windows(demands, 16, model, 100.0);
    check(std::accumulate(cheap.rows.begin(), cheap.rows.end(), 0U) > 32U, "cheap MTP must get rows at C32");
    check(std::accumulate(expensive.rows.begin(), expensive.rows.end(), 0U) == 32U,
          "MTP proposal cost must make an unprofitable round plain");
}
void sparse_uncosted_draft_batch_compacts() {
    // Default uncosted path (round_cost == nullptr) with > kWindowRows lanes where only lanes 0 and 8
    // have active MTP chains (lanes 1..7 are deferred): both active chains must compact into ONE
    // batched draft_cohort call rather than splitting into two 1-chain serial fallbacks.
    constexpr std::uint32_t sessions = 10U;
    FakePrefill batched(sessions), serial(sessions);
    batched.deferred.assign(sessions, 1);
    batched.deferred[0] = 0;
    batched.deferred[8] = 0;
    serial.deferred = batched.deferred;

    std::vector<qc::Stream> lanes_batched, lanes_serial;
    for (std::uint32_t i = 0; i < sessions; ++i) {
        lanes_batched.push_back({.session = i, .pending = 40U + i, .position = batched.length(i), .tokens_left = 10U});
        lanes_serial.push_back({.session = i, .pending = 40U + i, .position = serial.length(i), .tokens_left = 10U});
    }
    qc::StepOptions opts_batched;
    opts_batched.mtp = true;
    opts_batched.depth = 3U;
    opts_batched.budget = qc::kMaxWindowRows;
    opts_batched.wide_rule = 0;
    opts_batched.draft_batch = 1;
    opts_batched.round_cost = nullptr;

    qc::StepOptions opts_serial = opts_batched;
    opts_serial.draft_batch = 0;

    const auto r_batched = qc::step(batched, lanes_batched, opts_batched);
    const auto r_serial = qc::step(serial, lanes_serial, opts_serial);

    check(batched.draft_cohort_calls == 1U && batched.batched_draft_passes == 1U,
          "sparse active chains across >8 lanes must compact into one batched draft_cohort call");
    check(serial.draft_cohort_calls == 0U && serial.serial_draft_calls == 2U,
          "draft_batch=0 must fall back to serial per-session draft()");
    for (std::uint32_t i = 0; i < sessions; ++i) {
        check(r_batched[i].tokens == r_serial[i].tokens, "batched and serial sparse draft tokens differ");
        check(r_batched[i].drafted == r_serial[i].drafted, "batched and serial sparse draft counts differ");
    }
}
}  // namespace

int main() {
    cost_changes_depth();
    sparse_uncosted_draft_batch_compacts();
    for (const std::uint32_t width : {1U, 2U, 4U, 8U, 16U, 32U}) {
        const auto plain = run(width, false);
        const auto spec = run(width, true);
        check(spec == plain, "speculation changed the IDs");
        for (std::uint32_t lane = 0; lane < width; ++lane) {
            std::vector<std::uint32_t> solo;
            auto token = 30U + lane;
            for (std::uint32_t i = 0; i < target_count(lane); ++i) {
                token = predict(token, 5U + i);
                solo.push_back(token);
            }
            check(spec[lane] == solo, "lane IDs differ from solo target");
        }
    }
    std::puts("Qwen Flash cohort lane IDs == solo at C1/C2/C4/C8/C16/C32");
}
