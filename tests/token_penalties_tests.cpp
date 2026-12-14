// Host contract of the shared token penalties (strix/token_penalties.hpp, identity logit-transform-v1), their command
// line spelling (SamplingCli), the selection that executes them for a logits-reading owner
// (LogitTransformSelection), the shared stop-token set and the thinking-row helpers of a looped depth.
#include "strix/core/loop_adapter.hpp"
#include "strix/serve/logit_transform_selection.hpp"
#include "strix/serve/sampling_cli.hpp"
#include "strix/serve/serial_selection.hpp"
#include "strix/serve/stop_tokens.hpp"
#include "strix/session/embed_rows.hpp"
#include "strix/token_penalties.hpp"
#include "strix/token_sampling.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <initializer_list>
#include <iostream>
#include <limits>
#include <memory>
#include <new>
#include <optional>
#include <set>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

// Allocation probe of this test binary (single-threaded): counts the allocations made while it is armed and can fail
// one of them, or all of them, with std::bad_alloc.
namespace probe {
bool armed = false;
std::size_t allocations = 0;
std::size_t fail_at = SIZE_MAX;  // the index (from arming) of the one allocation that fails
bool fail_all = false;
#if defined(__GNUC__)
__attribute__((noinline))
#endif
void deallocate(void* memory) noexcept { std::free(memory); }
}  // namespace probe

void* operator new(std::size_t size) {
    if (probe::armed) {
        const auto index = probe::allocations++;
        if (probe::fail_all || index == probe::fail_at) throw std::bad_alloc();
    }
    if (void* memory = std::malloc(size != 0U ? size : 1U)) return memory;
    throw std::bad_alloc();
}
void operator delete(void* memory) noexcept { probe::deallocate(memory); }
void operator delete(void* memory, std::size_t) noexcept { ::operator delete(memory); }

namespace {

namespace sv = strix::serve;

int failures = 0;

// Runs `call` with the probe armed and returns the allocations it made.
template <class Call>
std::size_t allocations_of(Call&& call, std::size_t fail_at = SIZE_MAX, bool fail_all = false) {
    probe::allocations = 0;
    probe::fail_at = fail_at;
    probe::fail_all = fail_all;
    probe::armed = true;
    struct Disarm {
        ~Disarm() { probe::armed = false; }
    } disarm;
    call();
    return probe::allocations;
}

void expect(bool condition, const char* message) {
    if (!condition) {
        std::cerr << "FAIL: " << message << '\n';
        ++failures;
    }
}

template <class Error, class Call>
bool throws(Call&& call) {
    try {
        call();
    } catch (const Error&) {
        return true;
    } catch (...) {
        return false;
    }
    return false;
}

bool same_bits(std::span<const float> a, std::span<const float> b) {
    return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size_bytes()) == 0;
}

std::uint32_t first_max(std::span<const float> row) {
    return static_cast<std::uint32_t>(std::max_element(row.begin(), row.end()) - row.begin());
}

// A model stuck on one token: whatever came before, id 2 leads, id 1 is the runner-up, the rest trail.
constexpr std::array<float, 6> kAttractor{-1.0F, 3.0F, 4.0F, 0.5F, -2.0F, 1.0F};

// Greedy decode of the attractor through one request history.
std::vector<std::uint32_t> greedy_reply(const strix::TokenPenalties& penalties, std::size_t tokens) {
    const std::array<std::uint32_t, 2> prompt{0U, 5U};
    strix::TokenPenaltyHistory history(penalties, prompt);
    std::vector<std::uint32_t> reply;
    for (std::size_t i = 0; i < tokens; ++i) {
        auto row = kAttractor;
        history.apply(row);
        reply.push_back(first_max(row));
        history.accept(reply.back());
    }
    return reply;
}

void neutral_penalties_keep_the_bits() {
    const strix::TokenPenalties neutral;
    expect(!neutral.active(), "the default penalties are inactive");
    std::array<float, 6> row{-0.0F, 3.25F, std::numeric_limits<float>::denorm_min(), -7.5F, 1e30F, 0.1F};
    const auto before = row;
    const std::array<std::uint32_t, 3> prompt{1U, 3U, 4U};
    strix::TokenCounts counts{{1U, 4U}, {3U, 1U}};
    strix::apply_token_penalties(row, neutral, prompt, counts);
    expect(same_bits(row, before), "neutral penalties changed a logit bit");

    strix::TokenPenaltyHistory history(neutral, prompt);
    history.accept(1U);
    history.accept(1U);
    history.apply(row);
    expect(same_bits(row, before) && history.reply_counts().empty() && history.reply_tokens() == 2U,
           "an inactive history changed a logit or tracked counts");
    expect(greedy_reply(neutral, 6U) == std::vector<std::uint32_t>(6U, 2U),
           "the unpenalized fixture is not a repetition attractor");

    // The HTTP transform with neutral fields and no bias is the same no-op.
    sv::LogitTransform transform;
    expect(!transform.active() && !transform.penalties().active(), "the default logit transform is active");
    sv::apply_logit_transform(row, transform, prompt, counts);
    expect(same_bits(row, before), "the neutral logit transform changed a logit bit");
}

void penalty_arithmetic() {
    const std::array<std::uint32_t, 2> prompt{0U, 3U};
    const strix::TokenCounts counts{{1U, 3U}, {4U, 1U}};

    // Repetition: every seen id once, positive divided, negative multiplied (further from selection), zero kept.
    std::array<float, 6> row{-1.5F, 3.0F, 4.0F, 0.0F, -2.0F, 1.0F};
    strix::apply_token_penalties(row, {.repetition = 2.0}, prompt, counts);
    expect(row == std::array<float, 6>{-3.0F, 1.5F, 4.0F, 0.0F, -4.0F, 1.0F},
           "repetition > 1 must divide positive and multiply negative logits of seen ids only");
    // repetition < 1 rewards seen ids by the same rule.
    row = {-1.5F, 3.0F, 4.0F, 0.0F, -2.0F, 1.0F};
    strix::apply_token_penalties(row, {.repetition = 0.5}, prompt, counts);
    expect(row == std::array<float, 6>{-0.75F, 6.0F, 4.0F, 0.0F, -1.0F, 1.0F}, "repetition < 1 arithmetic");

    // Presence: once per reply id. Frequency: per occurrence. Prompt ids are not counted by either.
    row = {-1.5F, 3.0F, 4.0F, 0.0F, -2.0F, 1.0F};
    strix::apply_token_penalties(row, {.presence = 1.5}, prompt, counts);
    expect(row == std::array<float, 6>{-1.5F, 1.5F, 4.0F, 0.0F, -3.5F, 1.0F}, "presence arithmetic");
    row = {-1.5F, 3.0F, 4.0F, 0.0F, -2.0F, 1.0F};
    strix::apply_token_penalties(row, {.frequency = 0.5}, prompt, counts);
    expect(row == std::array<float, 6>{-1.5F, 1.5F, 4.0F, 0.0F, -2.5F, 1.0F}, "frequency arithmetic");

    // Narrow the additive operand before subtracting. An FP64 subtraction flips the winner.
    std::array<float, 2> close{1.0F, std::nextafter(0.1F, 1.0F)};
    strix::apply_token_penalties(close, {.presence = 0.9}, {}, {{0U, 1U}});
    expect(std::bit_cast<std::uint32_t>(close[0]) == 0x3dccccd0U && close[0] > close[1], "presence rounding");

    // All three: repetition first, then the additive terms.
    row = {-1.5F, 3.0F, 4.0F, 0.0F, -2.0F, 1.0F};
    strix::apply_token_penalties(row, {.presence = 0.25, .frequency = 0.5, .repetition = 2.0}, prompt, counts);
    expect(row == std::array<float, 6>{-3.0F, -0.25F, 4.0F, 0.0F, -4.75F, 1.0F}, "combined penalty order");

    // The HTTP transform applies the same penalties, then its bias.
    row = {-1.5F, 3.0F, 4.0F, 0.0F, -2.0F, 1.0F};
    sv::LogitTransform transform;
    transform.presence = 0.25;
    transform.frequency = 0.5;
    transform.repetition = 2.0;
    transform.bias = {{5U, 2.0}};
    sv::apply_logit_transform(row, transform, prompt, counts);
    expect(row == std::array<float, 6>{-3.0F, -0.25F, 4.0F, 0.0F, -4.75F, 3.0F},
           "the request transform is not the shared penalties followed by logit_bias");

    expect(throws<std::out_of_range>([&] {
               strix::apply_token_penalties(row, {.presence = 1.0}, prompt, strix::TokenCounts{{6U, 1U}});
           }) && throws<std::out_of_range>([&] {
               const std::array<std::uint32_t, 1> outside{9U};
               strix::apply_token_penalties(row, {.repetition = 2.0}, outside, {});
           }),
           "an id outside the row must be refused");
    for (const auto& bad : {strix::TokenPenalties{.presence = 2.5}, strix::TokenPenalties{.frequency = -2.5},
                            strix::TokenPenalties{.repetition = 0.0}, strix::TokenPenalties{.repetition = 11.0},
                            strix::TokenPenalties{.presence = std::numeric_limits<double>::quiet_NaN()},
                            strix::TokenPenalties{.repetition = std::numeric_limits<double>::quiet_NaN()}})
        expect(throws<std::invalid_argument>([&] { strix::validate_token_penalties(bad); }) &&
                   throws<std::invalid_argument>([&] { strix::TokenPenaltyHistory history(bad, prompt); }),
               "an out-of-range penalty must be refused");
    strix::validate_token_penalties({.presence = -2.0, .frequency = 2.0, .repetition = 0.1});
    strix::validate_token_penalties({.repetition = 10.0});
}

void penalties_break_the_greedy_attractor() {
    // presence 1.5: id 2 (4.0) falls to 2.5 after its first emission, so id 1 (3.0) wins; id 1 then falls to 1.5
    // and id 2 leads again at 2.5 for good (presence does not grow with the count).
    expect(greedy_reply({.presence = 1.5}, 5U) == std::vector<std::uint32_t>{2U, 1U, 2U, 2U, 2U},
           "presence 1.5 did not move the greedy pick off the repeated token");
    // frequency 0.6 grows with every occurrence: the two leaders alternate, then the next candidates enter.
    const auto frequency = greedy_reply({.frequency = 0.6}, 8U);
    expect(frequency == std::vector<std::uint32_t>{2U, 2U, 1U, 2U, 1U, 2U, 1U, 2U},
           "frequency 0.6 did not spread the greedy picks deterministically");
    // frequency 2.0: the leaders fall below the untouched candidates, which then enter (a tie keeps the lowest id).
    expect(greedy_reply({.frequency = 2.0}, 6U) == std::vector<std::uint32_t>{2U, 1U, 2U, 1U, 5U, 3U},
           "frequency 2.0 did not walk down the candidates");
    // repetition 2: id 2 becomes 2.0 after its first emission, id 1 leads (3.0), then becomes 1.5 itself.
    expect(greedy_reply({.repetition = 2.0}, 4U) == std::vector<std::uint32_t>{2U, 1U, 2U, 2U},
           "repetition 2.0 did not move the greedy pick off the repeated token");
    // Prompt ids count for repetition from the first row: id 2 in the prompt loses the first pick.
    const std::array<std::uint32_t, 1> prompt{2U};
    strix::TokenPenaltyHistory history({.repetition = 2.0}, prompt);
    auto row = kAttractor;
    history.apply(row);
    expect(first_max(row) == 1U, "repetition ignored a prompt id");
    for (const auto& penalties : {strix::TokenPenalties{.presence = 1.5}, strix::TokenPenalties{.frequency = 0.6},
                                  strix::TokenPenalties{.repetition = 2.0}})
        expect(greedy_reply(penalties, 12U) == greedy_reply(penalties, 12U), "a penalized greedy reply is not deterministic");
}

void sampling_cli_flags() {
    using Cli = sv::SamplingCli;
    for (const auto* flag : {"--presence-penalty", "--frequency-penalty", "--repetition-penalty", "--temp", "--temperature"})
        expect(Cli::matches(flag), "the sampling option reader does not own a sampling flag");
    expect(!Cli::matches("--repeat-penalty") && !Cli::matches("--penalty"), "unknown penalty spelling was accepted");

    Cli cli{Cli::Penalties::executed};
    expect(!cli.penalties().active(), "omitted penalty flags must stay neutral");
    const auto read = [](Cli& target, std::string_view flag, std::string_view value) {
        return target.read(flag, [&] { return value; });
    };
    expect(read(cli, "--presence-penalty", "1.5") && read(cli, "--frequency-penalty", "-0.25") &&
               read(cli, "--repetition-penalty", "1.1") && read(cli, "--temp", "0.7"),
           "a sampling flag was not read");
    expect(cli.penalties().presence == 1.5 && cli.penalties().frequency == -0.25 && cli.penalties().repetition == 1.1 &&
               cli.penalties().active() && cli.temperature_supplied() && cli.policy().temperature == 0.7F,
           "the parsed penalties or --temp differ from the flags");
    Cli neutral{Cli::Penalties::executed};
    expect(read(neutral, "--presence-penalty", "0") && read(neutral, "--frequency-penalty", "0") &&
               read(neutral, "--repetition-penalty", "1") && !neutral.penalties().active(),
           "explicit neutral values must stay inactive");
    for (const auto& [flag, value] : std::initializer_list<std::pair<std::string_view, std::string_view>>{
             {"--presence-penalty", "2.01"}, {"--presence-penalty", "nan"}, {"--presence-penalty", "x"},
             {"--frequency-penalty", "-2.5"}, {"--frequency-penalty", "inf"}, {"--frequency-penalty", ""},
             {"--repetition-penalty", "0"}, {"--repetition-penalty", "-1"}, {"--repetition-penalty", "10.5"},
             {"--repetition-penalty", "1.0x"}}) {
        Cli bad{Cli::Penalties::executed};
        expect(throws<std::invalid_argument>([&] { (void)read(bad, flag, value); }) && !bad.penalties().active(),
               "an invalid penalty value was accepted");
    }
    // A command that does not execute penalties refuses the flag by name before reading its value.
    for (const auto* flag : {"--presence-penalty", "--frequency-penalty", "--repetition-penalty"}) {
        Cli refusing;
        bool value_read = false;
        std::string message;
        try {
            (void)refusing.read(flag, [&] { value_read = true; return std::string_view("1"); });
        } catch (const std::invalid_argument& error) {
            message = error.what();
        }
        expect(!value_read && message == std::string(flag) + " is not executed by this command",
               "an unbound command accepted a penalty flag");
    }
    Cli plain;
    expect(read(plain, "--temp", "0") && !read(plain, "--loop", "1"), "plain sampling flags changed");
}

// The reference of a selection: the serial history with the same arithmetic, greedy.
std::vector<std::uint32_t> reference_reply(const sv::LogitTransform& transform, std::span<const std::uint32_t> prompt,
                                           std::size_t tokens) {
    strix::TokenCounts counts;
    std::vector<std::uint32_t> reply;
    for (std::size_t i = 0; i < tokens; ++i) {
        auto row = kAttractor;
        sv::apply_logit_transform(row, transform, prompt, counts);
        reply.push_back(first_max(row));
        ++counts[reply.back()];
    }
    return reply;
}

// The original vocabulary bitmap is the oracle. Use FP32 deltas which differ
// from subtracting in double, overlapping histories, and a repeated bias entry.
void indexed_penalties() {
    std::vector<std::uint32_t> prompt(8192U, 2U);
    prompt.insert(prompt.end(), {7U, 2U, 1U, 7U, 0U});
    sv::LogitTransform t;
    t.presence = 0.10000003;
    t.frequency = -0.12345677;
    t.repetition = 1.10000003;
    t.bias = {{3U, 0.33333331}, {2U, -0.05}, {3U, 0.12345678}};
    const auto oracle = [&](auto row, const strix::TokenCounts& reply) {
        std::vector<bool> seen(row.size());
        for (auto id : prompt) seen.at(id) = true;
        for (const auto& entry : reply) seen.at(entry.first) = true;
        for (std::size_t i = 0; i < row.size(); ++i)
            if (seen[i]) row[i] = static_cast<float>(row[i] > 0 ? row[i] / t.repetition : row[i] * t.repetition);
        for (const auto& [id, count] : reply) {
            row[id] -= static_cast<float>(t.presence);
            row[id] -= static_cast<float>(t.frequency * static_cast<double>(count));
        }
        for (const auto& [id, bias] : t.bias) row[id] += static_cast<float>(bias);
        return row;
    };
    constexpr std::array input{-0.0F, -2.251F, 2.0F, 0.25F, 0.5F, -1.5F, 0.0F, 1.0F};
    strix::TokenPenaltyPlan plan(t.penalties(), prompt);
    strix::TokenCounts counts{{1U, 3U}, {2U, 2U}, {3U, 7U}, {6U, 1U}};
    auto row = input;
    const auto expected = oracle(input, counts);
    expect(allocations_of([&] { sv::apply_indexed_logit_transform(row, plan, t.bias, counts); }) == 0U &&
               same_bits(row, expected), "indexed penalties allocated or changed FP32 bits");
    row = input;
    counts.emplace(8U, 1U);
    expect(throws<std::out_of_range>([&] { plan.apply(row, counts); }) && same_bits(row, input),
           "an invalid reply partially applied repetition");
    counts.clear();
    expect(throws<std::out_of_range>([&] { plan.apply(std::span(row).first(7U), counts); }) && same_bits(row, input),
           "a changed vocabulary silently accepted a prompt id");

    // Warm serial selection needs no temporary bitmap, branch map, or prompt copy.
    sv::LogitTransformSelection greedy(t, prompt);
    (void)greedy.select(input);
    greedy.discard();
    std::uint32_t pick = UINT32_MAX;
    expect(allocations_of([&] { pick = greedy.select(input); }) == 0U && pick == first_max(oracle(input, counts)),
           "repeated serial selection allocated or changed the first winner");
    sv::LogitTransform tie;
    tie.repetition = 2.0;
    sv::LogitTransformSelection tied(tie, prompt);
    expect(tied.select(std::array{0.0F, 0.0F, 4.0F, 2.0F, 1.0F, -1.0F, -1.0F, -1.0F}) == 2U,
           "repeated prompt membership changed the lowest-id tie");

    strix::TokenSamplingPolicy policy;
    policy.temperature = 1.0F;
    policy.seed = 3187U;
    auto sampler = std::make_shared<strix::TokenSampler>(policy, strix::TokenSamplerOptions{});
    strix::TokenSampler reference(policy, strix::TokenSamplerOptions{});
    sv::LogitTransformSelection sampled(t, prompt, sampler);
    for (unsigned i = 0; i < 32U; ++i) {
        auto logits = oracle(input, counts);
        const auto want = reference.decide_uncounted(logits, prompt.size() + i, nullptr).token;
        expect(sampled.select(input) == want, "sampling lost the original absolute position");
        (void)sampled.seal();
        expect(sampled.selected() == i && sampled.reply_counts() == counts && sampled.select(input) == want,
               "a cancelled seal modified indexed sampling");
        sampled.seal()->publish();
        ++counts[want];
    }
    expect(sampled.reply_counts() == counts, "indexed publication lost committed counts");
}

void serial_selection() {
    const std::array<std::uint32_t, 1> prompt{0U};
    constexpr std::array<float, 3> logits{1.0F, 3.0F, 2.0F};
    unsigned reads = 0, attempts = 0;
    const auto read = [&](std::span<float> row) {
        ++reads;
        std::ranges::copy(logits, row.begin());
    };
    bool fused = false;
    const auto attempt = [&](strix::TokenSampler& sampler, std::uint64_t position, std::uint32_t& id) {
        ++attempts;
        expect(sampler.coupled(), "serial device sampler must be coupled");
        id = sampler.decide_uncounted(logits, position, nullptr).token;
        return fused;
    };
    sv::SamplingCli cli{sv::SamplingCli::Penalties::executed};
    sv::SerialRowSelection greedy(cli.row_rule(), {}, prompt, 3U);
    expect(!greedy.device_sampler() && throws<std::logic_error>([&] { (void)greedy.select(1, attempt, read); }) &&
           reads == 0U && attempts == 0U, "neutral greedy must keep its device ID");
    cli.read("--presence-penalty", [] { return "1.5"; });
    sv::SerialRowSelection penalized(cli.row_rule(), cli.penalties(), prompt, 3U);
    const auto first = penalized.select(1, attempt, read);
    expect(first == 1U && penalized.select(1, attempt, read) == first, "a provisional ID entered penalty history");
    penalized.accept(first);
    expect(penalized.select(2, attempt, read) == 2U && reads == 3U && !attempts, "committed penalty or full row missing");
    cli.read("--top-p", [] { return "0.95"; });
    cli.read("--seed", [] { return "120"; });
    const auto rule = cli.row_rule();
    sv::SerialRowSelection sampled(rule, {}, prompt, 3U);
    expect(rule.sampled() && sampled.device_sampler(), "filter-only serial sample lost its sampler");
    for (std::uint64_t pos = 1; pos <= 16U; ++pos) {
        fused = pos % 2U == 0U;
        expect(sampled.select(pos, attempt, read) == rule.row_token(logits, pos), "device and fallback draw differ");
    }
    expect(attempts == 16U && reads == 11U, "a fused pick read a host row or skipped fallback");
    sv::SerialRowSelection both(rule, cli.penalties(), prompt, 3U);
    both.accept(1U);
    const std::array<float, 3> transformed{1.0F, 1.5F, 2.0F};
    expect(!both.device_sampler() && both.select(2, attempt, read) == rule.row_token(transformed, 2) &&
           attempts == 16U && reads == 12U, "sampled penalty must draw from the transformed row");
}

// Compare the FP32 bits before selection for every split between committed and speculative IDs.
// The same ID can occur in the prompt, committed history and tentative prefix at once.
void window_penalty_bits() {
    const std::uint32_t prompt[] = {4, 2, 4, 0, 1};
    const std::uint32_t reply[] = {2, 2, 4, 1, 4, 3, 5, 2, 5, 0};
    const sv::LogitTransform transform{1.5, 0.37, 1.17, {{1, -0.75}, {4, 0.1}}};
    for (std::size_t split = 0; split <= std::size(reply); ++split) {
        strix::TokenCounts committed;
        strix::TokenPenaltyHistory serial(transform.penalties(), prompt);
        for (std::size_t i = 0; i < split; ++i) {
            ++committed[reply[i]];
            serial.accept(reply[i]);
        }
        std::vector<strix::penalty_detail::Counts> staged;
        for (std::size_t i = split; i <= std::size(reply); ++i) {
            std::array<float, 6> row{-0.0F, 0.1F, 3.125F, -0.7F, -11.2F, 0.33F};
            auto expected = row;
            serial.apply(expected);
            for (const auto& [id, bias] : transform.bias) expected[id] += static_cast<float>(bias);
            sv::apply_logit_transform(row, transform, prompt, committed, staged);
            expect(same_bits(row, expected), "window penalty logits differ bitwise from the serial history");
            if (i == std::size(reply)) break;
            serial.accept(reply[i]);
            const auto found = std::find_if(staged.begin(), staged.end(), [&](auto item) { return item.first == reply[i]; });
            if (found == staged.end()) staged.emplace_back(reply[i], 1U);
            else ++found->second;
        }
    }
}

void transform_selection() {
    const std::vector<std::uint32_t> prompt{0U, 5U};
    sv::LogitTransform transform;
    transform.presence = 0.5;
    transform.frequency = 0.75;
    transform.repetition = 1.25;
    transform.bias = {{3U, 0.5}};
    const auto reference = reference_reply(transform, prompt, 9U);
    expect(std::ranges::count(reference, 2U) < 9, "the transform fixture does not leave the attractor");

    // One row per window, published each time: the serial reference.
    sv::LogitTransformSelection serial(transform, prompt);
    std::vector<std::uint32_t> reply;
    for (std::size_t i = 0; i < reference.size(); ++i) {
        serial.reset();
        reply.push_back(serial.select(kAttractor));
        auto receipt = serial.seal();
        expect(receipt->size() == 1U, "a one-row window sealed another row count");
        receipt->publish();
        const auto selected = serial.selected();
        receipt->publish();
        expect(serial.selected() == selected, "a receipt published twice");
    }
    expect(reply == reference && serial.selected() == reference.size() && !serial.sampled(),
           "the selection differs from the serial transform");

    // Rows of one window see the ids selected before them; a discarded or unpublished window leaves no trace.
    sv::LogitTransformSelection window(transform, prompt);
    window.reset();
    std::vector<std::uint32_t> staged;
    for (int i = 0; i < 3; ++i) staged.push_back(window.select(kAttractor));
    expect(std::ranges::equal(staged, std::span(reference).first(3U)), "window rows ignored the rows before them");
    window.discard();
    expect(window.selected() == 0U && window.reply_counts().empty(), "a discarded window changed the reply state");
    window.reset();
    for (int i = 0; i < 4; ++i) (void)window.select(kAttractor);
    const auto unpublished = window.seal();
    expect(unpublished->size() == 4U && window.selected() == 0U, "sealing published the window");
    window.reset();
    std::vector<std::uint32_t> again;
    for (int i = 0; i < 2; ++i) again.push_back(window.select(kAttractor));
    window.seal()->publish();
    expect(std::ranges::equal(again, std::span(reference).first(2U)) && window.selected() == 2U,
           "an unpublished receipt leaked into the next window");
    window.reset();
    expect(window.select(kAttractor) == reference[2], "published rows were not carried into the next window");

    // A policy refusal is a selection error of this request, never another exception type.
    sv::LogitTransform outside;
    outside.bias = {{60U, 1.0}};
    sv::LogitTransformSelection refused(outside, prompt);
    refused.reset();
    expect(throws<strix::MtpSelectionError>([&] { (void)refused.select(kAttractor); }),
           "a bias outside the row did not fail as a selection error");
    sv::LogitTransformSelection nonfinite(transform, prompt);
    nonfinite.reset();
    std::array<float, 6> large = kAttractor;
    large[4] = std::numeric_limits<float>::infinity();
    expect(throws<strix::MtpSelectionError>([&] { (void)nonfinite.select(large); }),
           "a non-finite transformed row did not fail as a selection error");
    sv::LogitTransform invalid;
    invalid.repetition = 0.0;
    expect(throws<std::invalid_argument>([&] { sv::LogitTransformSelection bad(invalid, prompt); }),
           "an out-of-range transform was constructed");

    const auto done = serial.verdict("stop", false), length = serial.verdict("length", false),
               cancelled = serial.verdict("cancelled", false), failed = serial.verdict("stop", true);
    expect(done.status == "complete" && done.execution == "serial-host" && done.profile_rows == reference.size() &&
               length.status == "incomplete" && length.reason == "max_output_tokens" &&
               cancelled.reason == "cancelled" && failed.status == "failed" && failed.reason == "execution_failure",
           "the terminal verdict of a transform request is wrong");
}

// A sampled attractor: id 2 leads a wide field of equal candidates.
std::array<float, 40> wide_attractor() {
    std::array<float, 40> row;
    row.fill(2.0F);
    row[2] = 4.0F;
    return row;
}

std::vector<std::uint32_t> sampled_reply(const sv::LogitTransform& transform, std::uint64_t seed, std::size_t tokens,
                                         strix::TokenSamplerStats* stats = nullptr) {
    strix::TokenSamplingPolicy policy;
    policy.temperature = 0.25F;  // sharp: the unpenalized attractor wins nearly every draw
    policy.seed = seed;
    auto sampler = std::make_shared<strix::TokenSampler>(policy, strix::TokenSamplerOptions{});
    sv::LogitTransformSelection selection(transform, std::vector<std::uint32_t>{0U, 5U}, sampler);
    expect(selection.sampled(), "a selection with a sampler is not sampled");
    const auto logits = wide_attractor();
    std::vector<std::uint32_t> reply;
    for (std::size_t i = 0; i < tokens; ++i) {
        selection.reset();
        const auto first = selection.select(logits);
        selection.discard();  // a dropped attempt: the same position must draw the same token again
        selection.reset();
        reply.push_back(selection.select(logits));
        expect(reply.back() == first, "a sampled position changed after a discarded attempt");
        selection.seal()->publish();
    }
    if (stats) *stats = sampler->stats();
    return reply;
}

// Publication runs after the backend committed the rows: it must not allocate (an allocation failure there would
// escape the serving owner and leave a window half published), every allocation it needs is staged before commit, and
// an allocation failure while sealing is a refusal of this request that changes nothing (regression: publish()
// inserted into the reply counts and could throw std::bad_alloc after the commit).
void allocation_free_publication() {
    const std::vector<std::uint32_t> prompt{0U, 5U};
    sv::LogitTransform transform;
    transform.presence = 0.5;
    transform.frequency = 0.75;
    transform.repetition = 1.25;
    const auto reference = reference_reply(transform, prompt, 12U);
    expect(std::set<std::uint32_t>(reference.begin(), reference.end()).size() >= 3U,
           "the fixture does not add new tokens to the reply");

    // Windows of several rows: tokens new to the reply and tokens it already holds, with every allocation failing.
    sv::LogitTransformSelection selection(transform, prompt);
    std::size_t done = 0;
    for (const std::size_t rows : {std::size_t{1}, std::size_t{3}, std::size_t{4}, std::size_t{4}}) {
        selection.reset();
        for (std::size_t r = 0; r < rows; ++r)
            expect(selection.select(kAttractor) == reference[done + r], "a window row left the serial reference");
        const auto receipt = selection.seal();
        bool threw = false;
        const auto used = allocations_of([&] {
            try {
                receipt->publish();
            } catch (...) {
                threw = true;
            }
        }, SIZE_MAX, true);
        done += rows;
        expect(!threw && used == 0U, "publishing a sealed window allocated");
        expect(selection.selected() == done, "a published window is not the whole window");
    }
    strix::TokenCounts expected;
    for (std::size_t i = 0; i < done; ++i) ++expected[reference[i]];
    expect(selection.reply_counts() == expected, "the published reply counts differ from the selected tokens");

    // The sampled route counts its statistics in the publication too.
    strix::TokenSamplingPolicy policy;
    policy.temperature = 0.25F;
    policy.seed = 41U;
    auto sampler = std::make_shared<strix::TokenSampler>(policy, strix::TokenSamplerOptions{});
    sv::LogitTransformSelection sampled(transform, prompt, sampler);
    const auto logits = wide_attractor();
    for (int window = 0; window < 6; ++window) {
        sampled.reset();
        for (int r = 0; r < 3; ++r) (void)sampled.select(logits);
        const auto receipt = sampled.seal();
        expect(allocations_of([&] { receipt->publish(); }, SIZE_MAX, true) == 0U, "a sampled publication allocated");
    }
    expect(sampled.selected() == 18U && sampler->stats().plain == 18U, "sampled rows were not published once each");

    // An allocation failure at any point of seal(): a selection refusal of this request, nothing published, and the
    // same window then seals and publishes as if the failure never happened.
    sv::LogitTransformSelection failing(transform, prompt);
    failing.reset();
    (void)failing.select(kAttractor);
    failing.seal()->publish();  // the reply holds one token: the next window has a held token and new ones
    const auto before = failing.reply_counts();
    // The row scratch is warm. Fail the next receipt's allocation during
    // selection, then retry from the same committed history.
    bool stage_refused = false;
    (void)allocations_of([&] {
        stage_refused = throws<strix::MtpSelectionError>([&] { (void)failing.select(kAttractor); });
    }, 0U);
    failing.discard();
    expect(stage_refused && failing.selected() == 1U && failing.reply_counts() == before,
           "failure to stage a receipt changed the reply or escaped the request");
    bool sealed = false;
    std::size_t refusals = 0;
    for (std::size_t fail_at = 0; !sealed && fail_at < 64U; ++fail_at) {
        failing.reset();
        for (std::size_t r = 0; r < 4U; ++r)
            expect(failing.select(kAttractor) == reference[1U + r], "a row after a refused seal left the reference");
        std::unique_ptr<strix::MtpSelectionReceipt> receipt;
        bool refused = false, other = false;
        (void)allocations_of([&] {
            try {
                receipt = failing.seal();
            } catch (const strix::MtpSelectionError&) {
                refused = true;
            } catch (...) {
                other = true;
            }
        }, fail_at);
        expect(!other, "an allocation failure while sealing was not a selection refusal");
        if (refused) {
            ++refusals;
            failing.discard();
            expect(failing.selected() == 1U && failing.reply_counts() == before, "a refused seal changed the reply state");
            continue;
        }
        sealed = receipt != nullptr;
        expect(sealed && receipt->size() == 4U, "a seal without a failure returned no receipt");
        expect(allocations_of([&] { receipt->publish(); }, SIZE_MAX, true) == 0U, "the publication after a refusal allocated");
    }
    expect(sealed && refusals >= 2U, "the allocation failures did not reach the seal");
    expect(failing.selected() == 5U, "the window after the refused seals was not published whole");

    // Superseded and repeated publications must be allocation-free no-ops.
    sv::LogitTransformSelection ordered(transform, prompt);
    ordered.reset();
    (void)ordered.select(kAttractor);
    const auto older = ordered.seal();
    ordered.reset();
    (void)ordered.select(kAttractor);
    const auto newer = ordered.seal();
    expect(allocations_of([&] { older->publish(); }, SIZE_MAX, true) == 0U &&
               ordered.selected() == 0U && ordered.reply_counts().empty(),
           "a stale receipt was published");
    newer->publish();
    expect(allocations_of([&] { newer->publish(); }, SIZE_MAX, true) == 0U &&
               ordered.selected() == 1U && ordered.reply_counts().at(reference.front()) == 1U,
           "the newest receipt must publish exactly once");

    // A neutral request keeps no penalty history: no copy of its prompt, no reply counts.
    const std::vector<std::uint32_t> long_prompt(4096U, 3U);
    std::size_t neutral_allocations = 0, active_allocations = 0;
    {
        std::optional<strix::TokenPenaltyHistory> neutral, active;
        neutral_allocations = allocations_of([&] {
            neutral.emplace(strix::TokenPenalties{}, long_prompt);
            for (std::uint32_t token = 0; token < 16U; ++token) neutral->accept(token);
        });
        active_allocations = allocations_of([&] { active.emplace(strix::TokenPenalties{.repetition = 1.5}, long_prompt); });
        expect(neutral->reply_tokens() == 16U && neutral->reply_counts().empty(), "a neutral history recorded reply counts");
        auto row = kAttractor;
        active->apply(row);
        expect(row[3] == kAttractor[3] / 1.5F, "an active history lost its prompt");
    }
    expect(neutral_allocations == 0U && active_allocations != 0U, "a neutral penalty history copied the prompt");
    // Pure reply penalties consume counts, never the input history. The
    // implementation's empty map cost may vary across standard libraries.
    std::optional<strix::TokenPenaltyHistory> short_history, long_history;
    const strix::TokenPenalties reply_only{.frequency = 0.5};
    const auto empty_cost = allocations_of([&] { short_history.emplace(reply_only, std::span<const std::uint32_t>{}); });
    const auto full_cost = allocations_of([&] { long_history.emplace(reply_only, long_prompt); });
    expect(full_cost == empty_cost, "a reply-only penalty copied the prompt");
    long_history->accept(3U);
    auto penalized = kAttractor;
    long_history->apply(penalized);
    expect(long_history->reply_counts().at(3U) == 1U && penalized[3] == kAttractor[3] - 0.5F,
           "reply-only history lost its accepted token");
}

void warm_selection_allocations() {
    // The full vocabulary is validated even for a tiny support. Neither a flat row nor a
    // repeating ramp should need any ordinary heap allocation on a warmed worker.
    std::vector<float> logits(248320U);
    for (const float top_p : {1.0F, 0.9F}) {
        for (const bool ramp : {false, true}) {
            for (std::size_t i = 0; i < logits.size(); ++i)
                logits[i] = ramp ? -static_cast<float>(i % 101U) : 0.0F;
            const strix::TokenSamplingPolicy p{1.0F, 40U, top_p, 0.0F, 17U};
            strix::TokenSampler sampler(p, {.acceptance = strix::SampledAcceptance::coupled});
            (void)sampler.decide_uncounted(logits, 1, nullptr);
            std::uint32_t token = UINT32_MAX;
            const auto allocations = allocations_of([&] { token = sampler.decide_uncounted(logits, 2, nullptr).token; });
            expect(!allocations && token < 40U * (ramp ? 101U : 1U), "warmed top-k allocates or loses an ID tie");
        }
    }

    sv::LogitTransform t;
    t.repetition = 1.2;
    t.presence = 0.1;
    t.frequency = 0.2;
    sv::LogitTransformSelection selection(t, std::vector<std::uint32_t>(32768U, 0U));
    std::array<float, 256> row{};
    for (std::size_t i = 0; i < row.size(); ++i) {
        row[i] = 100.0F;
        (void)selection.select(row);
        row[i] = 0.0F;
    }
    selection.seal()->publish();
    const auto window = [&] {
        selection.reset();
        for (unsigned i = 0; i < 4U; ++i) (void)selection.select(row);
        selection.discard();
    };
    window();
    const auto allocations = allocations_of(window);
    expect(!allocations && selection.reply_counts().size() == 256U && selection.selected() == 256U,
           "staged selection copied the reply map, allocated a bitmap or leaked uncommitted IDs");
}

void sampled_transform_selection() {
    constexpr std::size_t tokens = 64;
    sv::LogitTransform inactive;
    inactive.bias = {{0U, 0.0}};  // a transform with no effect on the logits
    strix::TokenSamplerStats stats;
    const auto plain = sampled_reply(inactive, 41U, tokens, &stats);
    expect(stats.plain == tokens && stats.drafts == 0U, "published sampled rows were not counted once each");

    // The same draws as the sampler alone at the same absolute positions (prompt 2 ids + reply index).
    strix::TokenSamplingPolicy policy;
    policy.temperature = 0.25F;
    policy.seed = 41U;
    strix::TokenSampler alone(policy, strix::TokenSamplerOptions{});
    std::vector<std::uint32_t> direct;
    const auto logits = wide_attractor();
    for (std::size_t i = 0; i < tokens; ++i) direct.push_back(alone.decide(logits, 2U + i, nullptr).token);
    expect(plain == direct, "a neutral transform changed the sampled tokens");
    const auto attractor = static_cast<std::size_t>(std::ranges::count(plain, 2U));
    expect(attractor > tokens * 9U / 10U, "the sampled fixture is not a repetition attractor");

    for (const auto& penalties : {strix::TokenPenalties{.presence = 1.5}, strix::TokenPenalties{.frequency = 0.5},
                                  strix::TokenPenalties{.repetition = 1.8}}) {
        sv::LogitTransform transform;
        transform.presence = penalties.presence;
        transform.frequency = penalties.frequency;
        transform.repetition = penalties.repetition;
        const auto reply = sampled_reply(transform, 41U, tokens);
        const auto repeated = static_cast<std::size_t>(std::ranges::count(reply, 2U));
        expect(repeated < attractor && repeated <= tokens * 3U / 4U, "a penalty did not break the sampled attractor");
        expect(reply == sampled_reply(transform, 41U, tokens), "a penalized sampled reply is not reproducible");
        expect(reply != sampled_reply(transform, 42U, tokens), "the seed does not reach a penalized sampled reply");
    }
}

struct Vocabulary {
    std::vector<std::string_view> pieces;
    std::uint32_t eos = 0;
    [[nodiscard]] std::uint32_t vocab_size() const { return static_cast<std::uint32_t>(pieces.size()); }
    [[nodiscard]] std::uint32_t eos_token() const { return eos; }
    [[nodiscard]] std::uint32_t find(std::string_view text) const {
        const auto at = std::ranges::find(pieces, text);
        return at == pieces.end() ? UINT32_MAX : static_cast<std::uint32_t>(at - pieces.begin());
    }
};

void stop_tokens() {
    // A ChatML pack whose tokenizer EOS is <|endoftext|>: the turn end <|im_end|> must stop too.
    const Vocabulary chatml{{"a", "<|endoftext|>", "b", "<|im_end|>", "<think>", "</think>"}, 1U};
    expect(sv::chatml_stop_tokens(chatml) == std::vector<std::uint32_t>{1U, 3U}, "both ChatML turn ends must stop");
    const std::array<std::uint32_t, 2> extra{5U, 1U};
    expect(sv::chatml_stop_tokens(chatml, extra) == std::vector<std::uint32_t>{1U, 3U, 5U}, "extra stops are merged sorted");
    const std::array<std::uint32_t, 1> outside{6U};
    expect(throws<std::invalid_argument>([&] { (void)sv::chatml_stop_tokens(chatml, outside); }),
           "an extra stop outside the vocabulary was accepted");
    // A vocabulary without the markers keeps its own EOS alone; one without a usable EOS has no stop.
    const Vocabulary plain{{"a", "b", "c"}, 2U};
    expect(sv::chatml_stop_tokens(plain) == std::vector<std::uint32_t>{2U}, "a plain vocabulary stops on its EOS");
    const Vocabulary none{{"a", "b"}, UINT32_MAX};
    expect(sv::chatml_stop_tokens(none).empty(), "an absent EOS became a stop token");

    for (const auto first : {true, false}) {
        sv::StopTokenCli options;
        unsigned loads = 0;
        const auto discover = [&] { ++loads; return sv::chatml_stop_tokens(chatml); };
        const auto eos = [&] { options.read("--stop-on-eos", [] { return ""; }); };
        expect(options.resolve(discover).empty() && !loads, "omitted stop flags read the pack");
        if (first) eos();
        options.read("--stop-token", [] { return "4,2"; });
        options.read("--stop-token", [] { return "2"; });
        if (!first) eos();
        expect(options.resolve(discover) == std::vector<std::uint32_t>{2, 4} && !loads,
               "explicit IDs must replace tokenizer stops in either order");
    }

    std::vector<std::uint32_t> stops;
    sv::read_stop_token_list("248046", "--stop-token", stops);
    sv::read_stop_token_list("248044,248046,7", "--stop-token", stops);
    expect(stops == std::vector<std::uint32_t>{7U, 248044U, 248046U}, "repeated and comma lists must form one sorted set");
    expect(sv::is_stop_token(stops, 248044U) && sv::is_stop_token(stops, 248046U) && !sv::is_stop_token(stops, 248045U) &&
               !sv::is_stop_token({}, 0U),
           "stop membership is wrong");
    for (const auto* bad : {"", ",", "1,", ",1", "1,,2", "x", "1 ,2", "-1", "4294967296", "1;2"}) {
        std::vector<std::uint32_t> untouched;
        std::string message;
        try {
            sv::read_stop_token_list(bad, "--stop-token", untouched);
        } catch (const std::invalid_argument& error) {
            message = error.what();
        }
        expect(message == "--stop-token expects ID or ID,ID,...", "a malformed stop list was accepted");
    }
}

void thinking_rows() {
    namespace core = strix::core;
    const Vocabulary vocabulary{{"a", "<think>", "b", "</think>"}, 0U};
    const auto lookup = [&](std::string_view text) { return vocabulary.find(text); };
    const auto rows = core::thinking_rows_from_vocabulary(lookup, vocabulary.vocab_size());
    expect(rows.enabled() && rows.open == 1U && rows.close == 3U && !rows.inside, "the thinking markers were not found");
    rows.validate(vocabulary.vocab_size());
    // Markers outside the model's vocabulary, one marker alone or one id for both: no thinking rows.
    expect(!core::thinking_rows_from_vocabulary(lookup, 3U).enabled(), "a marker outside the vocabulary was bound");
    const Vocabulary open_only{{"a", "<think>"}, 0U};
    expect(!core::thinking_rows_from_vocabulary([&](std::string_view text) { return open_only.find(text); }, 2U).enabled(),
           "one marker alone enabled thinking rows");
    expect(!core::thinking_rows_from_vocabulary([](std::string_view) { return 1U; }, 4U).enabled(),
           "one id for both markers enabled thinking rows");

    // commit() counts the rows inside the block and advances the state; the opening row counts, the closing one not.
    auto state = rows;
    const std::array<std::uint32_t, 5> first{0U, 1U, 2U, 2U, 3U};
    expect(state.commit(first.data(), first.size()) == 3U && !state.inside, "committed thinking rows are miscounted");
    const std::array<std::uint32_t, 2> reopened{1U, 0U};
    expect(state.commit(reopened.data(), reopened.size()) == 2U && state.inside, "the committed state did not advance");
    expect(state.commit(reopened.data(), 0U) == 0U && state.inside, "an empty window changed the state");

    // The account of a request: prompt rows, then every generated id that was fed back (all but the last).
    const std::array<std::uint32_t, 3> open_prompt{0U, 2U, 1U};          // ends inside the block
    const std::array<std::uint32_t, 4> closed_prompt{0U, 1U, 2U, 3U};    // the template closed the block
    const std::array<std::uint32_t, 4> reply{2U, 2U, 3U, 0U};            // two thinking rows, then the close
    auto account = core::account_thinking_rows(rows, open_prompt, reply);
    expect(account.prompt == 1U && account.generated == 2U && account.inside_after_prompt, "open-prompt account");
    account = core::account_thinking_rows(rows, closed_prompt, reply);
    expect(account.prompt == 2U && account.generated == 0U && !account.inside_after_prompt,
           "a prompt that closes its thinking block must report zero generated thinking rows");
    const std::array<std::uint32_t, 2> closes_at_once{3U, 0U};
    account = core::account_thinking_rows(rows, open_prompt, closes_at_once);
    expect(account.generated == 0U && account.inside_after_prompt, "a reply that closes at once has no thinking row");
    const std::array<std::uint32_t, 4> reopens{0U, 1U, 2U, 2U};  // the reply opens a block itself
    account = core::account_thinking_rows(rows, closed_prompt, reopens);
    expect(account.generated == 2U, "a block opened by the reply was not counted");
    account = core::account_thinking_rows(rows, open_prompt, {});
    expect(account.prompt == 1U && account.generated == 0U, "an empty reply has no generated rows");
    // No token is not a one-token reply: both feed nothing back, the emitted count tells them apart.
    expect(account.emitted == 0U && account.fed == 0U, "an empty reply reported an emitted token");
    account = core::account_thinking_rows(rows, open_prompt, std::span(reply).first(1U));
    expect(account.emitted == 1U && account.fed == 0U && account.generated == 0U, "a one-token reply is miscounted");
    account = core::account_thinking_rows(rows, open_prompt, reply);
    expect(account.emitted == reply.size() && account.fed == reply.size() - 1U, "the emitted count is not the reply's");
    // A request cancelled inside its prompt: the caller passes the rows that ran, later thinking rows are not counted.
    const std::array<std::uint32_t, 6> long_prompt{0U, 2U, 1U, 2U, 2U, 3U};
    account = core::account_thinking_rows(rows, std::span(long_prompt).first(2U), {});
    expect(account.prompt == 0U && !account.inside_after_prompt, "unexecuted prompt rows were counted");
    account = core::account_thinking_rows(rows, long_prompt, {});
    expect(account.prompt == 3U, "the whole prompt's thinking rows are miscounted");
    auto carried = rows;
    carried.inside = true;  // the account starts from a fresh request whatever the caller's state
    expect(core::account_thinking_rows(carried, std::span(closed_prompt).first(1U), {}).prompt == 0U, "the account kept caller state");
    account = core::account_thinking_rows(core::ThinkingRows{}, open_prompt, reply);
    expect(account.prompt == 0U && account.generated == 0U && !account.inside_after_prompt,
           "disabled thinking rows were counted");
}

// Two ranks of a split prefill: the head rank selects the first reply token from its penalized row, the other rank
// receives that token over the link. Selecting does not record (apply is const); each rank records the token once,
// after the hand-off, so both histories penalize the following rows identically (regression: only the selecting
// rank recorded it, and the ranks' later selections could differ).
void split_rank_history() {
    const std::vector<std::uint32_t> prompt{0U, 5U};
    const strix::TokenPenalties penalties{.presence = 1.5, .frequency = 0.75, .repetition = 1.25};
    strix::TokenPenaltyHistory head(penalties, prompt), follower(penalties, prompt);

    auto head_row = kAttractor;
    head.apply(head_row);
    const auto first = first_max(head_row);
    expect(head.reply_tokens() == 0U && head.reply_counts().empty(), "selecting a row recorded a reply token");
    head.accept(first);      // the rank that selected it
    follower.accept(first);  // the rank that received it
    expect(head.reply_tokens() == 1U && follower.reply_tokens() == 1U, "the first reply token was not recorded once per rank");

    std::vector<std::uint32_t> head_reply{first}, follower_reply{first};
    for (std::size_t step = 0; step < 8U; ++step) {
        auto a = kAttractor, b = kAttractor;
        head.apply(a);
        follower.apply(b);
        expect(same_bits(a, b), "the ranks penalized the same row differently");
        head_reply.push_back(first_max(a));
        follower_reply.push_back(first_max(b));
        head.accept(head_reply.back());
        follower.accept(follower_reply.back());
    }
    expect(head_reply == follower_reply, "the ranks selected different replies");
    expect(head.reply_counts() == follower.reply_counts(), "the ranks hold different reply counts");

    // The defect itself: a rank that never recorded the first token penalizes the next row differently.
    strix::TokenPenaltyHistory recorded(penalties, prompt), forgot(penalties, prompt);
    recorded.accept(2U);
    auto with = kAttractor, without = kAttractor;
    recorded.apply(with);
    forgot.apply(without);
    expect(!same_bits(with, without) && first_max(with) != first_max(without),
           "the fixture does not tell a recorded first token from a missing one");
}

// A media prompt holds virtual ids (bit 31) for its embedding rows. The transform's prompt history is the same
// prompt with each virtual id replaced by the real token of its span (session::real_token_ids): every index is
// still the absolute position, and no id indexes outside the logits row (regression: the virtual ids reached the
// repetition penalty and the request failed).
void multimodal_prompt_history() {
    namespace ss = strix::session;
    ss::EmbedInterner interner;
    ss::EmbedRows rows;
    rows.digest[0] = 7U;
    rows.rows = 3U;
    rows.width = 2U;
    rows.real_token_id = 4U;  // the vocabulary token an image row stands for
    rows.data.assign(6U, 0x3f80U);
    const auto lease = interner.intern(std::move(rows));
    std::vector<std::uint32_t> prompt{0U, 5U};
    for (const auto id : lease.ids()) prompt.push_back(id);
    prompt.push_back(1U);
    expect(ss::count_embed_ids(prompt) == 3U, "the fixture prompt holds no virtual ids");
    const ss::EmbedTable table({lease});

    const auto history = ss::real_token_ids(prompt, &table);
    expect(history.size() == prompt.size(), "the resolved history lost prompt positions");
    expect(history == std::vector<std::uint32_t>{0U, 5U, 4U, 4U, 4U, 1U}, "virtual ids were not resolved to their real token");
    expect(ss::real_token_ids(std::vector<std::uint32_t>{0U, 5U}, nullptr) == std::vector<std::uint32_t>{0U, 5U},
           "a text prompt was changed");
    expect(throws<std::invalid_argument>([&] { (void)ss::real_token_ids(prompt, nullptr); }),
           "a virtual id without a table was resolved");
    // A known handle with a row past its rows is outside the table too (regression: it resolved to the real token).
    auto past = prompt;
    const auto first_row = lease.ids().front();
    const auto span_rows = lease.rows().rows;
    past[2] = first_row + span_rows;
    expect(ss::is_embed_id(past[2]) && ss::embed_handle(past[2]) == ss::embed_handle(first_row) &&
               ss::embed_row(past[2]) == span_rows,
           "the fixture id is not one row past the handle's rows");
    expect(throws<std::invalid_argument>([&] { (void)ss::real_token_ids(past, &table); }),
           "a row past the rows of a known handle was resolved");
    past[2] = first_row + span_rows - 1U;
    expect(ss::real_token_ids(past, &table) == history, "the last row of a handle was refused");

    sv::LogitTransform transform;
    transform.repetition = 2.0;
    // Greedy: the request runs, and the repetition penalty covers the real token of the image rows (id 4) and the
    // text ids (0, 1, 5), never an out-of-row index.
    sv::LogitTransformSelection resolved(transform, history);
    resolved.reset();
    std::array<float, 6> expected = kAttractor;
    strix::apply_token_penalties(expected, transform.penalties(), history, {});
    expect(expected[4] == kAttractor[4] * 2.0F && expected[2] == kAttractor[2] && expected[3] == kAttractor[3],
           "the repetition penalty did not follow the resolved history");
    expect(resolved.select(kAttractor) == first_max(expected), "a media prompt's penalized row selected another token");

    // The unresolved prompt is still a request refusal of the selection, never an out-of-row write.
    sv::LogitTransformSelection raw(transform, prompt);
    raw.reset();
    expect(throws<strix::MtpSelectionError>([&] { (void)raw.select(kAttractor); }),
           "virtual ids in the penalty history were not refused");

    // Sampled: the draw is at the absolute position of the expanded prompt (text ids + embedding rows).
    strix::TokenSamplingPolicy policy;
    policy.temperature = 0.25F;
    policy.seed = 41U;
    const auto logits = wide_attractor();
    sv::LogitTransform neutral;
    neutral.bias = {{0U, 0.0}};
    sv::LogitTransformSelection sampled(neutral, history,
                                        std::make_shared<strix::TokenSampler>(policy, strix::TokenSamplerOptions{}));
    strix::TokenSampler alone(policy, strix::TokenSamplerOptions{});
    for (std::size_t i = 0; i < 16U; ++i) {
        sampled.reset();
        const auto token = sampled.select(logits);
        sampled.seal()->publish();
        expect(token == alone.decide(logits, prompt.size() + i, nullptr).token,
               "a media prompt moved the sampling position off the expanded prompt");
    }
}

// A token id read from metadata is validated at its stored width: an oversized id is refused, never narrowed onto
// a real token (regression: --stop-on-eos accepted a wrapped EOS id).
void gguf_stops_without_encoder() {
    const auto path = std::filesystem::temp_directory_path() /
        ("strix-stop-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()) + ".gguf");
    struct Cleanup {
        std::filesystem::path file;
        ~Cleanup() { std::error_code ec; std::filesystem::remove(file, ec); }
    } cleanup{path};
    // Minimal GGUF v3 header, optionally with a string vocabulary but no merges or token types.
    const auto write = [&](std::uint64_t eos, bool markers) {
        std::ofstream file(path, std::ios::binary);
        file.exceptions(std::ios::failbit | std::ios::badbit);
        const auto scalar = [&](auto value) { file.write(reinterpret_cast<const char*>(&value), sizeof(value)); };
        const auto string = [&](std::string_view text) {
            scalar(static_cast<std::uint64_t>(text.size()));
            file.write(text.data(), static_cast<std::streamsize>(text.size()));
        };
        file.write("GGUF", 4);
        scalar(std::uint32_t{3});
        scalar(std::uint64_t{0});
        scalar(std::uint64_t{markers ? 3U : 1U});
        string("tokenizer.ggml.eos_token_id");
        scalar(std::uint32_t{10});
        scalar(eos);
        if (markers) {
            string("tokenizer.ggml.pre");
            scalar(std::uint32_t{8});
            string("unknown-pre");
            string("tokenizer.ggml.tokens");
            scalar(std::uint32_t{9});
            scalar(std::uint32_t{8});
            scalar(std::uint64_t{3});
            string("<|im_end|>");
            string("other");
            string("<|endoftext|>");
        }
    };
    sv::StopTokenCli options;
    bool consumed = false;
    const auto next = [&] { consumed = true; return "1"; };
    expect(!options.read("--unrelated", next) && options.read("--stop-on-eos", next) && !consumed,
           "the EOS switch must leave the following argument untouched");
    const auto stops = [&] {
        return options.resolve([&] { return sv::gguf_chatml_stop_tokens(path.string(), 2U); });
    };
    write(1U, false);
    expect(stops() == std::vector<std::uint32_t>{1U}, "a token-ID-only GGUF lost its EOS");
    write(1U, true);
    expect(stops() == std::vector<std::uint32_t>{0U, 1U}, "optional markers must respect the engine vocabulary");
    write(2U, true);
    expect(throws<std::invalid_argument>(stops), "a GGUF EOS outside the engine vocabulary was accepted");
    write((std::uint64_t{1} << 32U) + 1U, false);
    expect(throws<std::runtime_error>(stops), "a GGUF EOS wrapped onto a valid ID");
}

void metadata_token_ids() {
    expect(sv::metadata_token_id(248044U, 4U, false) == 248044U && sv::metadata_token_id(7U, 1U, false) == 7U &&
               sv::metadata_token_id(248044U, 8U, false) == 248044U && sv::metadata_token_id(2U, 4U, true) == 2U,
           "a valid token id changed");
    // 2^32 + 5 would narrow to token 5.
    expect(throws<std::out_of_range>([] { (void)sv::metadata_token_id((std::uint64_t{1} << 32U) + 5U, 8U, false); }) &&
               throws<std::out_of_range>([] { (void)sv::metadata_token_id((std::uint64_t{1} << 32U) + 5U, 8U, true); }) &&
               throws<std::out_of_range>([] { (void)sv::metadata_token_id(std::uint64_t{1} << 40U, 8U, false); }),
           "an oversized token id was narrowed");
    // A negative signed id is "no token", at every width; it is never a vocabulary id.
    expect(sv::metadata_token_id(0xFFFFFFFFU, 4U, true) == UINT32_MAX && sv::metadata_token_id(0xFFU, 1U, true) == UINT32_MAX &&
               sv::metadata_token_id(~std::uint64_t{0}, 8U, true) == UINT32_MAX &&
               sv::metadata_token_id(0x8000U, 2U, true) == UINT32_MAX,
           "a negative token id became a token");
    expect(sv::metadata_token_id(0xFFU, 1U, false) == 255U && sv::metadata_token_id(0x8000U, 2U, false) == 0x8000U,
           "an unsigned id was read as negative");
    expect(throws<std::out_of_range>([] { (void)sv::metadata_token_id(1U, 0U, false); }) &&
               throws<std::out_of_range>([] { (void)sv::metadata_token_id(1U, 9U, false); }),
           "an impossible metadata width was accepted");
    // An absent or negative EOS never becomes a stop token of the shared set.
    const Vocabulary none{{"a", "b"}, sv::metadata_token_id(0xFFFFFFFFU, 4U, true)};
    expect(sv::chatml_stop_tokens(none).empty(), "a negative EOS became a stop token");
}

}  // namespace

int main() {
    split_rank_history();
    multimodal_prompt_history();
    metadata_token_ids();
    gguf_stops_without_encoder();
    neutral_penalties_keep_the_bits();
    penalty_arithmetic();
    window_penalty_bits();
    penalties_break_the_greedy_attractor();
    sampling_cli_flags();
    indexed_penalties();
    serial_selection();
    transform_selection();
    allocation_free_publication();
    sampled_transform_selection();
    warm_selection_allocations();
    stop_tokens();
    thinking_rows();
    if (failures != 0) {
        std::cerr << failures << " token penalty test failure(s)\n";
        return 1;
    }
    std::cout << "token penalty tests passed\n";
    return 0;
}
