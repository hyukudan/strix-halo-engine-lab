#include "inkling2/inkling2_mini_serve_preset.hpp"
#include "inkling2/inkling2_mini_drafters.hpp"
#include "inkling2/inkling2_mini_resident_route.hpp"
#include "inkling2/inkling2_mini_schedule.hpp"
#include "inkling2/inkling2_mini_serve.hpp"
#include "inkling2/inkling2_mini_state.hpp"
#include "inkling2/inkling2_mini_weight_options.hpp"
#include "inkling2_mini_cli.hpp"
#include "strix/model_data/inkling2_mini.hpp"
#include "strix/session/prompt_windows.hpp"
#include "strix/serve/conversation_keep.hpp"
#include "strix/serve/fixed_kv_cohort.hpp"
#include "strix/serve/http_client.hpp"
#include "strix/serve/replica_router.hpp"
#include "strix/serve/resident_dense_policy.hpp"
#include "strix/serve/speculation_grant.hpp"
#include "strix/env_flags.hpp"
#include "strix/levers.hpp"

#include <algorithm>
#include <array>
#include <cstring>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <functional>
#include <future>
#include <initializer_list>
#include <iostream>
#include <map>
#include <optional>
#include <sstream>
#include <thread>
#include <utility>
#include <vector>

namespace {
namespace sv = strix::serve;
namespace mini = strix::inkling2;

// Letter tokens a.. plus the reply-grammar markers the served chat parser resolves from the tokenizer (appended, so the
// letters keep their ids); the stop token is the model's, outside this small vocabulary.
std::shared_ptr<const sv::BpeTokenizer> letter_tokenizer(std::size_t letters) {
    std::vector<std::string> tokens;
    for (std::size_t i = 0; i < letters; ++i) tokens.push_back(std::string(1, static_cast<char>('a' + i)));
    std::vector<std::int32_t> types(tokens.size(), 1);
    for (const char* marker : {"<|message_model|>", "<|content_thinking|>", "<|content_text|>",
                               "<|content_invoke_tool_json|>", "<|end_message|>", "<|content_model_end_sampling|>"}) {
        tokens.emplace_back(marker);
        types.push_back(3);
    }
    return sv::BpeTokenizer::from_parts(std::move(tokens), std::move(types), {}, "o200k");
}

// A TURBO resolution on HIP (CLI parse or served run) binds turbo-wide as its tier default (Preset::tier_default) and
// exports its members to the process once, as a real process does. This test resolves many tiers and backends in one
// process, so each such call restores the members' previous values when it returns.
class PresetEnvRestore {
public:
    PresetEnvRestore() {
        for (const auto& member : mini::mini_serve_preset::kTurboWideMembers) keep(member.env);
        for (const auto& member : mini::mini_serve_preset::kTurboWidePlainMembers) keep(member.env);
        for (const auto& member : mini::mini_serve_preset::kFastWideMembers) keep(member.env);
        for (const auto& member : mini::kMiniServeTurboPipelineMembers) keep(member.env);
    }
    PresetEnvRestore(const PresetEnvRestore&) = delete;
    PresetEnvRestore& operator=(const PresetEnvRestore&) = delete;
    ~PresetEnvRestore() {
        for (const auto& [name, value] : saved_) {
#ifdef _WIN32
            (void)_putenv_s(name.c_str(), value ? value->c_str() : "");
#else
            (void)(value ? setenv(name.c_str(), value->c_str(), 1) : unsetenv(name.c_str()));
#endif
        }
    }

private:
    void keep(std::string_view env) {
        const std::string name(env);
        const char* value = strix::envcfg::lookup_unrecorded(name.c_str());
        saved_.emplace_back(name, value ? std::optional<std::string>(value) : std::nullopt);
    }
    std::vector<std::pair<std::string, std::optional<std::string>>> saved_;
};

template <class... Args>
int isolated_run(Args&&... args) {
    const PresetEnvRestore restore;
    return sv::run(std::forward<Args>(args)...);
}

// Served decode form: HIP packs only with the admitted lever; CUDA runs the command line's packed form at every width.
static_assert(strix::inkling2::mini_packed_decode_for_slots(true, strix::inkling2::kMiniExpertBatchDecodeMinSlots - 1U));
static_assert(!strix::inkling2::mini_packed_decode_for_slots(true, strix::inkling2::kMiniExpertBatchDecodeMinSlots));
static_assert(!strix::inkling2::mini_packed_decode_for_slots(false, 1U));

static_assert(strix::inkling2::mini_served_packed_decode(true, true) &&
              !strix::inkling2::mini_served_packed_decode(true, false) &&
              strix::inkling2::mini_served_packed_decode(false, false) &&
              !strix::inkling2::mini_served_packed_decode(false, false, false, true) &&
              strix::inkling2::mini_served_packed_decode(false, false, true, false));

void require(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

class FixtureDecoder {
public:
    explicit FixtureDecoder(bool final_logits = true) : final_logits_(final_logits) {}
    void allocate_slots(unsigned slots) { frontiers_.resize(slots); }
    void prefill_slot(std::uint32_t lane, std::span<const std::uint32_t> tokens, bool first) {
        if (first) {
            if (frontiers_.at(lane) != 0U) ++reused;
            frontiers_.at(lane) = 0;
            ++started;
        }
        frontiers_.at(lane) += tokens.size();
    }
    void decode_slots(std::span<const std::uint32_t> slots, std::span<const std::uint32_t> tokens,
                      std::span<std::uint32_t> top) {
        require(slots.size() == tokens.size() && top.size() == tokens.size(), "group geometry");
        peak = std::max(peak, slots.size());
        last_.clear();
        for (std::size_t i = 0; i < slots.size(); ++i) {
            require(frontiers_.at(slots[i]) != 0, "invalid live row");
            last_.emplace_back(tokens[i], frontiers_[slots[i]]);
            ++frontiers_[slots[i]];
            top[i] = (tokens[i] + 1U) % 2U;
        }
    }

    // Final scores of the last decode_slots() call. A row depends only on its fed token and its own frontier.
    static constexpr std::uint32_t kWidth = 8U;
    bool final_logits_supported() const { return final_logits_; }
    std::uint32_t logit_width() const { return kWidth; }
    void read_slot_logits(std::uint32_t row, std::span<float> output) {
        require(row < last_.size() && output.size() == kWidth, "final logits row geometry");
        ++reads;
        const auto [token, frontier] = last_[row];
        for (std::uint32_t v = 0; v < kWidth; ++v)
            output[v] = static_cast<float>((token * 5U + static_cast<std::uint32_t>(frontier) * 3U + v * 7U) % 11U) / 4.0F;
    }

    std::size_t peak = 0;
    unsigned started = 0, reused = 0, reads = 0;
private:
    bool final_logits_;
    std::vector<std::size_t> frontiers_;
    std::vector<std::pair<std::uint32_t, std::size_t>> last_;
};

using FixtureCohort = sv::FixedKvCohort<FixtureDecoder>;

using PrefillPasses = std::vector<std::pair<std::size_t, bool>>;  // rows, projects the head

class PrefillPlanDecoder : public FixtureDecoder {
public:
    PrefillPlanDecoder(unsigned chunk, unsigned tail, PrefillPasses& passes)
        : chunk_(chunk), tail_(tail), passes_(passes) {}

    [[nodiscard]] bool prefill_emits_first() const { return true; }
    [[nodiscard]] unsigned prefill_tail_rows() const { return tail_; }
    [[nodiscard]] sv::PromptPieceRule prefill_piece_rule() const {
        return mini::mini_prefill_piece_rule(true, true);
    }
    [[nodiscard]] std::uint64_t prefill_call_chunk_rows(std::uint64_t rows) const {
        return mini::mini_call_first_chunk(rows, chunk_, call_tail(rows));
    }

    unsigned prefill_slot_first(unsigned slot, std::span<const unsigned> ids, bool first) {
        return prefill_slot_piece(slot, ids, first, true);
    }
    unsigned prefill_slot_piece(unsigned slot, std::span<const unsigned> ids, bool first, bool final) {
        strix::session::prompt_windows::append_chunks(ids, chunk_, [&](auto chunk, bool last) {
            passes_.emplace_back(chunk.size(), last && final);
        }, call_tail(ids.size()));
        prefill_slot(slot, ids, first);
        return 1U;
    }

private:
    [[nodiscard]] unsigned call_tail(std::uint64_t rows) const {
        return mini::mini_call_tail_rows(rows, chunk_, tail_, [](unsigned) { return true; });
    }
    const unsigned chunk_, tail_;
    PrefillPasses& passes_;
};

void set_env(const char* name, const char* value);

// The served prompt group policy: on by default for whole prompts of up to one chunk, the group at most eight chunks of
// rows (one pass per chunk), the shared switch turns it off, the shared limits tighten it.
void prompt_group_policy() {
    const auto env = [](std::map<std::string, std::string> values) {
        return [values = std::move(values)](const char* name) {
            const auto it = values.find(name);
            return it == values.end() ? std::string() : it->second;
        };
    };
    const auto on = mini::mini_serve_prompt_group(8192U, env({}));
    require(on.groups() && on.short_rows == 8193U && on.max_rows == mini::kMiniGroupPasses * 8192U &&
                on.max_members == 8U && !on.explicit_mode,
            "prompt group: on by default, whole prompts of up to one chunk, one chunk of rows per sub-pass");
    require(!mini::mini_serve_prompt_group(8192U, env({{"STRIX_SERVE_PREFILL_GROUP", "0"}})).groups(),
            "prompt group: STRIX_SERVE_PREFILL_GROUP=0 serves every prompt alone");
    const auto tight = mini::mini_serve_prompt_group(
        2048U, env({{"STRIX_SERVE_PREFILL_GROUP_ROWS", "3000"}, {"STRIX_SERVE_PREFILL_GROUP_MEMBERS", "4"}}));
    require(tight.max_rows == 3000U && tight.max_members == 4U && tight.short_rows == 2049U,
            "prompt group: the shared limits tighten it");
    const auto sliced = mini::mini_serve_prompt_group(4096U, env({}), 32U);
    require(sliced.max_members == 32U && sliced.max_rows == 32U * 4096U && sliced.short_rows == 4097U,
            "sliced prefill admits the resident burst within the physical pass budget");
    const auto sliced_tight = mini::mini_serve_prompt_group(
        4096U, env({{"STRIX_SERVE_PREFILL_GROUP_MEMBERS", "4"}}), 32U);
    require(sliced_tight.max_members == 4U && sliced_tight.max_rows == 4U * 4096U,
            "the group member limit also bounds the sliced row offer");
    const auto short_limit = mini::mini_serve_prompt_group(
        4096U, env({{"STRIX_SERVE_PREFILL_GROUP_SHORT_ROWS", "65"}}), 32U);
    require(short_limit.short_rows == 65U && short_limit.max_rows == 32U * 4096U,
            "sliced prefill honors the exclusive short-row override");
    const auto rule = mini::mini_prefill_piece_rule(true, true);
    require(mini::mini_serve_scheduling(8192U, rule).prompt_group.short_rows == 8193U,
            "prompt group: the served scheduling carries it");

    constexpr const char* control = "STRIX_SERVE_PROMPT_PIECES";
    const char* previous = strix::envcfg::lookup_unrecorded(control);
    const auto saved = previous ? std::optional<std::string>(previous) : std::nullopt;
    set_env(control, "1");
    const auto automatic = mini::mini_serve_scheduling(8192U, rule);
    const auto explicit_rows = mini::mini_serve_scheduling(8192U, rule, sv::kMixedServiceShortPieces, 0U, 1024U);
    const auto no_automatic = mini::mini_serve_scheduling(1024U, rule, sv::kMixedServiceLongPieces);
    const auto explicit_only = mini::mini_serve_scheduling(1024U, rule, sv::kMixedServiceLongPieces, 0U, 512U);
    bool invalid = false;
    try {
        (void)mini::mini_serve_scheduling(8192U, rule, sv::kMixedServiceShortPieces, 0U, 8192U);
    } catch (const std::invalid_argument&) {
        invalid = true;
    }
    set_env(control, "0");
    const auto off = mini::mini_serve_scheduling(8192U, rule);
    const auto explicit_off = mini::mini_serve_scheduling(8192U, rule, sv::kMixedServiceShortPieces, 0U, 1024U);
    set_env(control, saved ? saved->c_str() : nullptr);
    require(automatic.prompt_slice_decoding == 128U && explicit_rows.prompt_slice_decoding == 1024U &&
                automatic.prompt_share == explicit_rows.prompt_share && invalid,
            "prompt pieces: an enabled explicit size preserves the shared validation and share");
    require(no_automatic.prompt_slice_decoding == 0U && explicit_only.prompt_slice_decoding == 512U &&
                no_automatic.prompt_share == explicit_only.prompt_share,
            "prompt pieces: an explicit size without an automatic candidate preserves the fallback share");
    require(off.prompt_slice_decoding == 0U && explicit_off.prompt_slice_decoding == 0U &&
                explicit_off.prompt_slice == 8192U,
            "prompt pieces: the shared off switch keeps whole chunks even with an explicit size");
}

void admission() {
    require(mini::mini_served_prompt_emits_first(false, false, true),
            "a calibrated decode image serves prompts emits-first on the default served route");
    require(!mini::mini_served_prompt_emits_first(false, false, false),
            "without a calibrated image, a W4A4 class or the route lever the held-back route stays");
    // Decode-only pack: needs emits-first; full-image pack and unadmitted load: no promise (must not abort startup).
    require(!mini::mini_decode_only_pack_route_ok(true, true, false), "decode-only pack on the held-back route");
    require(mini::mini_decode_only_pack_route_ok(true, true, true), "decode-only pack emits first");
    require(mini::mini_decode_only_pack_route_ok(true, false, false), "full-image pack on the default served route");
    require(mini::mini_decode_only_pack_route_ok(false, false, false), "no admitted pack");
    require(sv::fixed_kv_slots(99, 100, 3) == 0, "KV budget too small");
    require(sv::fixed_kv_slots(400, 100, 3) == 3, "row budget cap");
    require(sv::fixed_kv_slots(400, 100, 3, 1) == 1, "explicit slot cap");
    require(sv::resident_kv_slots(300, 1000, 0, 0, 100, 5) == 3, "physical free memory admission");
    require(sv::resident_kv_slots(300, 1000, 800, 0, 100, 5) == 1, "declared device memory admission");
    require(sv::resident_kv_slots(300, 1000, 699, 0, 100, 5) == 0, "resident allocations exceed declaration");
    require(sv::resident_kv_slots(300, 1000, 0, 99, 100, 5) == 0, "explicit budget includes initial slot");
    require(sv::resident_kv_slots(0, 100, 0, 0, 100, 5) == 1, "initial slot already resident");
    // The screened-head lever's plane (CUDA) never costs a KV slot: with it 300 free of 1000 -> 3 slots of 100 bytes.
    {
        struct PlaneDecoder {
            std::uint64_t plane = 0;
            int releases = 0;
            [[nodiscard]] std::uint64_t screen_device_bytes() const { return plane; }
            void release_screen() { ++releases; plane = 0U; }
        };
        const auto admit = [](PlaneDecoder& decoder, std::uint64_t device_limit, std::uint64_t expected_free) {
            struct Memory {
                std::uint64_t free, total;
            } memory{300U, 1000U};
            const auto reclaim = decoder.plane;
            const auto slots = sv::admit_resident_kv_slots(decoder, memory,
                [&] { return Memory{300U + reclaim, 1000U}; }, {device_limit, 0U, 5U}, {100U, 100U});
            require(memory.free == expected_free, "free bytes are refreshed only after releasing the plane");
            return slots;
        };
        PlaneDecoder costly{50U};  // without it 350 free -> 4 slots
        require(admit(costly, 0U, 350U) == 4U && costly.releases == 1,
                "a screened plane that costs a KV slot is released before the slots are committed");
        PlaneDecoder cheap{10U};  // without it 310 free -> 3 slots
        require(admit(cheap, 0U, 300U) == 3U && cheap.releases == 0,
                "a screened plane that costs no KV slot stays");
        PlaneDecoder none{};  // lever off, or HIP's own binding: the incumbent budget, nothing released
        require(admit(none, 0U, 300U) == sv::resident_kv_slots(300, 1000, 0, 0, 100, 5) &&
                    none.releases == 0,
                "without the lever's plane the served slot budget is the incumbent one");
        PlaneDecoder declared{100U};  // declared device cap 800: 1 slot with the plane, 2 without
        require(admit(declared, 800U, 400U) == 2U && declared.releases == 1,
                "a declared device budget counts the plane too");
    }
    const auto slots = sv::fixed_kv_slots(250, 100, 3);
    require(slots == 2, "KV budget holds two lanes");
    auto device = std::make_unique<FixtureDecoder>();
    const auto* trace = device.get();
    FixtureCohort backend(std::move(device), 32U, 3U, slots);
    sv::GenerationQueue queue;
    sv::CohortConfig config;
    config.context_draft = false;
    config.max_draft = 0;
    sv::CohortSession cohort(queue, backend, config);
    auto& owner = cohort.runtime();
    std::vector<std::shared_ptr<sv::GenerationTicket>> tickets;
    for (const auto id : {0U, 1U, 0U}) {
        sv::GenerationJob job;
        job.prompt = {1U, id};
        job.max_tokens = 3;
        tickets.push_back(queue.submit(std::move(job)));
    }
    require(owner.step(), "first cohort turn");
    require(queue.snapshot().running == slots && queue.snapshot().queued == 1, "excess request stays queued");
    while (queue.snapshot().completed != tickets.size()) require(owner.step(), "cohort turn");
    require(trace->peak == slots && trace->started == 3 && trace->reused == 1, "batching and slot reuse");
    for (std::size_t i = 0; i < tickets.size(); ++i) {
        bool done = false;
        const auto id = static_cast<std::uint32_t>((i + 1U) % 2U);
        require(tickets[i]->wait(std::chrono::milliseconds{0}, done) == std::vector{id, 1U - id, id} &&
            done && tickets[i]->error().empty(), "greedy ids differ from serial");
    }
    sv::GenerationJob job;
    job.prompt = {1U, 0U};
    job.max_tokens = 4;
    const auto cancelled = queue.submit(std::move(job));
    require(owner.step() && owner.step(), "decode before cancellation");
    cancelled->cancel();
    require(owner.step() && cancelled->stats().finish == "cancelled" && owner.live() == 0U,
            "cancelled stream did not release its slot");

    // A second decoder on its own backend: slot generations are per backend, so a fresh decoder (orders from 1 again)
    // never shares slots another decoder already admitted.
    FixtureCohort boundary_backend(std::make_unique<FixtureDecoder>(), 32U, 3U, slots);
    sv::CohortDecoder boundary(boundary_backend, config);
    boundary.submit({1U, {1U, 0U}, 30U, {}});
    boundary.submit({2U, {1U, 0U}, 31U, {}});
    boundary.run();
    const auto results = boundary.take_finished();
    require(results.size() == 2U && results[0].id == 2U && !results[0].error.empty() &&
            results[1].id == 1U && results[1].ids.size() == 30U, "cohort context boundary");
}

// A sampled request decides from the final row of its own lane and its absolute position, so a fixed seed
// replays the same ids alone or next to other lanes. Greedy lanes never read the scores.
void sampling() {
    sv::CohortConfig config;
    config.context_draft = false;
    config.max_draft = 0;
    const auto make = [](std::uint64_t id, std::uint32_t first, float temperature, std::uint64_t seed) {
        sv::CohortRequest request;
        request.id = id;
        request.prompt = {1U, first};
        request.max_tokens = 6U;
        request.sampling.temperature = temperature;
        request.sampling.seed = seed;
        return request;
    };
    const auto run = [&](std::vector<sv::CohortRequest> requests, unsigned& reads) {
        auto device = std::make_unique<FixtureDecoder>();
        const auto* trace = device.get();
        FixtureCohort backend(std::move(device), 32U, 3U, 3U);
        require(backend.supports_final_logits(), "Inkling cohort offers final logits");
        sv::CohortDecoder cohort(backend, config);
        for (auto& request : requests) cohort.submit(std::move(request));
        cohort.run();
        std::map<std::uint64_t, sv::CohortResult> out;
        for (auto& result : cohort.take_finished()) {
            require(result.error.empty(), "sampled request refused");
            out.emplace(result.id, std::move(result));
        }
        reads = trace->reads;
        return out;
    };
    unsigned greedy_reads = 0, alone_reads = 0, mixed_reads = 0, solo_greedy_reads = 0;
    const auto solo_greedy = run({make(1U, 0U, 0.0F, 0U)}, solo_greedy_reads);
    const auto greedy_pair = run({make(1U, 0U, 0.0F, 0U), make(2U, 1U, 0.0F, 0U)}, greedy_reads);
    const auto alone = run({make(3U, 0U, 1.0F, 11U)}, alone_reads);
    const auto mixed = run({make(1U, 0U, 0.0F, 0U), make(3U, 0U, 1.0F, 11U), make(4U, 1U, 1.0F, 12U)}, mixed_reads);
    require(solo_greedy_reads == 0U && greedy_reads == 0U, "greedy lanes read no final logits");
    require(alone_reads > 0U && mixed_reads > 0U, "sampled lanes read final logits");
    const std::vector<std::uint32_t> expected{1U, 0U, 1U, 0U, 1U, 0U};
    require(solo_greedy.at(1U).ids == expected && greedy_pair.at(1U).ids == expected && mixed.at(1U).ids == expected,
            "greedy ids changed beside sampled lanes");
    require(solo_greedy.at(1U).sampling == "greedy" && alone.at(3U).sampling != "greedy", "sampling receipt");
    require(alone.at(3U).ids.size() == 6U && alone.at(3U).ids == mixed.at(3U).ids,
            "same seed differs alone and beside other lanes");
}

struct Writer final : sv::HttpResponseWriter {
    using Headers = std::vector<std::pair<std::string, std::string>>;
    int status = 0;
    bool ended = false;
    std::string body;
    void send(int s, std::string_view, std::string_view data, const Headers&) override {
        status = s;
        body = data;
    }
    bool begin_stream(int s, std::string_view, const Headers&) override { status = s; return true; }
    bool write(std::string_view data) override { body += data; return true; }
    void end_stream() override { ended = true; }
    bool client_gone() const override { return false; }
};

// Production MiniService + shared API normalization + fixed-KV splice path; only tower math is a fixture.
void http_media() {
    struct Decoder : FixtureDecoder {
        explicit Decoder(unsigned& count) : FixtureDecoder(false), rows(count) {}
        static constexpr unsigned embed_width() { return mini::kHiddenWidth; }
        unsigned prefill_slot_spliced(unsigned lane, std::span<const unsigned> ids, bool first, bool,
                                      const strix::session::EmbedSplice& splice) {
            for (const auto& segment : splice.segments) {
                require(segment.data[0] == 17U, "HTTP lost the image row payload");
                rows += segment.rows;
            }
            for (const auto id : ids) require(!strix::session::is_embed_id(id), "virtual ID reached token lookup");
            prefill_slot(lane, ids, first);
            return 0U;
        }
        unsigned& rows;
    };
    struct Media : sv::SerialMediaInput, sv::ApiMediaAdapter {
        strix::session::EmbedInterner interner;
        sv::ApiMediaAdapter& adapter() override { return *this; }
        std::string identity() const override { return "inkling-http-fixture/v1"; }
        std::string placeholder() const override { return "b"; }
        std::uint32_t max_rows() const override { return 2U; }
        sv::ApiMediaSpan encode(const sv::media::MediaItem&, std::uint32_t budget) override {
            require(budget >= 2U, "HTTP row budget");
            strix::session::EmbedRows rows;
            rows.digest[0] = 1U;
            rows.rows = 2U;
            rows.width = mini::kHiddenWidth;
            rows.real_token_id = 0U;
            rows.data.assign(2U * mini::kHiddenWidth, 17U);
            auto lease = interner.intern(std::move(rows));
            sv::ApiMediaSpan span;
            span.layout = lease.ids();
            span.lease = std::move(lease);
            return span;
        }
    };
    constexpr std::string_view image_request = R"({"messages":[{"role":"user","content":[{"type":"text","text":"a"},{"type":"image_url","image_url":{"url":"data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNkYPhfDwAChwGA60e6kgAAAABJRU5ErkJggg=="}}]}],"temperature":0,"max_tokens":2})";
    for (const bool available : {false, true}) for (const bool disabled : {false, true}) {
        const bool loaded = available && !disabled;
        unsigned spliced = 0U;
        const auto create = [&](const mini::MiniServeOptions& opt) {
            require(opt.vision != disabled, "HTTP vision opt-out reaches the backend before loading");
            mini::MiniServeCohort device;
            device.backend = std::make_unique<sv::FixedKvCohort<Decoder>>(std::make_unique<Decoder>(spliced), 32U, 2U, 2U);
            if (loaded) device.media = std::make_shared<Media>();
            return device;
        };
        sv::ServiceFactories factories;
        mini::install_mini_service(factories, {create, create}, [](const std::string&) {
            return letter_tokenizer(4);
        }, [](const sv::Json& messages, const sv::Json&, const sv::Json&) {
            std::string out = "a";
            const auto& content = *messages.as_array().back().find("content");
            if (content.is_string()) out += content.as_string();
            else for (const auto& part : content.as_array()) {
                const auto* type = part.find("type");
                if (!type || type->as_string() != "text")
                    throw sv::ChatTemplateError("image input requires loaded vision weights and projector");
                out += part.find("text")->as_string();
            }
            return out + "c";
        });
        sv::ServiceSelection selection;
        selection.model.name = "inkling2-mini";
        selection.arguments = {"--checkpoint", "MODEL.safetensors", "--backend", "hip", "--profile", "exact",
                               "--speculation", "off", "--context", "32", "--prefill-rows", "4"};
        if (disabled) selection.arguments.emplace_back("--no-vision");
        auto service = factories.find("inkling2")->create(selection);
        std::exception_ptr failure;
        std::thread owner([&] { try { service->runtime().run(); } catch (...) { failure = std::current_exception(); } });
        try {
            const auto request = [&](std::string_view path, std::string_view body) {
                sv::HttpRequest req;
                req.method = body.empty() ? "GET" : "POST";
                req.target = req.path = path;
                req.body = body;
                Writer reply;
                service->handle(req, reply);
                return reply;
            };
            const auto caps = request("/v1/capabilities", {});
            require(caps.status == 200 && (caps.body.find("inkling-http-fixture/v1") != std::string::npos) == loaded,
                    "HTTP advertises images only with a loaded adapter");
            for (unsigned repeat = 0; repeat < 2U; ++repeat) {
                const auto reply = request("/v1/chat/completions", image_request);
                require(reply.status == (loaded ? 200 : 400), "HTTP image acceptance does not match loaded weights");
                if (!loaded) require(reply.body.find(disabled ? "disabled" : "loaded vision") != std::string::npos,
                                     "HTTP reports the image admission refusal reason");
            }
            require(spliced == (loaded ? 4U : 0U), "HTTP failed to splice both rows on repeated requests");
            const auto text = request("/v1/chat/completions",
                R"({"messages":[{"role":"user","content":"aa"}],"temperature":0,"max_tokens":2})");
            require(text.status == 200 && spliced == (loaded ? 4U : 0U), "text after image reused its table");
            // The placeholder as literal text of a text-only request has no rows behind it: refused, never an image.
            const auto literal = request("/v1/chat/completions",
                R"({"messages":[{"role":"user","content":"ab"}],"temperature":0,"max_tokens":2})");
            require(literal.status == (loaded ? 400 : 200) && spliced == (loaded ? 4U : 0U),
                    "a literal image placeholder in a text-only request must be refused");
        } catch (...) {
            service->runtime().shutdown();
            owner.join();
            if (failure) std::rethrow_exception(failure);
            throw;
        }
        service->runtime().shutdown();
        owner.join();
        if (failure) std::rethrow_exception(failure);
    }
}

// Each pick depends on the append-only prefix, the wrapped SWA ring and
// the convolution history. Restoring only the frontier changes the picks.
class ConversationFixture {
public:
    using MutableState = std::array<std::uint32_t, 10>;
    using Restore = std::pair<std::uint32_t, std::uint64_t>;

    explicit ConversationFixture(std::vector<Restore>& restores) : restores_(restores) {}
    void allocate_slots(unsigned slots) { slots_.resize(slots); }
    void prefill_slot(std::uint32_t lane, std::span<const std::uint32_t> ids, bool first) {
        auto& state = slots_.at(lane);
        if (first) state = {};
        for (const auto id : ids) (void)append(state, id);
    }
    void decode_slots(std::span<const std::uint32_t> lanes, std::span<const std::uint32_t> ids,
                      std::span<std::uint32_t> top) {
        for (std::size_t i = 0; i < lanes.size(); ++i) top[i] = append(slots_.at(lanes[i]), ids[i]);
    }
    [[nodiscard]] std::uint64_t slot_checkpoint_bytes(std::uint32_t, std::uint64_t) const { return sizeof(MutableState); }
    [[nodiscard]] std::vector<std::uint8_t> capture_slot_checkpoint(std::uint32_t lane, std::uint64_t rows) const {
        const auto& state = slots_.at(lane);
        require(state.rows == rows, "fixture captured the wrong frontier");
        std::vector<std::uint8_t> image(sizeof(state.mutable_state));
        std::memcpy(image.data(), state.mutable_state.data(), image.size());
        return image;
    }
    bool restore_slot_checkpoint(std::uint32_t lane, std::uint64_t rows, std::span<const std::uint8_t> image) {
        auto& state = slots_.at(lane);
        require(rows <= state.rows && image.size() == sizeof(MutableState), "fixture restore shape");
        state.rows = static_cast<std::size_t>(rows);
        std::memcpy(state.mutable_state.data(), image.data(), image.size());
        restores_.emplace_back(lane, rows);
        return true;
    }

private:
    struct Slot {
        std::vector<std::uint32_t> kv;
        MutableState mutable_state{};
        std::size_t rows = 0U;
    };

    static std::uint32_t append(Slot& state, std::uint32_t id) {
        const auto pos = state.rows++;
        const auto old = pos != 0U ? state.kv[pos - 1U] : 0U;
        const auto ring = pos % 8U;
        auto& tape = state.mutable_state;
        tape[9] = tape[8];
        tape[8] = (id + 2U * tape[8] + tape[ring]) % 251U;
        tape[ring] = (id + old + tape[9]) % 127U;
        const auto value = (id + 3U * old + tape[ring] + tape[8] + tape[9]) % 997U;
        if (pos == state.kv.size()) state.kv.push_back(value);
        else state.kv[pos] = value;
        return value % 8U;
    }

    std::vector<Slot> slots_;
    std::vector<Restore>& restores_;
};

void conversations(const char* root) {
    const std::string common(768U, 'a');
    const std::string a = common + std::string(263U, 'b');
    const std::string b = common + std::string(7U, 'c');
    const std::array prompts{a, b, a + "bbbbbb", b + "cccccc", common + std::string(302U, 'd')};

    struct Reply { std::string ids; std::int64_t cached; };
    const auto run = [&](std::span<const std::string> inputs, std::uint64_t budget,
                         std::vector<ConversationFixture::Restore>& restores) {
        sv::ServiceFactories factories;
        mini::install_mini_service(factories, {{}, [&](const mini::MiniServeOptions& options) {
            require(options.slots == 2U, "--parallel did not configure two lanes");
            using Backend = sv::FixedKvCohort<ConversationFixture>;
            return mini::MiniServeCohort{std::make_unique<Backend>(
                std::make_unique<ConversationFixture>(restores), options.context, 2U, options.slots), {}, {}};
        }}, [](const std::string&) {
            return letter_tokenizer(8);
        }, [](const sv::Json& messages, const sv::Json&, const sv::Json&) {
            return messages.as_array().back().find("content")->as_string();
        });
        std::vector<Reply> replies;
        sv::ServeShell shell;
        shell.serve = [&](const sv::HttpServerConfig&, sv::HttpHandler handle, sv::SessionRuntime& owner) {
            std::exception_ptr failure;
            std::thread control([&] { try { owner.run(); } catch (...) { failure = std::current_exception(); } });
            const auto stop = [&] { owner.shutdown(); control.join(); };
            try {
                for (const auto& prompt : inputs) {
                    sv::HttpRequest request;
                    request.method = "POST";
                    request.target = request.path = "/v1/chat/completions";
                    request.body = "{\"messages\":[{\"role\":\"user\",\"content\":\"" + prompt +
                        "\"}],\"max_tokens\":8,\"temperature\":0,\"return_token_ids\":true}";
                    Writer writer;
                    handle(request, writer);
                    require(writer.status == 200, "conversation fixture request failed");
                    const auto response = sv::parse_json(writer.body);
                    const auto* usage = response.find("usage");
                    const auto* details = usage ? usage->find("prompt_tokens_details") : nullptr;
                    const auto* receipt = response.find("strix");
                    require(details && details->find("cached_tokens") && receipt && receipt->find("token_ids"),
                            "conversation fixture receipts missing");
                    replies.push_back({receipt->find("token_ids")->dump(), details->find("cached_tokens")->as_int()});
                }
            } catch (...) {
                stop();
                if (failure) std::rethrow_exception(failure);
                throw;
            }
            stop();
            if (failure) std::rethrow_exception(failure);
        };
        std::vector<std::string> args{"strix-serve", "--model", "inkling2-mini", "--registry-root", root,
            "--checkpoint", "MODEL.safetensors", "--backend", "cuda", "--profile", "exact",
            "--speculation", "off", "--parallel", "2", "--context", "2048", "--prefill-rows", "128",
            "--conversation-cache-bytes", std::to_string(budget)};
        std::vector<char*> argv;
        for (auto& arg : args) argv.push_back(arg.data());
        std::ostringstream out, error;
        if (isolated_run(static_cast<int>(argv.size()), argv.data(), factories, out, error, shell) != 0)
            throw std::runtime_error(error.str());
        return replies;
    };

    const auto check = [&](std::span<const std::string> inputs, std::uint64_t budget,
                           const std::vector<ConversationFixture::Restore>& expected) {
        std::vector<ConversationFixture::Restore> off_restores, on_restores;
        const auto cold = run(inputs, 0U, off_restores);
        const auto warm = run(inputs, budget, on_restores);
        require(cold.size() == inputs.size() && warm.size() == inputs.size() && off_restores.empty(),
                "conversation cold fixture");
        require(on_restores == expected, "conversation restored the wrong slot/frontier");
        for (std::size_t i = 0; i < cold.size(); ++i) {
            const auto cached = i < 2U ? 0 : static_cast<std::int64_t>(expected.at(i - 2U).second);
            require(cold[i].cached == 0 && warm[i].cached == cached, "wrong cached row receipt");
            require(!sv::parse_json(cold[i].ids).as_array().empty() && warm[i].ids == cold[i].ids,
                    "conversation restore changed output IDs");
        }
    };
    check(prompts, 65536U, {{0U, 1024U}, {1U, 768U}, {1U, 768U}});

    // Both initial checkpoints fit. Growing A's key by one chunk can only
    // replace its old checkpoint when the grant covers the larger key.
    const auto distinct_b = "c" + b.substr(1U);
    const auto grown_a = a + std::string(128U, 'b');
    const std::array growth{a, distinct_b, grown_a, distinct_b + "cccccc", grown_a + "bbbbbb"};
    constexpr auto state_bytes = sizeof(ConversationFixture::MutableState);
    const auto initial_grant = sv::ConversationKeep::charged_bytes(state_bytes, 1024U) +
                               sv::ConversationKeep::charged_bytes(state_bytes, 768U);
    const auto larger_grant = initial_grant + 128U * sizeof(std::uint32_t);
    check(growth, initial_grant, {{0U, 1024U}, {1U, 768U}, {0U, 1024U}});
    check(growth, larger_grant, {{0U, 1024U}, {1U, 768U}, {0U, 1152U}});
}

constexpr std::string_view sample_request = R"({"messages":[{"role":"user","content":"a"}],"max_tokens":3,"temperature":0.8,"top_k":1,"seed":544,"return_token_ids":true})";

void require_sample_reply(int status, std::string_view body, bool sample_capable) {
    const auto reply = sv::parse_json(body);
    if (!sample_capable) {
        const auto* error = reply.find("error");
        const auto* param = error ? error->find("param") : nullptr;
        require(status == 400 && param && param->as_string() == "temperature",
                "backend without final logits accepted positive temperature");
        return;
    }
    const auto* receipt = reply.find("strix");
    require(status == 200 && receipt, "HTTP runtime refused supported sampling");
    const auto* mode = receipt->find("sampling");
    const auto* ids = receipt->find("token_ids");
    const auto* execution = receipt->find("sampling_receipt");
    const auto* seed = execution ? execution->find("seed") : nullptr;
    require(mode && mode->as_string() == "sampling-v1" && ids && ids->dump() == "[1,3,1]" &&
            seed && seed->as_int() == 544,
            "sampled HTTP reply did not use the fixture's final logits and specified seed");
}

// Run the production HTTP listener and owner on loopback. The device decoder
// and tokenizer are fixtures.
void socket_startup(const sv::ServiceFactory& factory, const char* backend, bool sample_capable) {
    sv::ServiceSelection selection;
    selection.model.name = "inkling2-mini";
    selection.arguments = {"--checkpoint", "MODEL.safetensors", "--backend", backend, "--profile", "fast"};
    factory.validate(selection);
    struct Listener final : sv::SessionService {
        explicit Listener(std::unique_ptr<sv::SessionService> delegate) : service(std::move(delegate)) {}
        sv::SessionRuntime& runtime() override { return service->runtime(); }
        void handle(const sv::HttpRequest& request, sv::HttpResponseWriter& response) override {
            service->handle(request, response);
        }
        void listening(const sv::HttpServerConfig& config, std::uint16_t port) override {
            service->listening(config, port);
            ready.set_value(port);
        }
        std::unique_ptr<sv::SessionService> service;
        std::promise<std::uint16_t> ready;
    };
    Listener live(factory.create(selection));
    sv::HttpServerConfig config;
    config.port = 0;
    live.service->configure_listener(config);
    auto ready = live.ready.get_future();
    std::exception_ptr failure;
    std::thread listener([&] {
        try { sv::serve_session(config, live, false); }
        catch (...) { failure = std::current_exception(); }
    });
    const auto stop = [&] {
        live.runtime().shutdown();
        listener.join();
    };
    try {
        require(ready.wait_for(std::chrono::seconds(5)) == std::future_status::ready, "Inkling listener readiness timed out");
        sv::HttpClientRequest request;
        request.port = ready.get();
        request.connect_timeout_ms = request.idle_timeout_ms = 2000;
        std::string body;
        for (const auto* target : {"/health", "/api/status"}) {
            request.target = target;
            const auto result = sv::http_fetch(request, body);
            if (!result.ok) throw std::runtime_error(request.target + ": " + result.error);
            require(result.head.status == 200, "Inkling listener did not return ready status");
        }
        const auto replica = sv::replica_state_from_status(body);
        require(replica && replica->healthy && replica->capacity.slots_total == 2, "ready replica advertised wrong capacity");
        for (const auto* target : {"/api/version", "/api/tags"}) {
            request.method = "GET";
            request.target = target;
            request.headers.clear();
            request.body = {};
            const auto res = sv::http_fetch(request, body);
            if (!res.ok) throw std::runtime_error(request.target + ": " + res.error);
            require(res.head.status == 200, "Inkling Ollama discovery route did not return 200");
        }
        request.method = "POST";
        request.headers = {{"Content-Type", "application/json"}};
        request.target = "/v1/responses";
        request.body = R"({"model":"inkling2-mini","input":"ab","max_output_tokens":4})";
        {
            const auto res = sv::http_fetch(request, body);
            if (!res.ok) throw std::runtime_error(request.target + ": " + res.error);
            require(res.head.status == 200 && body.find("\"output\"") != std::string::npos,
                    "Inkling /v1/responses did not return 200 with output");
        }
        request.target = "/api/chat";
        request.body = R"({"model":"inkling2-mini","messages":[{"role":"user","content":"ab"}],"stream":false,"options":{"num_predict":4}})";
        {
            const auto res = sv::http_fetch(request, body);
            if (!res.ok) throw std::runtime_error(request.target + ": " + res.error);
            require(res.head.status == 200 && body.find("\"message\"") != std::string::npos,
                    "Inkling /api/chat did not return 200 with message");
        }
        request.target = "/api/generate";
        request.body = R"({"model":"inkling2-mini","prompt":"ab","stream":false,"options":{"num_predict":4}})";
        {
            const auto res = sv::http_fetch(request, body);
            if (!res.ok) throw std::runtime_error(request.target + ": " + res.error);
            require(res.head.status == 200 && body.find("\"response\"") != std::string::npos,
                    "Inkling /api/generate did not return 200 with response");
        }
        request.target = "/v1/chat/completions";
        request.body = sample_request;
        const auto sample = sv::http_fetch(request, body);
        if (!sample.ok) throw std::runtime_error(request.target + ": " + sample.error);
        require_sample_reply(sample.head.status, body, sample_capable);
    } catch (...) {
        stop();
        if (failure) std::rethrow_exception(failure);
        throw;
    }
    stop();
    if (failure) std::rethrow_exception(failure);

    Listener invalid(factory.create(selection));
    auto invalid_ready = invalid.ready.get_future();
    config.bind_address = "invalid-inkling-test-address";
    try {
        sv::serve_session(config, invalid, false);
    } catch (const std::runtime_error& error) {
        require(std::string_view(error.what()).find("HTTP bind address") != std::string_view::npos &&
                invalid_ready.wait_for(std::chrono::seconds(0)) == std::future_status::timeout &&
                invalid.runtime().stopping(), "Inkling bind failure did not propagate or stop the owner");
        return;
    }
    throw std::runtime_error("invalid Inkling bind unexpectedly became ready");
}

using W4a4 = strix::moe_core::grouped_w4a4::Activations;

// One lever switch of the served process environment, as strix-serve reads it; nullptr clears it.
void set_env(const char* name, const char* value) {
#ifdef _WIN32
    require(_putenv_s(name, value ? value : "") == 0, "cannot set a lever switch");
#else
    require((value ? setenv(name, value, 1) : unsetenv(name)) == 0, "cannot set a lever switch");
#endif
}
void set_w4a4_env(const char* value) { set_env("STRIX_INK_MOE_W4A4", value); }

// The prepared-attention round fold switch of the served process (on in every profile unless 0 switches it off).
void set_round_fold_env(const char* value) {
#ifdef _WIN32
    require(_putenv_s("STRIX_INK_PREPARED_ROUND_FOLD", value ? value : "") == 0, "cannot set STRIX_INK_PREPARED_ROUND_FOLD");
#else
    require((value ? setenv("STRIX_INK_PREPARED_ROUND_FOLD", value, 1) : unsetenv("STRIX_INK_PREPARED_ROUND_FOLD")) == 0,
            "cannot set STRIX_INK_PREPARED_ROUND_FOLD");
#endif
}

// The served route lever value (process environment, as strix-serve reads it); nullptr clears it.
void set_cli_route_env(const char* value) {
#ifdef _WIN32
    require(_putenv_s("STRIX_INK_SERVED_CLI_ROUTE", value ? value : "") == 0, "cannot set STRIX_INK_SERVED_CLI_ROUTE");
#else
    require((value ? setenv("STRIX_INK_SERVED_CLI_ROUTE", value, 1) : unsetenv("STRIX_INK_SERVED_CLI_ROUTE")) == 0,
            "cannot set STRIX_INK_SERVED_CLI_ROUTE");
#endif
}

// The served down-image lever value (process environment, as strix-serve reads it); nullptr clears it.
void set_image_env(const char* value) {
#ifdef _WIN32
    require(_putenv_s("STRIX_INK_COMBINE_IMAGE", value ? value : "") == 0, "cannot set STRIX_INK_COMBINE_IMAGE");
#else
    require((value ? setenv("STRIX_INK_COMBINE_IMAGE", value, 1) : unsetenv("STRIX_INK_COMBINE_IMAGE")) == 0,
            "cannot set STRIX_INK_COMBINE_IMAGE");
#endif
}

// Shape of one served start: --prefill-rows / --context / --slots as given (nullopt: omitted).
struct ServedShape {
    std::optional<unsigned> prefill_rows;
    std::optional<unsigned> context;
    std::optional<unsigned> slots;
};

void set_expert_env(const char* value) {
#ifdef _WIN32
    require(_putenv_s("STRIX_MOE_EXPERTS_NVFP4", value ? value : "") == 0, "cannot set STRIX_MOE_EXPERTS_NVFP4");
#else
    require((value ? setenv("STRIX_MOE_EXPERTS_NVFP4", value, 1) : unsetenv("STRIX_MOE_EXPERTS_NVFP4")) == 0,
            "cannot set STRIX_MOE_EXPERTS_NVFP4");
#endif
}

// Run the native CLI parser and the real service factory up to its decoder
// construction boundary. The factory needs neither a device nor a listener.
void cuda_sp4_decode_band() {
    using namespace strix;
    using profile::Name;
    auto table = mini::kMiniLevers;
    for (auto& lever : table)
        if (lever.name == mini::kMiniCudaSp4) lever.ready = {false, true, false, true};
    // Fixture evidence only. Production still has no CUDA promotion.
    constexpr std::array band{profile::LadderRow{
        .lever = mini::kMiniCudaSp4, .value = "mma1", .tier = Name::fast, .phase = profile::Phase::decode,
        .device = "sm_120", .min_context = 256U, .max_context = 1024U, .min_lanes = 1U, .max_lanes = 2U,
        .speedup = 1.10, .noise = 0.01, .receipt = "test timing", .identity = mini::kMiniCudaSp4Identity,
        .band_bound = true, .band_evidence = {{256U, 1024U}, {}, "test gate v2 PASS"}}};
    auto engine = mini::kMiniProfile;
    engine.table = table;
    engine.ladder = band;
    constexpr mini::MiniPromptExecution run{"fixture product", 1024U, 128U, "cuda"};
    for (const auto tier : {Name::standard, Name::fast, Name::turbo}) {
        for (const auto context : {255U, 256U, 1024U, 1025U}) {
            for (const auto lanes : {0U, 1U, 2U, 3U}) {
                for (const std::string_view device : {"sm_120", "gfx1151"}) {
                    mini::MiniWeightOptions options;
                    options.tier.profile = tier;
                    options.tier.env = [](const char*) -> const char* { return nullptr; };
                    const weight::WeightLoadExtent extent{context, lanes};
                    const auto cell = mini::mini_decode_lowbit_head(options, device, extent, run, false, engine);
                    const bool compact = options.governed_sp4;
                    const bool expected = tier != Name::standard && device == "sm_120" &&
                                          context >= 256U && context <= 1024U && lanes >= 1U && lanes <= 2U;
                    require(compact == expected && (cell.value == "mma1") == expected,
                            "CUDA SP4 requires a matching tier, device, extent and winning receipt");
                    const auto plan = mini::resolve_mini_resident_weight_load(
                        tier, options, {weight::Backend::cuda, device, "fixture compiler", weight::kDecodeRegime, {}, {}},
                        extent);
                    require((plan.head_storage == weight::kSP4TWeightStorage) == compact &&
                            (plan.storage == weight::kSP4TWeightStorage) == compact,
                            "the CUDA plan binds attention and head to one image");
                    for (const auto rows : {1U, 2U, 8U, 17U, 32U}) {
                        for (const auto kind : {mini::MiniAppendKind::prefill, mini::MiniAppendKind::decode,
                                                mini::MiniAppendKind::verify}) {
                            using Format = strix::serve::ResidentCompactWeights;
                            const auto format = [&](unsigned cohort_rows) {
                                return strix::serve::resident_compact_weight_pass(compact, true, Format::all, compact,
                                    kind, rows, cohort_rows, mini::kMiniLowBitStepBand);
                            };
                            require((format(0U) == Format::all) ==
                                    (compact && kind != mini::MiniAppendKind::prefill),
                                    "serial and verify passes share the bound CUDA decode image");
                            require((format(32U) == Format::all) == (compact && kind != mini::MiniAppendKind::prefill),
                                    "split or padded cohort passes keep the same CUDA image");
                        }
                    }
                }
            }
        }
    }
    for (const auto* setting : {static_cast<const char*>(nullptr), "0", "mma1"}) {
        mini::MiniWeightOptions options;
        options.tier.profile = Name::fast;
        options.tier.env = [setting](std::string_view name) -> const char* {
            return name == "STRIX_INK_CUDA_SP4" ? setting : nullptr;
        };
        auto unreceipted = options;
        mini::mini_decode_lowbit_head(unreceipted, "sm_120", {512U, 1U}, run, false);
        require(!unreceipted.governed_sp4, "production excludes unreceipted CUDA SP4");
        mini::mini_decode_lowbit_head(options, "sm_120", {512U, 1U}, run, false, engine);
        require(options.governed_sp4 == (setting == nullptr),
                "CUDA SP4 honours the off switch and a force-on cannot bypass the ladder");
    }
}

void profile_parity(const std::filesystem::path& source, bool local_assets_only = false) {
    {
        constexpr auto rows_switch = "STRIX_CUDA_COHORT_ROWS";
        constexpr auto wide_switch = "STRIX_SERVE_WIDE_COHORT";
        mini::MiniServeOptions options;
        options.slots = 128U;
        set_env(rows_switch, nullptr);
        set_env(wide_switch, "0");
        const auto incumbent = mini::mini_cuda_cohort_capacity(options, true);
        require(incumbent.rows == 64U && incumbent.slots == 64U,
                "wide OFF keeps the incumbent CUDA geometry");
        set_env(wide_switch, nullptr);
        const auto c128 = mini::mini_cuda_cohort_capacity(options, true);
        require(c128.rows == 128U && c128.slots == 128U, "CUDA offers a 128-lane reservation");
        options.slots = 256U;
        const auto c256 = mini::mini_cuda_cohort_capacity(options, true);
        require(c256.rows == 256U && c256.slots == 256U, "CUDA offers a 256-lane reservation");
        require(mini::mini_hip_cohort_capacity(options).slots == 256U, "HIP offers 256 logical slots");
        set_env("STRIX_SERVE_MAX_NUM_SEQS", "128");
        require(mini::mini_cuda_cohort_capacity(options, true).slots == 128U &&
                    mini::mini_hip_cohort_capacity(options).slots == 128U,
                "both native backends cap geometry before reserving workspace");
        set_env("STRIX_SERVE_MAX_NUM_SEQS", nullptr);
        constexpr auto compact = strix::session::VisitRingCapacity::dense_append;
        constexpr mini::MiniSessionStatePlan old_layout(4096U, 1024U);
        constexpr mini::MiniSessionStatePlan small_append(4096U, 128U, strix::kv::Form::bf16, 0U, 0U, compact);
        constexpr auto sliding = small_append.visit(mini::mini_schedule().front());
        static_assert(sliding.kv.ring == mini::kSlidingWindow + 128U);
        static_assert(strix::attn::cache_rows::slot(sliding.kv, sliding.kv.ring + 3U) == 3U);
        static_assert(!strix::session::overwrites_committed_row(sliding, {sliding.kv.ring - 1U, 128U}));
        static_assert(old_layout.device_kv_bytes() == 448ULL * 1024U * 1024U);
        static_assert(small_append.device_kv_bytes() == 308ULL * 1024U * 1024U);
        options.slots = 8U;
        const auto narrow = mini::mini_cuda_cohort_capacity(options, true);
        require(narrow.rows == 8U && narrow.slots == 8U, "the default pass never exceeds the reservation");
        options.slots = 128U;
        require(mini::mini_cuda_cohort_capacity(options, false).rows == 32U,
                "a non-packed CUDA cohort keeps the step width");
        set_env(rows_switch, "32");
        const auto short_pass = mini::mini_cuda_cohort_capacity(options, true);
        set_env(rows_switch, "512");
        const auto wide_pass = mini::mini_cuda_cohort_capacity(options, true);
        require(short_pass.rows == 32U && wide_pass.rows == 128U && short_pass.slots == wide_pass.slots,
                "the CUDA row override preserves the explicit reservation across A/B arms");
        set_env(rows_switch, nullptr);

        constexpr auto mixed_switch = "STRIX_SERVE_MIXED_ROUNDS";
        constexpr auto lane_switch = "STRIX_SERVE_LANE_SPEC_MAX_LIVE";
        constexpr auto block_switch = "STRIX_SERVE_EXPLICIT_BLOCK_ROUNDS";
        constexpr auto cost_switch = "STRIX_SERVE_LANE_COST_GATE";
        constexpr auto proposer_switch = "STRIX_SERVE_ROUND_PROPOSER";
        const strix::spec::ResolvedDrafter absent{{}, strix::spec::DrafterSource::absent, {}};
        const strix::spec::ResolvedDrafter discovered{"dflash2", strix::spec::DrafterSource::beside_model, {}};
        const strix::spec::ResolvedDrafter named{"dflash2", strix::spec::DrafterSource::explicit_file, {}};
        const auto lane_policy = [](const auto& block, bool hip, unsigned lanes, bool exact = false,
                                    bool sidecar = false) {
            return sv::resolve_served_lane_policy(hip, block, strix::spec::resolve_block_route(block, !exact, !hip),
                                                  lanes, true, exact, sidecar);
        };
        set_env(mixed_switch, nullptr);
        set_env(lane_switch, nullptr);
        set_env(block_switch, nullptr);
        set_env(cost_switch, nullptr);
        set_env(proposer_switch, nullptr);
        const auto fallback = lane_policy(absent, false, wide_pass.slots);
        require(fallback.max_live == 1U && !fallback.served_block,
                "a missing sidecar keeps one speculative lane and the incumbent selector");
        for (const auto hip : {false, true}) {
            for (const auto slots : {1U, 2U, 8U, 32U, 64U, 128U}) {
                const auto policy = lane_policy(discovered, hip, slots);
                require(policy.cost_policy == sv::LaneCostPolicy::measured && policy.max_live == slots &&
                        policy.round_proposer == (slots > 1U) &&
                        policy.served_block == !hip && policy.model_only == !hip && policy.automatic_block &&
                        policy.native_block_round == (slots > 1U),
                        "FAST DFlash uses measured batching and the backend's singleton route");
                const auto explicit_policy = lane_policy(named, hip, slots);
                require(explicit_policy.max_live == policy.max_live &&
                        explicit_policy.cost_policy == policy.cost_policy &&
                        explicit_policy.served_block == policy.served_block &&
                        explicit_policy.model_only == policy.model_only &&
                        explicit_policy.round_proposer == policy.round_proposer &&
                        explicit_policy.native_block_round == policy.native_block_round &&
                        explicit_policy.wide_named_block == policy.wide_named_block,
                        "FAST route and pricing are independent of the drafter source");
                require(policy.limit(false, slots) == 1U && policy.limit(true, slots, 1U) == 1U &&
                        policy.limit(true, slots, 2U) == slots,
                        "the physical pass must hold a window, and the logical budget prices its depth");
            }
        }
        // FAST/TURBO keep the wide workspace protection and the explicit round
        // switch on the block route, for either drafter source.
        for (const auto hip : {false, true}) {
            require(lane_policy(named, hip, 64U).wide_named_block && lane_policy(discovered, hip, 64U).wide_named_block &&
                        !lane_policy(named, hip, 32U).wide_named_block,
                    "FAST wide DFlash keeps its tap/slot protection on both sources");
            set_env(block_switch, "0");
            for (const auto* block : {&named, &discovered}) {
                const auto off = lane_policy(*block, hip, 32U);
                require(!off.native_block_round && !off.round_proposer && off.max_live == 1U,
                        "the explicit round off arm removes FAST block rounds for either source");
                require(lane_policy(*block, hip, 1U).served_block == !hip &&
                            lane_policy(*block, hip, 1U).max_live == 1U,
                        "the round off arm leaves the singleton route");
            }
            set_env(block_switch, nullptr);
        }
        // A single request runs on the same loaded geometry as a busy cohort.
        constexpr unsigned slots = 8U, chunk = 128U, context = 4096U;
        const auto singleton_taps = [&](bool exact) {
            const auto policy = lane_policy(discovered, true, slots, exact);
            const auto spec_limit = policy.limit(true, slots);
            const auto plan = sv::plan_cohort_rows({slots, 16U, 64U, 16U, slots, true, false, true},
                                                  {}, spec_limit > 1U);
            const auto mixed_rows = plan.mixed_rows(chunk, spec_limit, mini::kMiniMaxVerifyRows);
            const unsigned round_tap_rows = spec_limit > 1U && mixed_rows > spec_limit ? context : 0U;
            require(spec_limit == slots && round_tap_rows != 0U && !policy.served_block,
                    "HIP C1 retains DFlash taps and uses the chain on a multi-slot load");
            return policy.cost_policy;
        };
        require(singleton_taps(true) == sv::LaneCostPolicy::exact &&
                singleton_taps(false) == sv::LaneCostPolicy::measured,
                "the unset gate admits measured scheduling outside EXACT");
        {
            // EXACT admission, any drafter source: a mixed round needs verify
            // rows beyond one anchor per lane (the C1/C8 64-row verify trap).
            struct RoomBackend final : sv::CohortBackend {
                std::uint32_t slots = 8U, verify_rows = 8U;
                std::uint32_t lanes() const override { return slots; }
                std::uint32_t rows_per_forward() const override { return 64U; }
                std::uint32_t rows_per_round() const override { return 64U; }
                std::uint32_t max_round_verify_rows() const override { return verify_rows; }
                std::uint32_t max_positions() const override { return 4096U; }
                bool device_drafts() const override { return true; }
                void prefill(std::uint32_t, std::span<const std::uint32_t>, bool) override {}
                void verify(std::span<const sv::CohortGroup>, std::span<const std::uint32_t>,
                            std::span<std::uint32_t>) override {}
                void commit(std::span<const std::uint32_t>) override {}
                void release(std::uint32_t) override {}
            };
            set_env(mixed_switch, "1");
            set_env(block_switch, "1");
            for (const auto exact : {false, true}) {
                const auto policy = lane_policy(named, true, 8U, exact);
                require(policy.exact_schedule == exact && policy.max_live > 1U,
                        "a named drafter requests mixed rounds in every tier");
                RoomBackend tight;
                const auto tight_admitted = sv::admit_served_lane_policy(policy, tight, true, true);
                require(exact ? tight_admitted.max_live == 1U && !tight_admitted.native_block_round
                              : tight_admitted.max_live > 1U,
                        "EXACT declines mixed rounds whose verify pass has no row beyond the anchors");
                RoomBackend roomy;
                roomy.verify_rows = 64U;
                require(sv::admit_served_lane_policy(policy, roomy, true, true).max_live > 1U,
                        "a verify pass with draft room keeps the mixed rounds in every tier");
            }
            set_env(mixed_switch, nullptr);
            set_env(block_switch, nullptr);
        }
        set_env(cost_switch, "1");
        require(singleton_taps(true) == sv::LaneCostPolicy::exact,
                "an explicit measured gate keeps EXACT scheduling deterministic");
        set_env(cost_switch, "0");
        require(singleton_taps(false) == sv::LaneCostPolicy::off,
                "the plain multi-lane control keeps the singleton workspace");
        const auto exact_named = [&](bool hip, unsigned lanes) { return lane_policy(named, hip, lanes, true); };
        const auto named_policy = exact_named(true, 64U);
        require(named_policy.cost_policy == sv::LaneCostPolicy::legacy &&
                named_policy.served_block && named_policy.model_only,
                "EXACT preserves its named resident block route");
        set_env("STRIX_SERVE_BLOCK_ROUTE", "resident");
        require(lane_policy(discovered, true, 32U).served_block && lane_policy(named, true, 32U).served_block,
                "the resident control affects either HIP source");
        set_env("STRIX_SERVE_BLOCK_ROUTE", "chain");
        require(!lane_policy(discovered, false, 32U).served_block && !lane_policy(named, false, 32U).served_block &&
                exact_named(false, 32U).served_block,
                "the chain control affects either CUDA source and leaves EXACT inert");
        set_env("STRIX_SERVE_BLOCK_ROUTE", nullptr);
        set_env(cost_switch, nullptr);
        set_env("STRIX_SERVE_BLOCK_VERIFY", "0");
        const auto block_off = lane_policy(named, false, 32U);
        require(!block_off.served_block && block_off.native_block_round,
                "the served-block off arm preserves multi-lane availability");
        set_env("STRIX_SERVE_BLOCK_VERIFY", nullptr);
        set_env(mixed_switch, "0");
        const auto mixed_off = lane_policy(discovered, true, 32U);
        require(mixed_off.max_live == 1U && !mixed_off.served_block && !mixed_off.native_block_round,
                "the HIP mixed off arm keeps the foreground singleton chain");
        set_env(mixed_switch, nullptr);
        set_env(block_switch, "0");
        require(exact_named(false, 32U).max_live == 1U,
                "the explicit block round off arm preserves the incumbent live-lane limit");
        require(exact_named(false, 64U).wide_named_block,
                "explicit DFlash retains wide-cohort admission");
        set_env("STRIX_SERVE_C64_WIDE_ROWS", "0");
        require(exact_named(false, 64U).max_live == 1U,
                "both off switches restore single-lane explicit DFlash admission at C64");
        set_env("STRIX_SERVE_C64_WIDE_ROWS", nullptr);
        set_env(block_switch, nullptr);
        require(exact_named(false, 128U).max_live == 128U,
                "an explicit wide drafter retains the admitted cohort as its upper limit");
        set_env(mixed_switch, "1");
        require(lane_policy(absent, false, wide_pass.slots).max_live == wide_pass.slots,
                "explicit mixed rounds can use the full admitted CUDA cohort");
        set_env(lane_switch, "4");
        require(lane_policy(discovered, false, wide_pass.slots).max_live == wide_pass.slots,
                "the round proposer uses the full admitted cohort");
        set_env(proposer_switch, "0");
        require(lane_policy(discovered, false, wide_pass.slots).max_live == 4U,
                "disabling the round proposer restores the prior live-lane override");
        set_env(proposer_switch, nullptr);
        const auto dspark = lane_policy(absent, true, 64U, false, true);
        require(dspark.round_proposer && dspark.max_live == 64U && !dspark.served_block,
                "a DSpark-only service offers the round proposer independently of served block verify");
        set_env(mixed_switch, nullptr);
        set_env(lane_switch, nullptr);
        set_env(cost_switch, nullptr);
    }
    cuda_sp4_decode_band();
    const sv::SerialGenerationFamily family{"mini", "Mini", "MODEL", 8U, 8U, 16U, 0U, nullptr, 8U,
        true, false, [](const std::string&) -> std::shared_ptr<const sv::BpeTokenizer> { return {}; },
        true, {}, true};
    const auto parse_cli = [&](const char* tier, std::string_view backend,
                               std::initializer_list<const char*> input = {"1", "--generate", "2"}) {
        std::vector<std::string> args{"mini", "MODEL.safetensors"};
        args.insert(args.end(), input.begin(), input.end());
        if (tier) args.insert(args.end(), {"--profile", tier});
        std::vector<char*> argv;
        for (auto& arg : args) argv.push_back(arg.data());
        const PresetEnvRestore restore;
        return mini::cli::parse(static_cast<int>(argv.size()), argv.data(), family, backend);
    };
    const auto refuses = [](const auto& action, std::string_view diagnostic) {
        try { action(); }
        catch (const std::invalid_argument& error) {
            return std::string_view(error.what()).find(diagnostic) != std::string_view::npos;
        }
        return false;
    };
    constexpr std::string_view exact_error = "forbidden under --profile exact";
    constexpr std::string_view consumer_error = "requires native resident model execution";
    std::optional<mini::MiniServeOptions> loaded;
    bool sample_capable = false;
    const auto create = [&](const mini::MiniServeOptions& options) {
        loaded = options;
        // The load admits the requested served route (no chunk ladder fallback in this fixture).
        return mini::MiniServeCohort{
            std::make_unique<FixtureCohort>(std::make_unique<FixtureDecoder>(sample_capable), 32U, 3U, 2U), {}, {}, 0U,
            sv::kMixedServiceShortPieces, options.served_cli_route};
    };
    sv::ServiceFactories factories;
    mini::install_mini_service(factories, {create, create},
        [](const std::string&) {
            return letter_tokenizer(4);
        }, {});
    const auto* factory = factories.find("inkling2");
    require(factory != nullptr, "Inkling service factory was not registered");
    sv::ServiceSelection selection;
    selection.model.name = "inkling2-mini";
    selection.arguments = {"--checkpoint", "MODEL.safetensors", "--backend", "hip", "--profile", "fast"};
    {
        namespace fs = std::filesystem;
        const auto root = fs::temp_directory_path() / "strix-inkling2-serve-layout";
        const auto directory = root / "models" / "inkling2-mini";
        const auto checkpoint = directory / "model-00001-of-00001.safetensors";
        fs::remove_all(root);
        fs::create_directories(directory);
        std::ofstream(checkpoint).put('x');
        fs::copy_file(source / "models/registry.toml", root / "models/registry.toml");
        fs::copy_file(source / "models/inkling2-mini.toml", root / "models/inkling2-mini.toml");
        fs::create_directories(directory / "dflash2");
        std::ofstream(directory / "dflash2" / "config.json") << "{}";
        std::ofstream(directory / "dflash2" / "model.safetensors").put('x');
        const auto original_cwd = fs::current_path();
        const auto cwd = root / "cwd";
        fs::create_directories(cwd);
        std::ofstream(cwd / "model.safetensors").put('y');
        fs::current_path(cwd);
        for (const auto* backend : {"hip", "cuda"}) {
            sv::ServiceFactories native_factories;
            mini::MiniServeBackends native;
            (std::string_view(backend) == "hip" ? native.hip : native.cuda) = create;
            mini::install_mini_service(native_factories, std::move(native),
                [](const std::string&) {
                    return letter_tokenizer(4);
                }, {});
            for (const auto* tier : {"fast", "turbo"}) {
                const PresetEnvRestore restore_tier;  // a TURBO case's tier-default exports end with it
                sv::ServeShell shell;
                shell.registry_root = root.string();
                bool listening = false;
                shell.serve = [&](const auto&, auto, auto&) { listening = true; };
                std::vector<std::string> arguments{"strix-serve", "--model", "inkling2-mini", "--profile", tier};
                std::vector<char*> argv;
                for (auto& argument : arguments) argv.push_back(argument.data());
                std::ostringstream out, error;
                loaded.reset();
                const auto status = isolated_run(static_cast<int>(argv.size()), argv.data(), native_factories, out, error, shell);
                if (status != 0) throw std::runtime_error(error.str());
                require(listening && loaded && loaded->checkpoint == checkpoint.string() &&
                        loaded->tokenizer == (directory / "tokenizer.json").string() && loaded->speculation,
                        "registry model selects its own checkpoint and tokenizer despite a generic CWD shard");
                const auto block = strix::spec::resolve_drafter_dir({.speculating = loaded->speculation},
                    loaded->checkpoint, "dflash2");
                require(block.source == strix::spec::DrafterSource::beside_model &&
                        fs::path(block.path) == directory / "dflash2",
                        "the zero-flag shell reaches the checkpoint's installed drafter");
                auto installed = selection;
                installed.root = root.string();
                installed.arguments = {"--backend", backend, "--profile", tier};
                installed.arguments.insert(installed.arguments.end(),
                    {"--checkpoint", directory.string(), "--dflash", "off", "--dspark", "sidecar.safetensors"});
                require(factory->create(installed) && loaded && loaded->checkpoint == checkpoint.string() &&
                        loaded->dflash_off && loaded->dflash.empty() && loaded->dspark == "sidecar.safetensors",
                        "server binds a checkpoint directory and the drafter options");
                std::vector<std::string> cli_arguments{"mini", directory.string(), "1", "--generate", "2",
                    "--profile", tier, "--dflash", "off", "--dspark", "sidecar.safetensors"};
                std::vector<char*> cli_argv;
                for (auto& argument : cli_arguments) cli_argv.push_back(argument.data());
                const auto cli = mini::cli::parse(static_cast<int>(cli_argv.size()), cli_argv.data(), family, backend);
                require(cli.dflash_off == loaded->dflash_off && cli.dspark == loaded->dspark,
                        "CLI and server parse the same explicit drafter controls");
                installed.arguments.back() = "off";
                require(factory->create(installed) && loaded && loaded->dspark_off && loaded->dspark.empty(),
                        "server accepts --dspark off");
                // --dflash-rot-lut PACK | off: one parser contract for the command line and the server.
                for (const std::string value : {"drafter.rotlut-pack", "off"}) {
                    auto packed = selection;
                    packed.root = root.string();
                    packed.arguments = {"--backend", backend, "--profile", tier, "--checkpoint", directory.string(),
                                        "--dflash-rot-lut", value};
                    std::vector<std::string> packed_cli{"mini", directory.string(), "1", "--generate", "2",
                                                        "--profile", tier, "--dflash-rot-lut", value};
                    std::vector<char*> packed_argv;
                    for (auto& argument : packed_cli) packed_argv.push_back(argument.data());
                    const auto parsed =
                        mini::cli::parse(static_cast<int>(packed_argv.size()), packed_argv.data(), family, backend);
                    require(factory->create(packed) && loaded &&
                            loaded->dflash_rot_lut.off == (value == "off") &&
                            loaded->dflash_rot_lut.path == (value == "off" ? std::string() : value) &&
                            parsed.dflash_rot_lut.off == loaded->dflash_rot_lut.off &&
                            parsed.dflash_rot_lut.path == loaded->dflash_rot_lut.path,
                            "CLI and server parse the same --dflash-rot-lut value");
                }
                {
                    auto repeated = selection;
                    repeated.root = root.string();
                    repeated.arguments = {"--backend", backend, "--profile", tier, "--checkpoint", directory.string(),
                                          "--dflash-rot-lut", "a.rotlut-pack", "--dflash-rot-lut", "off"};
                    bool refused = false;
                    try {
                        (void)factory->create(repeated);
                    } catch (const std::exception&) {
                        refused = true;
                    }
                    require(refused, "server refuses a repeated --dflash-rot-lut");
                }
            }
        }
        fs::current_path(original_cwd);
        fs::remove_all(root);
    }
    if (local_assets_only) return;
    set_image_env("1");
    for (const auto* backend : {"hip", "cuda"}) {
        selection.arguments[3] = backend;
        for (const auto* tier : {"fast", "turbo", "exact"}) {
            const PresetEnvRestore restore_tier;  // a TURBO case's tier-default exports end with it
            const bool exact = std::string_view(tier) == "exact";
            set_w4a4_env(exact || std::string_view(backend) == "hip" ? nullptr : "mse");
            selection.arguments.back() = tier;
            for (const auto* value : {static_cast<const char*>(nullptr), "0", "1"}) {
                set_expert_env(value);
                loaded.reset();
                if (exact && value && std::string_view(value) == "1") {
                    const bool cli_refused = refuses([&] { (void)parse_cli(tier, backend); }, exact_error);
                    const bool server_refused = refuses([&] { (void)factory->create(selection); }, exact_error);
                    require(cli_refused && server_refused && !loaded, "CLI and server must refuse narrow EXACT");
                    continue;
                }
                const auto cli = parse_cli(tier, backend);
                const auto service = factory->create(selection);
                const bool narrow = value && std::string_view(value) == "1";
                require(service && loaded, "CLI/server profile inputs reach the decoder");
                auto cli_weights = cli.weights;
                auto server_weights = loaded->weight_options;
                const bool hip = std::string_view(backend) == "hip";
                cli_weights.tier.startup_device = server_weights.tier.startup_device = hip ? "gfx1151" : "sm_120";
                const auto cli_startup = mini::resolve_mini_weight_profile(cli_weights, cli_weights.tier);
                const auto server_startup = mini::resolve_mini_weight_profile(server_weights, server_weights.tier);
                require(mini::mini_expert_nvfp4_policy(cli_startup) == mini::mini_expert_nvfp4_policy(server_startup) &&
                            mini::mini_experts_nvfp4(server_startup) == (value ? narrow : hip && !exact),
                        "the bound architecture decides the same coda default for CLI and server");
                const auto expected_draft = exact ? strix::lowprec::TensorWeight::bf16 : strix::lowprec::TensorWeight::int8_row;
                // HIP FAST (fast-wide) and HIP TURBO (turbo-wide) bind by default (Preset::tier_default): their W6
                // drafter member decides the image there; CLI and server still select the same one.
                const bool tier_preset = hip && !exact;
                const bool turbo_preset = hip && std::string_view(tier) == "turbo";
                const auto cli_draft = mini::mini_tensor_weights(cli_startup, hip).drafter;
                const auto server_draft = mini::mini_tensor_weights(server_startup, hip).drafter;
                require(cli_draft == server_draft && (tier_preset ? cli_draft != strix::lowprec::TensorWeight::bf16
                                                                  : cli_draft == expected_draft),
                        "CLI and server select the same startup draft image");
                using strix::session::kv_precision::Precision;
                require(cli.kv.precision == Precision::bf16 && loaded->kv.precision == Precision::bf16 &&
                            cli.kv_paged == loaded->kv_paged,
                        "CLI and server resolve the same native KV form and layout before admission");
                const bool compact = hip && !exact;
                require(cli.kv_capacity.has_value() == compact && loaded->kv_capacity.has_value() == compact,
                        "CLI and server offer compact KV for the same tiers");
                if (compact) {
                    const auto form = std::string_view(tier) == "fast" ? Precision::int8 : Precision::int4;
                    require(cli.kv_capacity->precision.precision == form && loaded->kv_capacity->precision.precision == form &&
                                cli.kv_capacity->paged && loaded->kv_capacity->paged,
                            "CLI and server offer the same compact KV form and layout");
                }
                require(loaded->checkpoint == "MODEL.safetensors" &&
                        loaded->tier == cli.tier.profile &&
                        // unset on HIP TURBO: the turbo-wide tier default binds the narrow experts (CLI == server)
                        (loaded->experts_nvfp4 == narrow || (turbo_preset && !value)) &&
                        loaded->experts_nvfp4 == mini::mini_experts_nvfp4(cli.tier) &&
                        loaded->moe_w4a4 == cli.moe_w4a4 &&
                        loaded->combine_image == mini::mini_combine_image(cli.tier) &&
                        loaded->prepared_round_fold == mini::mini_prepared_round_fold(cli.tier) &&
                        loaded->attn_projected_bias == mini::mini_attn_projected_bias(cli.tier) &&
                        loaded->controller_one_plane == mini::mini_controller_one_plane(cli.tier),
                        "CLI and server selected different decoder inputs");
            }
        }
    }
    set_expert_env(nullptr);
    set_w4a4_env(nullptr);
    for (const auto* backend : {"hip", "cuda"}) {
        const PresetEnvRestore restore_default;
        auto implicit = selection;
        implicit.arguments = {"--checkpoint", "MODEL.safetensors", "--backend", backend};
        const auto cli = parse_cli(nullptr, backend);
        loaded.reset();
        const auto service = factory->create(implicit);
        require(service && loaded && cli.tier.profile == strix::profile::Name::fast && loaded->tier == cli.tier.profile,
                "omitted CLI and HTTP profile must both resolve FAST");
    }
    const auto previous_arguments = selection.arguments;
    set_cli_route_env("1");
    for (const auto* backend : {"hip", "cuda"}) {
        const bool hip = std::string_view(backend) == "hip";
        for (const auto* tier : {"exact", "fast", "turbo"}) {
            const PresetEnvRestore restore_tier;  // a TURBO case's tier-default exports end with it
            selection.arguments = {"--checkpoint", "MODEL.safetensors", "--backend", backend, "--profile", tier,
                                   "--speculation", "off"};
            loaded.reset();
            const auto cli = parse_cli(tier, backend, {"1", "--generate", "2", "--speculation", "off"});
            const auto service = factory->create(selection);
            const auto schedule = mini::mini_prefill_schedule(hip, cli.tier.profile);
            require(service && loaded && loaded->served_cli_route && !loaded->speculation &&
                    loaded->prefill_rows == std::min(schedule.chunk, loaded->context) &&
                    loaded->prefill_tail == mini::mini_prefill_tail_capacity(loaded->prefill_rows, schedule.tail_divisor,
                                                                          loaded->context),
                    "Inkling's explicit served CLI route must use the matched chunk, tail and speculation levers");
            std::ostringstream cli_receipt, server_receipt;
            mini::cli::write_profile(cli.tier, cli_receipt, true);
            factory->inspect(selection, server_receipt);
            const auto word = std::string("profile ") + mini::mini_profile_name(cli.tier.profile) + ' ';
            require(cli_receipt.str().starts_with(word) && server_receipt.str().find(word + "speculation off") != std::string::npos,
                    "the CLI and server receipts report the same explicit tier and served speculation off");
        }
    }
    {
        set_env("STRIX_MTP", "0");
        selection.arguments = {"--checkpoint", "MODEL.safetensors", "--backend", "hip", "--profile", "fast",
                               "--speculation", "auto"};
        const auto service = factory->create(selection);
        require(service && loaded && !loaded->speculation,
                "the shared environment switch overrides Inkling's explicit automatic mode");
        set_env("STRIX_MTP", nullptr);
    }
    set_cli_route_env(nullptr);
    {
        // Exercise the measured single-slot cell and the multislot record geometry through the service factory.
        set_env("STRIX_SERVE_MIXED_ROUNDS", nullptr);
        set_env("STRIX_SERVE_LANE_SPEC_MAX_LIVE", nullptr);
        for (const auto* tier : {"exact", "fast", "turbo"}) {
            const PresetEnvRestore restore_tier;  // a TURBO case's tier-default exports end with it
            for (const unsigned slots : {1U, 8U, 64U, 0U}) {
                selection.arguments = {"--checkpoint", "MODEL.safetensors", "--backend", "hip", "--profile", tier,
                                       "--context", slots == 0U ? "8192" : "4096"};
                if (slots != 0U)
                    selection.arguments.insert(selection.arguments.end(), {"--slots", std::to_string(slots)});
                const auto service = factory->create(selection);
                require(service && loaded && loaded->slots == slots && loaded->served_cli_route && loaded->speculation,
                        "HIP serve resolves the requested slot regime with the CLI route and automatic speculation");
                const auto offered = mini::mini_serve_lane_rows(*loaded);
                require(offered == (slots != 0U ? slots : 8U) && loaded->lane_target == (slots ? 0U : 8U),
                        "explicit slots set the cap and auto slots follow expected concurrency");
                const bool packed = mini::mini_served_packed_decode(true, loaded->served_cli_route,
                                                                    loaded->packed_decode_flag,
                                                                    loaded->expert_batch_decode_flag);
                require(packed, "the qualified HIP served route uses packed rows in both slot regimes");
                const auto spec = mini::mini_served_lane_speculation(true, loaded->probe_loss, 1U);
                require(spec.enabled && spec.max_live == 1U && !spec.select_by_live,
                        "the singleton binding keeps its own selector");
                sv::PrefillGroupFacts group{.emits_first_route = loaded->served_cli_route, .decode_rows = offered};
                const auto* reason = sv::prefill_group_refusal(group);
                const auto group_policy = mini::mini_serve_prompt_group(loaded->prefill_rows,
                    [](const char*) { return std::string{}; });
                require(group_policy.groups(), "every tier requests grouping for eligible BF16 prompts");
                require(slots == 1U ? reason && std::string_view(reason) == "one-slot" : reason == nullptr,
                        "HIP whole prompts can group when the slots allow a cohort");
            }
        }
    }
    for (const auto* tier : {"exact", "fast", "turbo"}) {
        const PresetEnvRestore restore_tier;  // a TURBO case's tier-default exports end with it
        selection.arguments = {"--checkpoint", "MODEL.safetensors", "--backend", "hip", "--profile", tier,
                               "--context", "8192", "--speculation", "off"};
        const auto service = factory->create(selection);
        const auto native = parse_cli(tier, "hip", {"1", "--generate", "1", "--speculation", "off"});
        const auto native_chunk = mini::mini_prefill_schedule_from_env(true, native.tier.profile).chunk;
        require(service && loaded && loaded->served_cli_route && loaded->prefill_rows == native_chunk &&
                native_chunk == 8192U, "automatic HIP keeps the CLI prefill chunk in every profile");
        const auto ladder = mini::mini_served_chunk_ladder(loaded->prefill_rows, loaded->prefill_fallback_rows);
        const auto geometry = mini::mini_serve_geometry(*loaded);
        for (const unsigned available : {0U, 1U, 3U, 12U}) {
            std::ostringstream log;
            const auto admitted = sv::load_with_chunk_ladder(ladder.view(), geometry.slot_cap, log,
                [&](unsigned rows, bool) {
                    const auto slots = rows == native_chunk ? available : 12U;
                    return sv::ChunkAdmission<unsigned>{rows, std::min(slots, geometry.slot_cap)};
                }, [&](unsigned) { return geometry.slot_cap; }, geometry.chunk_slot_floor);
            require(admitted.chunk == (available ? native_chunk : 128U) &&
                    admitted.slots == (available ? std::min(available, 8U) : 8U),
                    "automatic HIP clips the reservation to memory and changes chunk only when no slot fits");
        }
        selection.arguments.insert(selection.arguments.end(), {"--slots", "128"});
        require(factory->create(selection) && loaded, "create explicit-capacity HIP service");
        const auto explicit_geometry = mini::mini_serve_geometry(*loaded);
        require(explicit_geometry.slot_cap == 128U && explicit_geometry.chunk_slot_floor == 0U,
                "explicit capacity preserves the original chunk admission rule");
    }
    {
        sample_capable = true;
        auto service = factory->create(selection);
        std::exception_ptr failure;
        std::thread owner([&] {
            try { service->runtime().run(); } catch (...) { failure = std::current_exception(); }
        });
        try {
            for (const bool explicit_greedy : {false, true}) {
                sv::HttpRequest req;
                req.method = "POST";
                req.target = req.path = "/v1/completions";
                req.body = explicit_greedy
                    ? R"({"prompt":[0,0],"max_tokens":1,"top_k":1,"temperature":0})"
                    : R"({"prompt":[0,0],"max_tokens":1,"top_k":1})";
                Writer writer;
                service->handle(req, writer);
                require(writer.status == 200, "Inkling filter-only fixture request failed");
                const auto reply = sv::parse_json(writer.body);
                const auto* receipt = reply.find("strix");
                const auto native = explicit_greedy
                    ? parse_cli("fast", "hip", {"1", "--generate", "1", "--top-k", "1", "--temperature", "0"})
                    : parse_cli("fast", "hip", {"1", "--generate", "1", "--top-k", "1"});
                require(receipt && receipt->find("filters") &&
                        receipt->find("filters")->find("temperature")->find("value")->as_double() == native.generation.sampling.temperature,
                        "Inkling HTTP and CLI resolve the same omitted or explicit temperature");
            }
        } catch (...) {
            service->runtime().shutdown();
            owner.join();
            throw;
        }
        service->runtime().shutdown();
        owner.join();
        if (failure) std::rethrow_exception(failure);
        sample_capable = false;
    }
    // Use the startup default and a larger server reservation than the actual request. The actual shared scheduler
    // and FixedKvCohort must issue the same passes and one final head as the full serial prefill.
    for (const auto* tier : {"exact", "fast", "turbo"}) {
        const PresetEnvRestore restore_tier;  // a TURBO case's tier-default exports end with it
        selection.arguments = {"--checkpoint", "MODEL.safetensors", "--backend", "hip", "--profile", tier,
                               "--context", "65536", "--slots", "1", "--speculation", "off"};
        loaded.reset();
        const auto service = factory->create(selection);
        require(service && loaded && loaded->served_cli_route, "default HIP service must offer the CLI prefill");
        const auto cli = parse_cli(tier, "hip", {"1", "--generate", "1", "--speculation", "off"});
        const auto schedule = mini::mini_prefill_schedule_from_env(true, cli.tier.profile);
        require(cli.tier.profile == loaded->tier && cli.generation.packed_decode &&
                    mini::mini_served_packed_decode(true, loaded->served_cli_route),
                "HIP tier and packed decode must match");

        using A = strix::moe_core::grouped_w4a4::Activations;
        for (const unsigned rows : {512U, 1024U, 2048U, 4096U, 8192U, 8193U, 8236U, 12288U, 32768U}) {
            constexpr std::string_view product = "gfx1151|Radeon 8060S|cu40|mem131072|clk2900|hip7|drv70000";
            constexpr std::string_view device = "gfx1151";
            const unsigned cli_chunk = std::min(schedule.chunk, rows);
            const auto cli_tail = mini::mini_call_tail_rows(
                rows, cli_chunk, sv::prefill_tail_rows(rows, cli_chunk, schedule.tail_divisor),
                [](unsigned) { return true; });
            auto prompt = std::vector<unsigned>(rows, 1U);
            PrefillPasses serial;
            strix::session::prompt_windows::append_chunks(std::span<const unsigned>(prompt), cli_chunk,
                [&](auto chunk, bool final) { serial.emplace_back(chunk.size(), final); }, cli_tail);
            const auto cli_run = mini::mini_request_prompt_execution({product, 0U, cli_chunk, "hip"}, rows, rows + 1U);
            const auto cli_moe = mini::mini_prompt_moe(cli.weights, device, rows, false, nullptr, cli_run);
            require(cli_moe == A::bf16,
                    "retained gfx1151 record bands and EXACT arithmetic");

            PrefillPasses served;
            auto decoder = std::make_unique<PrefillPlanDecoder>(loaded->prefill_rows, loaded->prefill_tail, served);
            sv::FixedKvCohort<PrefillPlanDecoder> backend(std::move(decoder), loaded->context, 1U, 1U,
                [&](PrefillPlanDecoder&, const sv::CohortPrefillScope& scope, bool first) {
                    require(scope.prompt_rows == rows && scope.positions == rows + 1U && first == served.empty(),
                            "served pieces must carry the full request scope");
                    const auto run = mini::mini_served_prompt_execution(
                        {product, loaded->context, loaded->prefill_rows, "hip"}, loaded->served_cli_route,
                        scope.prompt_rows, scope.positions);
                    require(mini::mini_ladder_execution(run, scope.prompt_rows) == mini::mini_ladder_execution(cli_run, rows) &&
                                mini::mini_prompt_moe(loaded->weight_options, device, rows, false, nullptr, run) == cli_moe,
                            "served and CLI prompt execution identity must match");
                });
            sv::CohortDecoder cohort(backend, mini::mini_serve_scheduling(loaded->prefill_rows,
                                                                       backend.prompt_piece_rule()));
            cohort.submit({1U, std::move(prompt), 1U, {}});
            cohort.run();
            const auto result = cohort.take_finished();
            require(result.size() == 1U && result[0].error.empty() && result[0].ids == std::vector{1U} &&
                        served == serial,
                    "served plan must match CLI passes and project only the final prompt row");
        }
    }
    // SCL: the command line and the server resolve --scl over the same model row (mini_scl_defaults) to equal values.
    {
        auto scl_family = family;
        scl_family.scl_defaults = mini::mini_scl_defaults();
        scl_family.scl_bound = true;
        for (const auto* text : {"off", "on", "on:tau=2,tau_branch=0.5,alpha=0.25,b=3,d=5,tap=23"}) {
            selection.arguments = {"--checkpoint", "MODEL.safetensors", "--backend", "hip", "--profile", "fast",
                                   "--speculation", "off", "--scl", text};
            loaded.reset();
            std::vector<std::string> args{"mini", "MODEL.safetensors", "1", "--generate", "2", "--speculation", "off",
                                          "--scl", text, "--profile", "fast"};
            std::vector<char*> argv;
            for (auto& arg : args) argv.push_back(arg.data());
            const auto cli = mini::cli::parse(static_cast<int>(argv.size()), argv.data(), scl_family, "hip");
            const auto service = factory->create(selection);
            require(service && loaded, "the server resolves --scl");
            const auto& a = cli.generation.scl;
            const auto& b = loaded->scl;
            require(a.on == b.on && a.tau == b.tau && a.tau_branch == b.tau_branch && a.alpha == b.alpha &&
                        a.plausible == b.plausible && a.tap_layer == b.tap_layer && a.branches == b.branches &&
                        a.depth == b.depth && a.loopcd_beta == b.loopcd_beta && a.on == (std::string_view(text) != "off"),
                    "CLI = server: --scl resolves to the same SCL row");
        }
    }
    selection.arguments = previous_arguments;
    selection.arguments.back() = "exact";
    for (const auto* backend : {"hip", "cuda"}) {
        selection.arguments[3] = backend;
        for (const auto* head : {static_cast<const char*>(nullptr), "0", "1"}) {
            set_env("STRIX_INK_SCREENED_HEAD", head);
            for (const auto& [rows, level] : {std::pair<const char*, unsigned>{nullptr, 2U},
                                             {"0", 0U}, {"1", 1U}, {"2", 2U}}) {
                set_env("STRIX_INK_VERIFY_ROWS", rows);
                loaded.reset();
                const auto cli = parse_cli("exact", backend);
                const auto service = factory->create(selection);
                require(service && loaded && loaded->screened_head == (head == nullptr || head[0] == '1') &&
                            loaded->screened_head == mini::mini_screened_head(cli.tier) &&
                            // a speculating server takes the verify rows body (level >= 1), as the command line does
                            loaded->verify_rows == mini::mini_speculation_verify_rows(level, loaded->speculation) &&
                            loaded->verify_rows ==
                                mini::mini_speculation_verify_rows(mini::mini_verify_rows(cli.tier), loaded->speculation),
                        "CLI and server must resolve both rows independently (screened head default on, verify rows lanes pick default)");
                // The served binding takes the CLI's probe-loss row and the admitted width.
                const bool hip = std::string_view(backend) == "hip";
                const auto lane = mini::mini_served_lane_speculation(loaded->speculation, loaded->probe_loss, 8U);
                require(loaded->speculation && loaded->probe_loss == mini::mini_probe_loss(hip) && lane.enabled &&
                            lane.max_live == 8U && lane.select_by_live && lane.max_rows == mini::kMiniMaxVerifyRows && lane.log &&
                            lane.max_draft_by_live == mini::mini_served_draft_by_live() &&
                            lane.probe_loss == loaded->probe_loss && !mini::mini_served_lane_speculation(false, 0.0, 8U).enabled,
                        "the serve factory forwards the admitted speculative width and the CLI's probe loss");
            }
        }
    }
    for (const auto* backend : {"hip", "cuda"}) {
        for (const auto* tier : {"fast", "turbo"}) {
            for (const auto* value : {static_cast<const char*>(nullptr), "0", "1", "2"}) {
                const PresetEnvRestore restore;
                set_env("STRIX_INK_VERIFY_ROWS", value);
                selection.arguments = {"--checkpoint", "MODEL.safetensors", "--backend", backend, "--profile", tier};
                const auto cli = parse_cli(tier, backend);
                const auto service = factory->create(selection);
                const unsigned expected = value ? static_cast<unsigned>(value[0] - '0')
                    : std::string_view(backend) == "hip" ? 2U : 0U;
                require(service && loaded && mini::mini_verify_rows(cli.tier) == expected &&
                            loaded->verify_rows == mini::mini_speculation_verify_rows(expected, loaded->speculation),
                        "CLI/HTTP HIP FAST/TURBO default level 2, CUDA unchanged, explicit 0/1/2 win");
            }
        }
    }
    set_env("STRIX_INK_VERIFY_ROWS", nullptr);
    for (const auto* backend : {"hip", "cuda"}) {
        for (const auto* tier : {"fast", "turbo"}) {
            const PresetEnvRestore restore;
            selection.arguments = {"--checkpoint", "MODEL.safetensors", "--backend", backend, "--profile", tier,
                                   "--kv", "native", "--conversation-cache-bytes", "4096"};
            bool refused = false;
            try { factory->validate(selection); }
            catch (const std::invalid_argument& error) {
                refused = std::string_view(error.what()).find("checkpoint keys contain no arithmetic identity") != std::string_view::npos;
            }
            require(refused, "native KV does not make request-dependent arithmetic safe for conversation checkpoints");
            selection.arguments.back() = "0";
            factory->validate(selection);
            for (const auto* invalid : {"00", "-1", "18446744073709551616"}) {
                selection.arguments.back() = invalid;
                bool rejected = false;
                try { factory->validate(selection); }
                catch (const std::invalid_argument& error) {
                    rejected = std::string_view(error.what()) == "invalid --conversation-cache-bytes";
                }
                require(rejected, "only literal zero or a positive byte count is valid");
            }
        }
    }
    for (const auto* directory : {"", "DRAFTER_DIR"}) {
        const PresetEnvRestore restore_tier;  // HIP FAST binds fast-wide as its tier default: its exports end here
        selection.arguments = {"--checkpoint", "MODEL.safetensors", "--backend", "hip", "--profile", "fast"};
        if (*directory) selection.arguments.insert(selection.arguments.end(), {"--dflash", directory});
        loaded.reset();
        const auto service = factory->create(selection);
        require(service && loaded && loaded->dflash == directory && loaded->speculation,
                "the served lane forwards an explicit block drafter directory");
    }
    set_env("STRIX_INK_SCREENED_HEAD", nullptr);
    set_env("STRIX_INK_VERIFY_ROWS", nullptr);
    selection.arguments = previous_arguments;

    selection.arguments[3] = "hip";
    // STRIX_INK_LOWBIT_HEAD=sp4t: the server takes the SP4 attention + head decode arm through the same resolver as the
    // command line (FAST and TURBO), and refuses it on CUDA.
    for (const auto* tier : {"exact", "fast", "turbo"}) {
        selection.arguments.back() = tier;
        for (const auto* value : {static_cast<const char*>(nullptr), "0", "sp4t", "sp4t-attn", "sp4t-attn-gate"}) {
            const PresetEnvRestore restore_value;  // one process per setting: a TURBO case's exports end with it
            set_env("STRIX_INK_LOWBIT_HEAD", value);
            loaded.reset();
            const auto cli = parse_cli(tier, "hip");
            const auto service = factory->create(selection);
            // Unset: the FAST column targets the SP4 arm but stays pending until its decode ladder row. TURBO on HIP binds
            // turbo-wide as its tier default (0ec01855bb, measured C8 163.5 -> 196.1 tok/s), whose members include
            // STRIX_INK_LOWBIT_HEAD=sp4t: unset there takes the SP4 head arm (kMiniSp4HeadPolicy); an explicit value wins.
            const bool tier_default = !value && std::string_view(tier) == "turbo";
            const bool expected =
                tier_default || (std::string_view(tier) != "exact" && value && std::string_view(value) != "0");
            require(service && loaded && cli.weights.qualify_decode_only == expected &&
                        loaded->weight_options.qualify_decode_only == expected &&
                        loaded->weight_options.qualify == cli.weights.qualify &&
                        (!tier_default || loaded->weight_options.qualify == &mini::kMiniSp4HeadPolicy) &&
                        (!expected || tier_default || std::string_view(value) != "sp4t-attn" ||
                         loaded->weight_options.qualify == &strix::weight::kAttentionHeadSP4TPolicy),
                    "CLI and server take the same SP4 attention + head decode arm");
        }
    }
    // The tier default refuses nothing: an explicit weight arm (--qualify-q8) leaves it unbound (strix-decline line) and
    // the TURBO column runs, CLI and server alike; an explicit STRIX_INK_LOWBIT_HEAD next to it is still refused.
    {
        const PresetEnvRestore restore_tier;  // the TURBO case's tier-default exports end with it
        selection.arguments.back() = "turbo";
        selection.arguments.emplace_back("--qualify-q8");
        loaded.reset();
        const auto cli = parse_cli("turbo", "hip", {"1", "--generate", "2", "--qualify-q8"});
        const auto service = factory->create(selection);
        require(service && loaded && cli.weights.qualify_q8 && loaded->weight_options.qualify_q8 &&
                    !cli.weights.qualify_decode_only && !loaded->weight_options.qualify_decode_only &&
                    loaded->weight_options.qualify == cli.weights.qualify,
                "TURBO tier default: --qualify-q8 runs on the TURBO column, no SP4 head arm (CLI == server)");
        set_env("STRIX_INK_LOWBIT_HEAD", "sp4t");
        loaded.reset();
        require(refuses([&] { (void)factory->create(selection); }, "combines with no other weight arm"),
                "an explicit STRIX_INK_LOWBIT_HEAD next to --qualify-q8 is still refused");
        set_env("STRIX_INK_LOWBIT_HEAD", nullptr);
        selection.arguments.pop_back();
    }
    selection.arguments[3] = "cuda";
    selection.arguments.back() = "fast";
    set_env("STRIX_INK_LOWBIT_HEAD", "sp4t-attn");
    loaded.reset();
    require(refuses([&] { (void)factory->create(selection); }, "qualified on HIP only"),
            "the CUDA server refuses the SP4 attention + head arm");
    set_env("STRIX_INK_LOWBIT_HEAD", nullptr);
    // The column value selects nothing on CUDA (its receipts are gfx1151): CLI and server keep the incumbent weights.
    for (const auto* tier : {"fast", "turbo"}) {
        const PresetEnvRestore restore_tier;  // a TURBO case's tier-default exports end with it
        selection.arguments.back() = tier;
        loaded.reset();
        const auto cli = parse_cli(tier, "cuda");
        const auto service = factory->create(selection);
        require(service && loaded && !cli.weights.qualify_decode_only && cli.weights.qualify == nullptr &&
                    !loaded->weight_options.qualify_decode_only && loaded->weight_options.qualify == nullptr,
                "the SP4 column selects no arm on CUDA, CLI and server alike");
    }
    // strix-serve --model resolves under a model preset (serve/run.cpp PresetScope), which refuses provisional columns
    // except the one a startup-scope row admits on its backend: the server binds co-forward on CUDA FAST / TURBO,
    // HIP declines, EXACT never runs it, an explicit 0 wins.
    set_env(strix::profile::kPresetEnv, "1");
    for (const auto* tier : {"fast", "turbo", "exact"}) {
        const PresetEnvRestore restore_tier;  // a TURBO case's tier-default exports end with it
        selection.arguments.back() = tier;
        loaded.reset();
        const auto service = factory->create(selection);
        require(service && loaded && loaded->co_forward_requested == (std::string_view(tier) != "exact"),
                "the preset server binds the provisional co-forward column on CUDA FAST / TURBO only");
        // The block-scaled MoE decode TURBO column has a CUDA TURBO startup row too: the preset server binds it in
        // TURBO only, as the command line does.
        require(loaded->block_scaled_moe_decode == (std::string_view(tier) == "turbo"),
                "the preset server binds the provisional block-scaled TURBO column on CUDA TURBO only");
        // One binding: the TURBO tier of the shared expert body table follows that column.
        require(loaded->expert_gemm_turbo == (std::string_view(tier) == "turbo"),
                "the expert body TURBO tier follows the block-scaled TURBO column");
    }
    selection.arguments.back() = "fast";
    set_env("STRIX_INK_CO_FORWARD", "0");
    loaded.reset();
    require(factory->create(selection) && loaded && !loaded->co_forward_requested,
            "STRIX_INK_CO_FORWARD=0 turns the preset co-forward column off");
    set_env("STRIX_INK_CO_FORWARD", nullptr);
    selection.arguments[3] = "hip";
    loaded.reset();
    require(factory->create(selection) && loaded && !loaded->co_forward_requested,
            "the HIP preset server declines the CUDA-only provisional co-forward column");
    {
        const PresetEnvRestore restore_turbo;  // the TURBO case's tier-default exports end with it
        selection.arguments.back() = "turbo";
        loaded.reset();
        require(factory->create(selection) && loaded && !loaded->block_scaled_moe_decode && !loaded->expert_gemm_turbo,
                "the HIP preset server keeps the block-scaled TURBO column and the expert body TURBO tier off");
    }
    selection.arguments.back() = "fast";
    selection.arguments[3] = "cuda";
    set_env(strix::profile::kPresetEnv, nullptr);
    // The column runs in the decode regimes of its kMiniLadder rows only (one lane, 175..32832 resident positions,
    // gfx1151, HIP): the command line (prompt + generated positions, one lane) and the server (context, slot cap) call
    // mini_decode_lowbit_head with their extent. EXACT never takes it; outside the band the tier below (builtin 0).
    {
        struct DecodeCase {
            strix::weight::WeightLoadExtent extent;
            std::string_view device;
            bool hip, band;  // band: the regime is inside the decode row (the arm loads on HIP only)
        };
        const DecodeCase cases[] = {
            {{175U, 1U}, "gfx1151", true, true},   {{32832U, 1U}, "gfx1151", true, true},
            {{1500U, 1U}, "gfx1151", true, true},  {{174U, 1U}, "gfx1151", true, false},
            {{32833U, 1U}, "gfx1151", true, false}, {{16384U, 16U}, "gfx1151", true, false},
            {{915U, 1U}, "gfx1151", true, true},   {{916U, 1U}, "gfx1151", true, true},
            {{2141U, 1U}, "gfx1151", true, true},  {{2142U, 1U}, "gfx1151", true, true},
            {{2285U, 1U}, "gfx1151", true, true},  {{2286U, 1U}, "gfx1151", true, true},
            {{8230U, 1U}, "gfx1151", true, true},  {{8231U, 1U}, "gfx1151", true, true},
            {{8320U, 1U}, "gfx1151", true, true},
            {{1500U, 8U}, "gfx1151", true, false}, {{1500U, 0U}, "gfx1151", true, false},
            {{1500U, 1U}, "sm_120", true, false},  {{1500U, 1U}, "", true, false},
            {{1500U, 1U}, "gfx1151", false, true},
        };
        // The TURBO column itself: on HIP, --profile turbo binds turbo-wide as its tier default (0ec01855bb; its sp4t
        // head arm is checked above), and STRIX_SERVE_PRESET=off is the switch that restores the column.
        set_env(strix::profile::serve_preset::kEnv, "off");
        for (const auto* tier : {"exact", "fast", "turbo"}) {
            const PresetEnvRestore restore_tier;  // a TURBO case's tier-default exports end with it
            selection.arguments.back() = tier;
            const auto cli = parse_cli(tier, "hip");
            require(cli.weights.qualify == nullptr, "no decode regime at parsing: the SP4 column waits for the load");
            for (const auto& c : cases) {
                auto options = cli.weights;
                const auto entry = mini::mini_decode_lowbit_head(options, c.device, c.extent,
                    mini::MiniPromptExecution{"gfx1151 test product", c.extent.context, 128U}, c.hip);
                const bool expected = std::string_view(tier) != "exact" && c.band && c.hip;
                // FAST: SP4 attention + head (gate v2 FAST PASS, main 2026-12-05). TURBO's column is the SP4 gate arm,
                // judged over the FAST cell: it runs in kMiniSp4GateDecodeBand (gfx1151, 2,286..8,230 positions, one
                // lane) and the FAST cell runs elsewhere in the FAST band, with the gate arm's decline recorded.
                // FAST refines its cell to the same gate arm in kMiniSp4GateFastBand (gfx1151, 4,097..8,230 positions,
                // one lane; profile::LadderRow::refines). A refined cell is bound, not declined.
                const bool turbo = std::string_view(tier) == "turbo";
                const bool serial = c.hip && c.device == "gfx1151" && c.extent.lanes == 1U;
                const bool refined = std::string_view(tier) == "fast" && serial && c.extent.context >= 4097U &&
                    c.extent.context <= 8230U;
                const bool gate = refined || (turbo && serial && c.extent.context >= 2286U && c.extent.context <= 8230U);
                const std::string column = turbo ? "sp4t-attn-gate" : "sp4t-attn";
                const std::string effective = gate ? std::string("sp4t-attn-gate")
                                                   : c.band ? std::string("sp4t-attn") : std::string("0");
                const auto* arm = gate ? &strix::weight::kAttentionGateHeadSP4TPolicy
                                       : &strix::weight::kAttentionHeadSP4TPolicy;
                require(options.qualify_decode_only == expected && (options.qualify == arm) == expected &&
                            (options.qualify == nullptr) == !expected,
                        "the tier's SP4 arm loads exactly in the measured decode band");
                if (!c.hip) {
                    require(entry.lever && entry.lever->name == mini::kMiniCudaSp4 && entry.value == "0",
                            "CUDA has its own SP4 receipt and cannot take the HIP band");
                    continue;
                }
                if (std::string_view(tier) != "exact")
                    require(entry.value == effective,
                            ("the decode regime's cell is the one the band row decides: " + std::string(tier) + " ctx " +
                             std::to_string(c.extent.context) + " lanes " + std::to_string(c.extent.lanes) + " dev " +
                             std::string(c.device) + " -> " + entry.value + " |" + entry.ladder).c_str());
                if (std::string_view(tier) != "exact" && c.device == "gfx1151" && c.extent.lanes == 1U)
                    require(entry.ladder.find("decode ctx=") != std::string::npos,
                            "the decode cell prints its ladder route line");
                // No silent decline: a column that does not run in this regime is one recorded decline, with the
                // residency over the extent (some request inside it may select the row: gfx1151, >= 175 positions).
                const auto decline = mini::mini_lowbit_head_decline(cli.weights, entry, c.device, c.extent,
                    mini::MiniPromptExecution{"gfx1151 test product", c.extent.context, 128U});
                require(decline.has_value() == strix::profile::entry_declined(entry),
                        "every declined SP4 head cell is a recorded decline");
                if (std::string_view(tier) != "exact")
                    require(decline.has_value() == (entry.value != column),
                            ("the SP4 head column declines exactly outside its decode band: " + std::string(tier) +
                             " ctx " + std::to_string(c.extent.context) + " lanes " +
                             std::to_string(c.extent.lanes) + " dev " + std::string(c.device) + " -> " + entry.value +
                             " requested " + entry.requested + " declined " + (decline ? "yes" : "no"))
                                .c_str());
                if (decline) {
                    require(decline->origin == strix::profile::DeclineOrigin::load && decline->requested == column &&
                                decline->effective == entry.value && !decline->reason.empty() &&
                                decline->regime.rfind("phase=decode", 0) == 0U,
                            "the decline names the requested and effective values, its origin and regime");
                    // FAST sp4t-attn has the decode band 175..32832 (one lane); TURBO's gate arm 2286..8230.
                    const bool resident = c.device == "gfx1151" && c.extent.context >= (turbo ? 2286U : 175U);
                    const std::string band_text = turbo ? " resident: requests in 2286..8230 x 1..1"
                                                        : " resident: requests in 175..32832 x 1..1";
                    require((decline->reason.find(band_text) != std::string::npos) ==
                                resident,
                            ("residency is decided over the extent, not by the extent's own regime: ctx " +
                             std::to_string(c.extent.context) + " lanes " + std::to_string(c.extent.lanes) + " dev " +
                             std::string(c.device) + " | " + decline->reason).c_str());
                    require(strix::profile::decline_line(*decline).rfind(
                                "strix-decline/v1 lever=inkling2-mini-lowbit-head@1 requested=" + column + " effective=" + entry.value +
                                " origin=load regime=\"phase=decode", 0) == 0U,
                            "the decline prints its one strix-decline/v1 line");
                }
                strix::profile::Resolution receipt = cli.tier;
                mini::mini_record_decode_entry(receipt, entry);
                const auto* recorded = receipt.find(mini::kMiniLowBitHead);
                require(recorded && recorded->value == entry.value, "the run's receipt states the decode-regime cell");
            }
        }
        // An explicit setting keeps its precedence in every regime.
        set_env("STRIX_INK_LOWBIT_HEAD", "0");
        auto off = parse_cli("fast", "hip").weights;
        (void)mini::mini_decode_lowbit_head(off, "gfx1151", {1500U, 1U},
                                            mini::MiniPromptExecution{"gfx1151 test product", 1500U, 128U}, true);
        require(off.qualify == nullptr, "STRIX_INK_LOWBIT_HEAD=0 is the off switch in the band too");
        set_env("STRIX_INK_LOWBIT_HEAD", nullptr);
    }
    // The one-lane SP4 attention + head row governs the server on its one-lane compact leg at every slot count (the
    // TURBO column: STRIX_SERVE_PRESET=off, still set from the block above, keeps the HIP tier default out).
    for (const char* tier : {"exact", "fast", "turbo"}) {
        for (const auto* setting : {static_cast<const char*>(nullptr), "0", "sp4t-attn"}) {
            const PresetEnvRestore restore_setting;  // one process per setting: a TURBO case's exports end with it
            set_env("STRIX_INK_LOWBIT_HEAD", setting);
            for (const auto* capacity : {"4096", "65536"}) {
                for (const auto slots : {0U, 1U, 8U, 64U}) {
                    selection.arguments = {"--checkpoint", "MODEL.safetensors", "--backend", "hip", "--profile", tier,
                                           "--context", capacity};
                    if (slots) selection.arguments.insert(selection.arguments.end(), {"--slots", std::to_string(slots)});
                    loaded.reset();
                    require(factory->create(selection) && loaded, "create Inkling server for fixed decode weights");
                    const mini::MiniPromptExecution run{"gfx1151 test product", loaded->context, 128U, "hip"};
                    const strix::weight::WeightLoadExtent extent{loaded->context, mini::mini_hip_cohort_capacity(*loaded).slots};
                    auto options = loaded->weight_options;
                    const auto cell = mini::mini_serve_decode_weights(options, "gfx1151", extent, run, true,
                        mini::mini_serve_compact_head_leg(*loaded,
                            mini::mini_serve_weight_extent(*loaded, extent.lanes).lanes));
                    const bool in_band = std::string_view(tier) != "exact" && loaded->context <= 32832U;
                    const bool explicit_pack = setting && std::string_view(setting) == "sp4t-attn" && in_band;
                    // Zero-flag FAST (TURBO inherits) binds the governed SP4 attention + head instance (sp4t-attn, the
                    // one-lane compact leg) at 1, 8 or 64 slots or the automatic target inside its band; an explicit
                    // sp4t-attn keeps its qualification arm.
                    const bool governed = options.governed_sp4;
                    require(!options.governed_head, "the column no longer binds the head-only instance");
                    require(governed == (!setting && in_band) &&
                                (!governed || (options.qualify == &strix::weight::kAttentionHeadSP4TPolicy &&
                                               cell.value == "sp4t-attn")),
                            "zero-flag FAST/TURBO binds the SP4 attention + head instance at every slot count in its band");
                    const bool pack = explicit_pack || governed;
                    require((options.qualify != nullptr) == pack &&
                                (std::string_view(tier) == "exact" || (cell.value == "sp4t-attn") == pack),
                            "the served cell is sp4t-attn exactly in its band; explicit qualification is kept");
                    if (!setting) {
                        std::ostringstream receipt;
                        factory->inspect(selection, receipt);
                        require((receipt.str().find("weight_status pending-device") != std::string::npos) == governed,
                                "only the governed SP4 instance leaves server weights pending on the device");
                    }
                    using Format = strix::serve::ResidentCompactWeights;
                    for (unsigned width = 1U; width <= 64U; ++width) {
                        for (const auto kind : {mini::MiniAppendKind::prefill, mini::MiniAppendKind::decode,
                                                mini::MiniAppendKind::verify}) {
                            for (const auto physical : {width, 64U}) {
                                const auto format = strix::serve::resident_compact_weight_pass(pack, true,
                                    Format::all, pack, kind, physical, width, mini::kMiniLowBitStepBand);
                                require((format == Format::all) == (pack && kind != mini::MiniAppendKind::prefill),
                                        "the fixed head image survives cohort widths, verify and padding");
                            }
                        }
                    }
                }
            }
        }
    }
    set_env(strix::profile::serve_preset::kEnv, nullptr);
    // Compare the entry-point resolvers after startup, with a 64-slot server
    // and a one-lane CLI using different extents inside the same pack band.
    for (const char* setting : {"0", "sp4t-attn"}) {
        set_env("STRIX_INK_LOWBIT_HEAD", setting);
        selection.arguments = {"--checkpoint", "MODEL.safetensors", "--backend", "hip", "--profile", "fast",
                               "--context", "8192", "--slots", "64"};
        loaded.reset();
        require(factory->create(selection) && loaded, "64-slot HIP server for CLI decode parity");
        auto cli = parse_cli("fast", "hip", {"1", "--generate", "256", "--speculation", "off"}).weights;
        auto server = loaded->weight_options;
        const mini::MiniPromptExecution run{"gfx1151 test product", 8192U, 128U, "hip"};
        const auto cli_cell = mini::mini_request_lowbit_head(cli, "gfx1151", run, 1U, 257U, true);
        const auto server_cell = mini::mini_serve_decode_weights(server, "gfx1151", {8192U, 64U}, run, true,
                                                                 mini::mini_serve_compact_head_leg(*loaded, 64U));
        const strix::weight::WeightLoadScope scope{strix::weight::Backend::hip, "gfx1151", {}, {}, {}, {}};
        const auto cli_load = mini::resolve_mini_resident_weight_load(strix::profile::Name::fast, cli, scope, {257U, 1U});
        const auto server_load = mini::resolve_mini_resident_weight_load(strix::profile::Name::fast, server, scope, {8192U, 64U});
        require(cli_cell.value == server_cell.value && cli_load.storage == server_load.storage &&
                    cli_load.head_storage == server_load.head_storage && cli_load.gate_storage == server_load.gate_storage,
                "CLI and 64-slot server bind identical decode weight roles for the explicit arm");
    }
    set_env("STRIX_INK_LOWBIT_HEAD", nullptr);
    strix::profile::process_declines().clear();
    selection.arguments = previous_arguments;
    // The CUDA decode split runs in the decode regime of its sealed promotion row only (sm_120, one lane, the band of
    // resident positions, the request-sized command-line key on the sealed device product and pack): FAST and TURBO
    // (inherited) inside it, the tier below elsewhere and without the key, EXACT never; the off switch stands in the band.
    {
        const auto split_row = std::ranges::find(mini::kMiniLadder, mini::kMiniDecodeSplit, &strix::profile::LadderRow::lever);
        require(split_row != mini::kMiniLadder.end() && split_row->device == "sm_120" &&
                    split_row->promotion == split_row->receipt && !split_row->over.empty(),
                "the split has its sealed promotion row");
        const auto& row = *split_row;
        // A run on the sealed product with the sealed pack spells the same key (the row's recorded reference).
        const std::string_view over = row.over;
        const auto device_at = over.find(" device=") + 8U;
        const std::string sealed_product(over.substr(device_at, over.find(" prompt=") - device_at));
        const strix::profile::PromotionScope sealed{sealed_product, std::string(over.substr(over.find("pack=") + 5U, 64U)),
                                                    "cli", 1U};
        const auto sealed_run = [&](std::uint32_t context, std::uint32_t chunk) {
            return mini::MiniPromptExecution{sealed_product, context, chunk, "cuda", &sealed};
        };
        // The key spells every lever the run executes: with the served down image on (this test's default) the run is
        // another execution than the sealed one, so the row keeps the tier below; the band cases run the sealed one.
        const auto floor = static_cast<std::uint32_t>(row.min_context);
        require(!mini::mini_decode_split_in_regime(parse_cli("fast", "cuda").weights, "sm_120", {floor, 1U},
                                                   sealed_run(floor, floor - 256U), false),
                "an execution the promotion was not sealed on keeps the tier below");
        set_image_env(nullptr);
        struct SplitCase {
            strix::weight::WeightLoadExtent extent;
            std::string_view device;
            bool band;
        };
        const auto lo = static_cast<std::uint32_t>(row.min_context), hi = static_cast<std::uint32_t>(row.max_context);
        const SplitCase cases[] = {
            {{lo, 1U}, "sm_120", true},       {{hi, 1U}, "sm_120", true},     {{(lo + hi) / 2U, 1U}, "sm_120", true},
            {{lo - 1U, 1U}, "sm_120", false}, {{hi + 1U, 1U}, "sm_120", false}, {{lo, 8U}, "sm_120", false},
            {{lo, 1U}, "gfx1151", false},     {{lo, 1U}, "", false},
        };
        // The band is sealed on the CUDA execution without any HIP tier-default preset member: start from a clean
        // preset environment (earlier HIP FAST / TURBO resolutions in this process export fast-wide / turbo-wide).
        const PresetEnvRestore restore_band;
        for (const auto& member : mini::mini_serve_preset::kTurboWideMembers) set_env(std::string(member.env).c_str(), nullptr);
        for (const auto& member : mini::mini_serve_preset::kTurboWidePlainMembers) set_env(std::string(member.env).c_str(), nullptr);
        for (const auto& member : mini::mini_serve_preset::kFastWideMembers) set_env(std::string(member.env).c_str(), nullptr);
        for (const auto& member : mini::kMiniServeTurboPipelineMembers) set_env(std::string(member.env).c_str(), nullptr);
        for (const auto* tier : {"exact", "fast", "turbo"}) {
            const PresetEnvRestore restore_tier;  // a TURBO case's tier-default exports end with it
            selection.arguments.back() = tier;
            const auto cli = parse_cli(tier, "cuda");
            for (const auto& c : cases) {
                const bool split = mini::mini_decode_split_in_regime(cli.weights, c.device, c.extent,
                    sealed_run(c.extent.context, std::min(c.extent.context - 256U, 8192U)), false);
                const bool expected = std::string_view(tier) != "exact" && c.band;
                require(split == expected, ("the split runs exactly in its measured decode band: " + std::string(tier) +
                                            " ctx " + std::to_string(c.extent.context) + " lanes " +
                                            std::to_string(c.extent.lanes) + " dev " + std::string(c.device)).c_str());
            }
        }
        set_env("STRIX_INKLING_DECODE_SPLIT", "0");
        const auto off = parse_cli("fast", "cuda");
        require(!mini::mini_decode_split_in_regime(off.weights, "sm_120", {lo, 1U}, sealed_run(lo, lo - 256U), false),
                "STRIX_INKLING_DECODE_SPLIT=0 is the off switch in the band too");
        require(!mini::mini_decode_split_in_regime(parse_cli("fast", "cuda").weights, "sm_120", {lo, 1U},
                    mini::MiniPromptExecution{sealed_product, lo, lo - 256U, "cuda"}, false),
                "a run that spells no promotion key keeps the tier below (the sealed row binds through the key)");
        set_env("STRIX_INKLING_DECODE_SPLIT", nullptr);

        // The promotion key of the CUDA rows (request-sized capacity): spelled only with a known scope, and the same for
        // every request inside the band apart from its prompt coordinate (a sealed row binds the band, not a capacity).
        const std::string product = "sm_120:test|RTX PRO 6000|cu188|mem100|clk2600|cuda13000|drv58000";
        const std::string pack(64, 'a');
        const strix::profile::PromotionScope scope{product, pack, "cli", 1U};
        const mini::MiniPromptExecution keyed{product, lo, 2048U, "cuda", &scope};
        const auto decode_key = mini::mini_promotion_execution(keyed, mini::mini_decode_workload(keyed, {lo, 1U}));
        const auto prefill_key = mini::mini_promotion_execution(keyed, mini::mini_prompt_workload(keyed, lo - 256U));
        constexpr auto npos = std::string::npos;
        require(decode_key.find(" context=request lanes=1 chunk=request prefill_rows=0 decode_rows=1 ") != npos &&
                    decode_key.find("settings=pack=" + pack + "|route=cli|ranks=1") != npos,
                "the decode promotion key is request-sized and names the run scope");
        require(prefill_key.find(" context=request lanes=1 chunk=2048 prefill_rows=2048 decode_rows=0 ") != npos,
                "the prefill promotion key is request-sized (prompt + generation budget)");
        require(mini::mini_promotion_execution({product, lo, 2048U, "cuda"}, mini::mini_decode_workload(keyed, {lo, 1U}))
                    .empty(),
                "a run without a promotion scope spells no promotion key");
        // The command line's prefill chunk follows the prompt (min(configured, prompt)): a decode key leaves it out.
        const mini::MiniPromptExecution longer{product, hi, 8192U, "cuda", &scope};
        const auto longer_key = mini::mini_promotion_execution(longer, mini::mini_decode_workload(longer, {hi, 1U}));
        require(!longer_key.empty() && longer_key.substr(longer_key.find(" context=")) ==
                                           decode_key.substr(decode_key.find(" context=")),
                "requests of another length share the key apart from the prompt coordinate");
        require(!mini::mini_decode_split_in_regime(parse_cli("exact", "cuda").weights, "sm_120", {lo, 1U}, keyed, false),
                "EXACT never runs the split with a promotion key either");
        set_image_env("1");
    }
    selection.arguments[3] = "hip";
    selection.arguments.back() = "fast";
    for (const char* backend : {"hip", "cuda"}) {
        selection.arguments[3] = backend;
        loaded.reset();
        require(factory->create(selection) && loaded && loaded->weight_options.qualify == nullptr,
                "unset SP must preserve incumbent server admission");
        for (const char* policy : {"weights.attention_head.sp2@1", "weights.attention_head.sp3@1",
                                   "weights.attention_head.sp4@1"}) {
            selection.arguments.insert(selection.arguments.end(), {"--qualify-weights", policy});
            loaded.reset();
            require(refuses([&] { (void)factory->create(selection); }, "refused: loader not present") && !loaded,
                    "explicit SP must refuse before starting the server backend");
            selection.arguments.resize(selection.arguments.size() - 2U);
        }
    }
    selection.arguments[3] = "hip";
    selection.arguments.emplace_back("--qualify-q8");
    std::ostringstream receipt;
    factory->inspect(selection, receipt);
    require(receipt.str().find("weight_storage gguf.q8_0@1 weight_status unqualified") != std::string::npos,
            "inspect keeps the incumbent device-independent Q8 qualification receipt");
    selection.arguments.pop_back();
    set_w4a4_env("mse");
    selection.arguments[3] = "hip";
    selection.arguments.back() = "fast";
    loaded.reset();
    require(refuses([&] { (void)parse_cli("fast", "hip"); }, "CUDA only") &&
            refuses([&] { (void)factory->create(selection); }, "CUDA only") && !loaded,
            "CLI and server must refuse the same HIP W4A4 class before loading");

    set_w4a4_env(nullptr);
    set_expert_env("1");
    require(refuses([&] { (void)parse_cli("fast", "cuda", {"--tokenize", "input.txt"}); }, consumer_error),
            "tokenize-only CLI must refuse the narrow image");
    require(refuses([&] {
        (void)parse_cli("exact", "cuda", {"--gate-manifest", "windows.tsv", "--gate-out", "out", "--gate-arm", "NULL",
                                "--gate-rows", "2", "--gate-mode", "decode", "--gate-order-null", "--no-step-graph"});
    }, exact_error), "the evaluation-order null must use the checkpoint image");
    const auto cuda_route = [](const mini::cli::Options& options) {
        return mini::cli::resolve_cuda_step_route(options, {}, strix::weight::kBf16WeightStorage, false);
    };
    for (const char* value : {"1", "optimal21"}) {
        set_expert_env(value);
        const auto candidate = parse_cli("fast", "cuda", {"1", "--generate", "2", "--speculation", "off"});
        require(cuda_route(candidate).program && mini::mini_experts_nvfp4(candidate.tier),
                "CUDA step program must admit the same narrow image as resident decode");
    }
    // The auto speculation row takes the verifying route (resident replay), which keeps the narrow image.
    const auto automatic = parse_cli("fast", "cuda");
    require(!cuda_route(automatic).program && mini::mini_experts_nvfp4(automatic.tier),
            "CUDA auto speculation must take the resident replay with the narrow image");
    const auto resident = parse_cli("fast", "cuda", {"1", "--generate", "2", "--no-step-graph"});
    require(!cuda_route(resident).program && mini::mini_experts_nvfp4(resident.tier),
            "CUDA resident replay must keep the explicit narrow image");
    set_expert_env(nullptr);
    namespace lp = strix::lowprec;
    for (const char* backend : {"hip", "cuda"}) {
        selection.arguments[3] = backend;
        for (const char* tier : {"exact", "turbo"}) {
            const PresetEnvRestore restore_tier;  // a TURBO case's tier-default exports end with it
            selection.arguments.back() = tier;
            for (const auto mode : {lp::HipGroupedFp16::off, lp::HipGroupedFp16::preweighted,
                                    lp::HipGroupedFp16::postweighted}) {
                set_env(lp::kHipGroupedFp16Lever.env.data(), lp::hip_grouped_fp16_value(mode).data());
                auto cli = parse_cli(tier, backend);
                std::ostringstream fp16_receipt;
                const auto request = lp::request_hip_grouped_fp16(cli.tier, backend, fp16_receipt);
                const auto expected = std::string_view(tier) == "turbo" && std::string_view(backend) == "hip"
                    ? mode : lp::HipGroupedFp16::off;
                loaded.reset();
                require(factory->create(selection) && loaded && loaded->hip_moe_fp16 == request && request == expected,
                        "CLI and server admit the same FP16 MoE policy");
            }
        }
    }
    set_env(lp::kHipGroupedFp16Lever.env.data(), nullptr);
    std::cout << "inkling2-mini-profile-parity: ok\n";
}

// The native column the registry preset forwards for a served --profile (models/inkling2-mini.toml [presets.*]):
// TURBO forwards the engine's TURBO column on every backend.
strix::profile::Name served_native_tier(std::string_view tier_name, std::string_view backend) {
    static_cast<void>(backend);
    namespace presets = strix::model_data::inkling2_mini::presets;
    return strix::profile::parse(tier_name == "exact" ? presets::exact::levers
                                 : tier_name == "fast" ? presets::fast::levers
                                                       : presets::turbo::levers);
}

void wiring(const char* root, const char* backend, bool qualify_q8, bool sample_capable = false,
            W4a4 w4a4 = W4a4::bf16, std::string_view tier_name = "fast", bool image = false, bool round_fold = false,
            bool cli_route = false, ServedShape shape = {}, bool controller_one_plane = false,
            bool projected_bias = true, bool screened_head = true) {
    const PresetEnvRestore restore_wiring;
    sv::ServiceFactories factories;
    bool created = false;
    // The fixture's projected-bias submissions: set only once the served requests have run, so a report taken before
    // the server stops reads 0.
    std::uint64_t served_dispatches = 0;
    const auto create = [&](const mini::MiniServeOptions& options) {
        require(options.checkpoint == "MODEL.safetensors", "checkpoint did not reach native adapter");
        // The served prefill runs the operand class the profile resolved, never a class-less on/off.
        require(options.moe_w4a4 == w4a4, "W4A4 operand class did not reach native adapter");
        require(options.prepared_round_fold == round_fold, "prepared round fold did not reach native adapter");
        // What the served backend then runs: the CUDA preparation has no fold, so a requested fold is declined there and the
        // startup line must say so; the qualified HIP target admits it. Same admission and same name as the CLI and the gate.
        const bool hip = std::string_view(backend) == "hip";
        const bool effective = mini::mini_prepared_round_fold_admitted(hip, "gfx1151");
        require(effective == hip, "the effective round fold follows the backend");
        // The startup field comes from the function the native cohort prints it with, given the backend's admission result.
        require(std::string_view(mini::mini_round_fold_startup_field(
                                         options, {false, options.prepared_round_fold && effective})) ==
                    (!round_fold ? "off" : hip ? "on" : "declined"),
                "the served round fold is reported by its effective state");
        // Injected admission results: a declined fold never reads as the requested bit.
        auto requested = options;
        requested.prepared_round_fold = true;
        require(std::string_view(mini::mini_round_fold_startup_field(requested, {false, false})) == "declined" &&
                    std::string_view(mini::mini_round_fold_startup_field(requested, {false, true})) == "on",
                "a requested fold the backend declines is reported declined");
        requested.prepared_round_fold = false;
        require(std::string_view(mini::mini_round_fold_startup_field(requested, {false, false})) == "off",
                "an unrequested fold is reported off");
        // The served prefill resolves the down-image lever like the CLI and the gate do: off unless selected explicitly.
        require(options.combine_image == image, "down-image selection did not reach native adapter");
        require(options.controller_one_plane == controller_one_plane, "controller plane value did not reach native adapter");
        // The served route lever (the builtin of every profile column): every server runs the command line's route unless
        // STRIX_INK_SERVED_CLI_ROUTE=0.
        const bool hip_backend = std::string_view(backend) == "hip";
        const char* route_env = ::strix::levers::raw("STRIX_INK_SERVED_CLI_ROUTE");
        const bool explicit_off = route_env != nullptr && std::string_view(route_env) == "0";
        const bool route = cli_route || !explicit_off;
        require(options.served_route_requested == route && options.served_cli_route == route,
                "served route lever: default on for every backend (explicit 0 off)");
        const auto field = mini::mini_served_route_startup_field(options);
        // Without a decoder the tail is the offered capacity; the startup line prints what the decoder admitted.
        require(!route || (field.find(" prefill_tail_offered " + std::to_string(options.prefill_tail) + ' ') != std::string::npos &&
                           mini::mini_served_route_startup_field(options, 0U).find(" prefill_tail 0 ") != std::string::npos),
                "served route receipt: offered tail without a decoder, the decoder's admitted tail at startup");
        // The field names the lever decoder's decode form: the CUDA flags (HIP takes none).
        if (route && !hip_backend) {
            auto grouped = options;
            grouped.expert_batch_decode_flag = true;
            require(mini::mini_served_route_startup_field(grouped).starts_with(
                        "on qualification qualified moe_decode grouped "),
                    "served route receipt: a CUDA --expert-batch-decode lever decoder is named grouped");
        }
        require(route ? field.starts_with("on qualification qualified moe_decode packed ") : field == "off",
                "served route receipt: off or on with its qualification");
        const unsigned context = shape.context.value_or(8192U);
        require(options.context == context && options.slots == shape.slots.value_or(0U), "served shape options");
        if (!route) {
            // Without the lever the served shape is the held-back one, written out here from the rule the server had
            // before the lever existed: a 128-row chunk unless --prefill-rows, clamped to the context; lanes = --slots,
            // else the clamped 128 rows / --prefill-rows; no tail; held-back prompt token; grouped decode. The one change:
            // a chunk-invariant backend (CUDA) takes the command line's implicit chunk (8192 rows in every profile)
            // with the chunk ladder 8192 -> 2048 -> 128 (the largest that keeps the incumbent slots); HIP keeps 128
            // rows. The lane cap never follows the chunk.
            const unsigned incumbent = std::min(shape.prefill_rows.value_or(128U), context);
            const auto cli_rows = mini::mini_cli_prefill_rows(
                hip_backend ? mini::MiniPrefillBackend::hip : mini::MiniPrefillBackend::cuda, options.tier);
            const unsigned chunk =
                hip_backend ? incumbent : std::min(shape.prefill_rows.value_or(cli_rows), context);
            const unsigned lanes = shape.slots.value_or(0U) != 0U ? *shape.slots : incumbent;
            const unsigned fallback = shape.prefill_rows ? 0U
                : hip_backend                           ? 128U
                : mini::mini_cli_prefill_fallback_rows(mini::MiniPrefillBackend::cuda, options.tier);
            require(options.prefill_rows == chunk && mini::mini_serve_lane_rows(options) == lanes &&
                        options.prefill_tail == 0U && options.lane_rows == incumbent && options.lane_target == 0U &&
                        options.prefill_fallback_rows == fallback,
                    "lever off: held-back chunk (CUDA: the command line's), incumbent lane cap, no tail");
            // The load's candidates: an implicit CUDA chunk walks down to the incumbent 128 rows; one candidate else.
            const auto ladder = mini::mini_served_chunk_ladder(options.prefill_rows, options.prefill_fallback_rows);
            std::vector<std::uint32_t> expected{chunk};
            if (fallback != 0U && fallback < chunk) expected.push_back(fallback);
            if (fallback != 0U && 128U < expected.back()) expected.push_back(128U);
            require(std::ranges::equal(ladder.view(), expected), "lever off: served chunk candidates");
            // Beside a decoding lane the CUDA held-back route serves pieces of the incumbent 128 rows (bit-safe cuts of
            // the decoder's rule); HIP keeps its whole 128-row slices.
            const auto rule = mini::mini_prefill_piece_rule(hip_backend, false);
            const auto config = mini::mini_serve_scheduling(chunk, rule);
            require(config.prompt_slice == chunk && rule.cuttable() == !hip_backend &&
                        config.prompt_slice_decoding == (!hip_backend && chunk > 128U ? 128U : 0U) &&
                        config.max_draft == 0U && !config.context_draft,
                    "lever off: one admitted chunk alone, 128-row pieces beside a decoding lane (CUDA)");
            sv::validate_prompt_pieces(config, rule, chunk);
            // The CUDA device cohort's pieces (the shared long pieces) where the chunk is larger; never priced, one
            // decode round per piece (prompt share 0) where they bind; the short pieces keep the incumbent share.
            const auto wide = mini::mini_serve_scheduling(chunk, rule, mini::kMiniCudaServePieces);
            const bool long_pieces = !hip_backend && chunk > 1024U;
            require(mini::kMiniCudaServePieces.piece_rows == 1024U &&
                        wide.prompt_slice_decoding == (long_pieces ? 1024U : 0U) &&
                        wide.prompt_share == (long_pieces ? 0.0 : 1.0) && config.prompt_share == 1.0 &&
                        wide.prompt_gap_ms == 0.0 && config.prompt_gap_ms == 0.0 && !wide.trace_steps,
                    "lever off: 1024-row CUDA pieces beside a decoding lane, one decode round each, no gap pricing");
            sv::validate_prompt_pieces(wide, rule, chunk);
        } else {
            // With the lever: the command line's chunk and tail rule, emits-first; lanes = --slots, else an explicit
            // (clamped) --prefill-rows, else the served lane cap.
            const auto cli = mini::mini_prefill_schedule_from_env(hip_backend, options.tier);
            const unsigned chunk = std::min(shape.prefill_rows.value_or(cli.chunk), context);
            const bool automatic = hip_backend && !shape.slots && !shape.prefill_rows;
            const unsigned lanes = shape.slots.value_or(0U) != 0U ? *shape.slots
                                   : shape.prefill_rows                ? chunk
                                   : automatic                        ? 8U
                                                                      : mini::kMiniServeLaneRows;
            const auto rule = mini::mini_prefill_piece_rule(hip_backend, true);
            // The chunk ladder: an implicit chunk keeps the held-back ladder (HIP: the held-back 128 rows; CUDA: the
            // command line's fallback rows, then 128), whose smaller candidates run the held-back route (the lever runs
            // at the command line's chunk only). The automatic HIP plan keeps the larger chunk if one slot fits.
            const unsigned fallback = shape.prefill_rows ? 0U
                : hip_backend ? 128U
                : mini::mini_cli_prefill_fallback_rows(mini::MiniPrefillBackend::cuda, options.tier);
            require(options.prefill_rows == chunk && mini::mini_serve_lane_rows(options) == lanes &&
                        options.lane_target == (automatic ? 8U : 0U) &&
                        options.prefill_tail == mini::mini_prefill_tail_capacity(chunk, cli.tail_divisor, context) &&
                        (hip_backend || options.prefill_tail == 0U) && rule.cuttable() &&
                        options.prefill_fallback_rows == fallback &&
                        mini::mini_served_chunk_ladder(options.prefill_rows, options.prefill_fallback_rows).rows[0] ==
                            chunk,
                    "lever on: the command line's schedule (CUDA: no tail) at the first candidate, the served lane cap");
            // CUDA: the lever's prompts take the CUDA cut rule and the long pieces beside a decoding lane, as on the
            // held-back route (the device cohort's pieces follow the backend, not the route).
            if (!hip_backend) {
                const auto wide = mini::mini_serve_scheduling(chunk, rule, mini::kMiniCudaServePieces);
                require(rule.align == 32U && rule.short_rows == 32U &&
                            wide.prompt_slice_decoding == (chunk > 1024U ? 1024U : 0U),
                        "lever on, CUDA: 32-row cut rule and the 1024-row pieces");
                sv::validate_prompt_pieces(wide, rule, chunk);
            } else {
                // HIP: the command line's route takes the shared long pieces too (mini_serve_pieces), cut at the wave
                // tile above the key-split bound, one decode round per piece.
                const auto pieces = mini::mini_serve_pieces(true, true);
                const auto wide = mini::mini_serve_scheduling(chunk, rule, pieces);
                require(pieces.piece_rows == 1024U && pieces.prompt_share == 0.0 &&
                            mini::mini_serve_pieces(true, false).piece_rows == 128U &&
                            wide.prompt_slice_decoding == (chunk > 1024U ? 1024U : 0U) &&
                            wide.prompt_share == (chunk > 1024U ? 0.0 : 1.0),
                        "lever on, HIP: the 1024-row pieces on the command line's route, 128 rows held-back");
                sv::validate_prompt_pieces(wide, rule, chunk);
            }
        }
        // The served tier is the registry preset's native column for the requested --profile (models/inkling2-mini.toml:
        // TURBO: the engine's TURBO column on HIP, the FAST column elsewhere), resolved by the native command line's
        // resolver with the same lever classes.
        const auto native = served_native_tier(tier_name, backend);
        mini::MiniWeightOptions cli_weights;
        cli_weights.tier.profile = native;
        cli_weights.qualify_q8 = qualify_q8;
        const auto cli_tier = mini::resolve_mini_profile(cli_weights, true);
        require(options.tier == native && options.tier == cli_tier.profile &&
                    options.moe_w4a4 == mini::mini_moe_w4a4_class(cli_tier) &&
                    options.combine_image == mini::mini_combine_image(cli_tier) &&
                    options.prepared_round_fold == mini::mini_prepared_round_fold(cli_tier) &&
                    options.weight_options.qualify_q8 == qualify_q8,
                "served profile differs from the native command line's resolution of the same --profile");
        // The projected-bias attention lever resolves in the one shared resolver the CLI also reads.
        require(options.attn_projected_bias == projected_bias, "projected-bias lever did not reach native adapter");
        // The screened-head lever resolves in the same shared resolver (CLI = server) on both backends.
        require(options.screened_head == screened_head, "screened-head lever did not reach native adapter");
        const auto kind = std::string_view(backend) == "hip" ? strix::weight::Backend::hip : strix::weight::Backend::cuda;
        const strix::weight::WeightLoadScope scope{kind, {}, {}, {}, {}, {}};
        const auto weights = mini::resolve_mini_resident_weight_load(options.tier, options.weight_options, scope,
                                                                       {options.context, options.slots});
        created = true;
        // As the native cohort: an observer of the decoder's projected-bias submissions only with the lever selected.
        std::function<std::uint64_t()> observed;
        if (options.attn_projected_bias) observed = [&served_dispatches] { return served_dispatches; };
        return mini::MiniServeCohort{
            std::make_unique<FixtureCohort>(std::make_unique<FixtureDecoder>(sample_capable), 32U, 3U, 2U), weights,
            std::move(observed), 0U, sv::kMixedServiceShortPieces, options.served_cli_route};
    };
    mini::MiniServeBackends backends;
    if (std::string_view(backend) == "hip") backends.hip = create;
    else backends.cuda = create;
    mini::install_mini_service(factories, std::move(backends),
        [](const std::string&) {
            return letter_tokenizer(8);
        },
        [](const sv::Json& messages, const sv::Json&, const sv::Json& effort) {
            require(effort.as_string() == "none", "wrong chat effort");
            return "a" + messages.as_array().back().find("content")->as_string();
        });
    std::vector<std::string> strings{"strix-serve", "--model", "inkling2-mini", "--registry-root", root,
                                     "--checkpoint", "MODEL.safetensors", "--backend", backend,
                                     "--profile", std::string(tier_name), "--speculation", "off"};
    if (qualify_q8) strings.emplace_back("--qualify-q8");
    for (const auto& [flag, value] : {std::pair{"--prefill-rows", shape.prefill_rows}, std::pair{"--context", shape.context},
                                      std::pair{"--slots", shape.slots}}) {
        if (!value) continue;
        strings.emplace_back(flag);
        strings.emplace_back(std::to_string(*value));
    }
    if (controller_one_plane) strings.insert(strings.end(), {"--controller-planes", "1"});
    const auto run = [&](sv::ServeShell shell, std::ostream& out, std::ostream& error) {
        std::vector<char*> argv;
        for (auto& arg : strings) argv.push_back(arg.data());
        return isolated_run(static_cast<int>(argv.size()), argv.data(), factories, out, error, shell);
    };
    const auto inspect = [&] {
        std::ostringstream out, error;
        strings.emplace_back("--family-inspect");
        const auto rc = run({}, out, error);
        strings.pop_back();
        if (rc != 0) throw std::runtime_error(error.str());
        require(!created, "Inkling profile inspection should run without device work");
        const bool hip = std::string_view(backend) == "hip";
        // FAST binds the SP4 attention + head instance (sp4t-attn, the one-lane compact leg, 175..32,832 positions) on the served
        // request route at any slot count: one slot, explicit slots above one, or the automatic slot target.
        const char* route_env = ::strix::levers::raw("STRIX_INK_SERVED_CLI_ROUTE");
        const bool route_on = cli_route || route_env == nullptr || std::string_view(route_env) != "0";
        const bool cohort_route = route_on && (shape.slots.value_or(0U) > 1U || (!shape.prefill_rows && !shape.slots)) &&
                                  (!shape.context || *shape.context >= 175U);
        const auto expected = qualify_q8 ? "weight_storage gguf.q8_0@1 weight_status unqualified" :
            hip && (shape.slots == 1U || cohort_route) ? "weight_status pending-device"
                                                      : "weight_storage plain.bf16@1 weight_status pending";
        // The weight plan line is the FAST plan; the other tiers run the same wiring with their own plan.
        if (tier_name != "fast") return;
        if (out.str().find(expected) == std::string::npos) std::fprintf(stderr, "%s%s", out.str().c_str(), "\n");
        require(out.str().find(expected) != std::string::npos, "inspection weight plan differs from CLI plan");
        // The route line names the committed rows per regime (why the image stays BF16 on this backend).
        require(hip ? out.str().find(" weight_rows prefill=gate-only@gfx1151,decode=none") !=
                          std::string::npos
                    : out.str().find("weight_rows") == std::string::npos,
                "inspection does not name the committed per-regime rows");
        if (!hip || qualify_q8) return;
        std::ostringstream one, one_error;
        strings.insert(strings.end(), {"--slots", "1", "--family-inspect"});
        const auto one_rc = run({}, one, one_error);
        strings.resize(strings.size() - 3U);
        // FAST binds the SP4 attention + head instance (sp4t-attn, one lane, 175..32,832 positions) at the native load: a one-slot
        // instance defers its pack admission to the device; one whose whole extent lies below the band reports BF16.
        const bool below_bands = shape.context && *shape.context < 175U;
        const auto* one_expected = below_bands ? "weight_storage plain.bf16@1 weight_status pending"
                                               : "weight_status pending-device";
        if (one.str().find(one_expected) == std::string::npos)
            std::fprintf(stderr, "%s%s%s", one.str().c_str(), one_error.str().c_str(), "\n");
        require(one_rc == 0 && !created && one.str().find(one_expected) != std::string::npos,
                "one-slot FAST inspection defers the SP4 attention + head instance to the native load");
    };
    inspect();

    for (const auto* field : {"--dspark", "--speculation", "--no-weight-q8"}) {
        if (std::string_view(field) == "--no-weight-q8" && !qualify_q8) continue;
        std::ostringstream out, error;
        strings.emplace_back(field);
        if (std::string_view(field) == "--speculation") strings.emplace_back("lookup");
        const auto expected = std::string_view(field) == "--no-weight-q8" ? "--qualify-q8" : field;
        require(run({}, out, error) == 2 && !created && error.str().find(expected) != std::string::npos,
                "unsupported or conflicting option did not fail before native load");
        if (std::string_view(field) == "--speculation") strings.pop_back();
        strings.pop_back();
    }
    // Served speculation (kMiniSpeculation, explicit --speculation auto here): admitted on HIP (one-lane verify windows)
    // and on CUDA (the shared lone-lane speculator), named in the startup line before any device work.
    {
        std::ostringstream out, error;
        strings.insert(strings.end(), {"--speculation", "auto", "--family-inspect"});
        const auto rc = run({}, out, error);
        strings.resize(strings.size() - 3U);
        if (rc != 0 || out.str().find(" speculation auto") == std::string::npos)
            std::fprintf(stderr, "%s%s%s", out.str().c_str(), error.str().c_str(), "\n");
        require(rc == 0 && !created &&
                    out.str().find(" speculation auto") != std::string::npos,
                "served speculation: auto admitted on HIP and CUDA, before any device work");
        // The row default (auto in every tier) resolves as the explicit flag does; an explicit off wins over it.
        std::ostringstream row_out, row_error;
        const auto flag = std::ranges::find(strings, std::string("--speculation"));
        const auto at = flag - strings.begin();
        strings.erase(flag, flag + 2);  // the shared argument list pins --speculation off
        strings.emplace_back("--family-inspect");
        const auto row_rc = run({}, row_out, row_error);
        strings.pop_back();
        strings.insert(strings.begin() + at, {"--speculation", "off"});
        require(row_rc == 0 && row_out.str().find(" speculation auto") != std::string::npos,
                "served speculation: the row default resolves auto like the command line");
        std::ostringstream off_out, off_error;
        strings.insert(strings.end(), {"--speculation", "off", "--family-inspect"});
        const auto off_rc = run({}, off_out, off_error);
        strings.resize(strings.size() - 3U);
        require(off_rc == 0 && off_out.str().find(" speculation off") != std::string::npos,
                "served speculation: an explicit off wins over the row");
    }
    // Both backends accept an explicit decode form and reject contradictory requests before native load.
    for (const auto* flag : {"--packed-decode", "--expert-batch-decode"}) {
        std::ostringstream out, error;
        strings.insert(strings.end(), {flag, "--family-inspect"});
        const auto rc = run({}, out, error);
        strings.resize(strings.size() - 2U);
        require(rc == 0 && !created, "the server refused an explicit decode form");
    }
    {
        std::ostringstream out, error;
        strings.insert(strings.end(), {"--packed-decode", "--expert-batch-decode"});
        const auto rc = run({}, out, error);
        strings.resize(strings.size() - 2U);
        require(rc == 2 && !created &&
                    error.str().find("are exclusive") != std::string::npos,
                "both decode form flags did not fail before native load");
    }
    {
        std::ostringstream out, error;
        strings.insert(strings.end(), {"--decode-by-slots", "--expert-batch-decode", "--family-inspect"});
        const auto rc = run({}, out, error);
        strings.resize(strings.size() - 3U);
        require(rc == 0 && !created, "explicit decode form must win over the slot rule");
    }
    for (const auto* value : {"0", "250.5", "250ms", "-1", "nan", "inf"}) {
        std::ostringstream out, error;
        strings.insert(strings.end(), {"--prefill-gap-ms", value, "--family-inspect"});
        const auto rc = run({}, out, error);
        strings.resize(strings.size() - 3U);
        const auto text = std::string_view(value);
        const bool valid = text == "0" || text == "250.5";
        require(!created && (valid ? rc == 0 : rc == 2 && error.str().find("--prefill-gap-ms") != std::string::npos),
                "prefill gap must parse as one finite nonnegative number before native load");
    }
    // The block-candidate switch through the production start-up parser (the tier under test; EXACT refuses sampled
    // verification with its own reason, as in mini_block_drafter_test): an explicit OFF starts,
    // every other value is refused before native load with the same reason as the CLI.
    for (const auto& [value, reason] : std::initializer_list<std::pair<const char*, const char*>>{
             {"off", ""},
             {"dflash2:8:greedy", "native forward and verify identity are not bound"},
             {"dflash2:8:sampled", tier_name == "exact" ? "EXACT permits only greedy-identical verification"
                                                        : "sampled rejection hook unqualified and unbound"},
             {"dflash2:7:greedy", "requires block 8"}}) {
        std::ostringstream out, error;
        strings.emplace_back("--block-drafter");
        strings.emplace_back(value);
        strings.emplace_back("--family-inspect");
        const auto rc = run({}, out, error);
        strings.resize(strings.size() - 3U);
        if (*reason == '\0') require(rc == 0 && !created, "explicit --block-drafter off did not start");
        else require(rc == 2 && !created && error.str().find(reason) != std::string::npos,
                     "--block-drafter value was not refused with its reason before native load");
    }
    // One strix-serve process serves one worker. An explicit replica placement resolves the model's two-device form, which only
    // strix-router executes: with real model arguments (a checkpoint) the shell refuses before the adapter validates or
    // creates anything. This is the documented standalone entry point (the `strix` CLI has no Inkling route).
    {
        std::ostringstream out, error;
        strings.emplace_back("--device-count");
        strings.emplace_back("2");
        strings.emplace_back("--placement");
        strings.emplace_back("replica");
        require(run({}, out, error) == 2 && !created && error.str().find("runs behind strix-router") != std::string::npos,
                "two-device Inkling launch with a checkpoint was not refused by strix-serve");
        strings.resize(strings.size() - 4U);
        // The same query inspected (no model arguments) reports the replica placement and its executor.
        std::vector<std::string> inspection{"strix-serve", "--model", "inkling2-mini", "--registry-root", root,
                                            "--device-count", "2", "--placement", "replica", "--print-effective-config"};
        std::vector<char*> argv;
        for (auto& arg : inspection) argv.push_back(arg.data());
        std::ostringstream inspected, inspect_error;
        require(isolated_run(static_cast<int>(argv.size()), argv.data(), factories, inspected, inspect_error, sv::ServeShell{}) == 0 &&
                inspected.str().find("\"form\":\"replica\"") != std::string::npos &&
                inspected.str().find("\"executed_by\":\"router\"") != std::string::npos && !created,
                "two-device Inkling inspection did not report the replica placement");
    }
    sv::ServeShell shell;
    shell.serve = [qualify_q8, sample_capable, tier_name, cli_route, backend, &served_dispatches](
                      const sv::HttpServerConfig&, sv::HttpHandler handle, sv::SessionRuntime& owner) {
        std::exception_ptr failure;
        std::thread control([&] { try { owner.run(); } catch (...) { failure = std::current_exception(); } });
        try {
            sv::HttpRequest req;
            req.method = "GET";
            req.target = req.path = "/api/status";
            Writer status;
            handle(req, status);
            const auto replica = sv::replica_state_from_status(status.body);
            require(status.status == 200 && replica && replica->healthy && replica->capacity.slots_total == 2,
                    "Inkling replica capacity missing");
            req.target = req.path = "/v1/capabilities";
            Writer capabilities;
            handle(req, capabilities);
            const auto effective = sv::parse_json(capabilities.body);
            const auto* profile = effective.find("profile");
            const auto* weights = effective.find("weight_load");
            require(capabilities.status == 200 && profile && profile->as_string() == mini::mini_profile_name(served_native_tier(tier_name, backend)) && weights &&
                    (tier_name != "fast" ||  // the FAST plan; the other tiers carry their own weight plan
                     (weights->find("storage")->as_string() == (qualify_q8 ? "gguf.q8_0" : "plain.bf16") &&
                      weights->find("status")->as_string() == (qualify_q8 ? "unqualified" : "pending"))),
                    "Inkling capability response does not match the loaded plan");
            // The served route lever: absent without a request (the held-back route), else requested / admitted /
            // qualification of the admitted route. Every backend requests the column (on unless an explicit 0).
            const auto* route = effective.find("served_route");
            const char* route_env = ::strix::levers::raw("STRIX_INK_SERVED_CLI_ROUTE");
            const bool explicit_off = route_env != nullptr && std::string_view(route_env) == "0";
            const bool admitted = cli_route || !explicit_off;
            const bool route_ok =
                (route != nullptr) == admitted &&
                (!route || (route->find("requested")->as_bool() && route->find("admitted")->as_bool() == admitted &&
                            route->find("qualification")->as_string() == (admitted ? "qualified" : "n/a")));
            require(route_ok, "Inkling capability response misreports the served route lever");
            const auto* sampling = effective.find("sampling");
            const auto* temperature = sampling ? sampling->find("positive_temperature") : nullptr;
            require(temperature && temperature->as_string() == (sample_capable ? "sample" : "reject"),
                    "Inkling capability response advertised the wrong sampling mode");
            const auto* defaults = sampling->find("defaults");
            const auto* temp_default = defaults ? defaults->find("temperature") : nullptr;
            const auto* temp_value = temp_default ? temp_default->find("value") : nullptr;
            require(temp_value && temp_value->as_double() == (sample_capable ? 1.0 : 0.0),
                    "Inkling advertises the checkpoint's omitted-temperature default when sampling can run");
            req.method = "POST";
            req.target = req.path = "/v1/chat/completions";
            req.body = sample_request;
            Writer sample;
            handle(req, sample);
            require_sample_reply(sample.status, sample.body, sample_capable);
            req.body = R"({"messages":[{"role":"user","content":"a"}],"max_tokens":2,"dspark":"draft.safetensors"})";
            Writer draft;
            handle(req, draft);
            require(draft.status == 400 && draft.body.find("dspark") != std::string::npos,
                    "greedy-only cohort accepted a DSpark request");
            req.body = R"({"messages":[{"role":"user","content":"a"}],"max_tokens":3,"temperature":0})";
            Writer completion;
            handle(req, completion);
            require(completion.status == 200 && completion.body.find("\"content\":\"bab\"") != std::string::npos,
                    "chat reply missing fixture ids");
            req.body = R"({"messages":[{"role":"user","content":"b"}],"max_tokens":2,"stream":true})";
            Writer streaming;
            handle(req, streaming);
            require(streaming.status == 200 && streaming.ended && streaming.body.find("data: [DONE]") != std::string::npos,
                    "shared SSE did not complete");
            if (sample_capable)
                require(streaming.body.find("\"sampling_effective\":\"sample\"") != std::string::npos,
                        "Inkling omitted temperature did not sample");
            served_dispatches = 5U;
        } catch (...) {
            owner.shutdown();
            control.join();
            throw;
        }
        owner.shutdown();
        control.join();
        if (failure) std::rethrow_exception(failure);
    };
    std::ostringstream out, error, report;
    auto* const console = std::cerr.rdbuf(report.rdbuf());
    int rc = 1;
    try {
        rc = run(shell, out, error);
    } catch (...) {
        std::cerr.rdbuf(console);
        throw;
    }
    std::cerr.rdbuf(console);
    if (rc != 0) throw std::runtime_error(error.str());
    require(created, "selected backend was not constructed");
    // With the lever selected the server reports the command line's projected-bias line once, when it stops (after the
    // served requests: 5 here, never the 0 of startup); without it, no such line.
    const auto line = mini::mini_projected_bias_dispatches_line(5U) + '\n';
    const auto text = report.str();
    const auto first = text.find("Inkling attn_projected_bias dispatches");
    require(projected_bias ? first != std::string::npos && text.compare(first, line.size(), line) == 0 &&
                                 text.find("Inkling attn_projected_bias dispatches", first + 1U) == std::string::npos
                           : first == std::string::npos,
            "the served projected-bias observation differs from the lever state");
    // The socket startup re-creates the service with its own arguments (default shape).
    if (!qualify_q8 && !shape.prefill_rows && !shape.context && !shape.slots && tier_name == "fast" &&
        (std::string_view(backend) == "hip" || sample_capable)) {
        const auto* factory = factories.find("inkling2");
        require(factory != nullptr, "Inkling service factory was not registered");
        socket_startup(*factory, backend, sample_capable);
    }
}

// A selected W4A4 class on the HIP backend (no W4A4 tile there) is refused before any device work: the server never
// starts a BF16 run whose startup line reports the class.
void hip_refuses(const char* root, W4a4 selected) {
    sv::ServiceFactories factories;
    bool created = false;
    mini::MiniServeBackends backends;
    backends.hip = [&](const mini::MiniServeOptions&) -> mini::MiniServeCohort {
        created = true;
        throw std::logic_error("HIP adapter constructed for a W4A4 class");
    };
    mini::install_mini_service(factories, std::move(backends),
        [](const std::string&) {
            return letter_tokenizer(2);
        },
        [](const sv::Json&, const sv::Json&, const sv::Json&) { return std::string("a"); });
    const char* args[]{"strix-serve", "--model", "inkling2-mini", "--registry-root", root,
                       "--checkpoint", "MODEL.safetensors", "--backend", "hip",
                       "--profile", "fast", "--speculation", "off"};
    std::vector<std::string> strings(std::begin(args), std::end(args));
    std::vector<char*> argv;
    for (auto& arg : strings) argv.push_back(arg.data());
    std::ostringstream out, error;
    const auto rc = isolated_run(static_cast<int>(argv.size()), argv.data(), factories, out, error, sv::ServeShell{});
    require(rc != 0 && !created, "HIP served a selected W4A4 class");
    require(error.str().find(strix::moe_core::grouped_w4a4::identity(selected)) != std::string::npos &&
                error.str().find("CUDA only") != std::string::npos,
            "HIP refusal does not name the W4A4 class");
}
void test_resident_screen_identity() {
    using strix::serve::ResidentHeadScreenPolicy;
    constexpr ResidentHeadScreenPolicy policy{.require_matching_screen = true};
    static_assert(policy.screen_matches(false, false, false));
    static_assert(!policy.screen_matches(true, false, false));
    static_assert(!policy.screen_matches(false, true, true));
    static_assert(!policy.screen_matches(false, true, false));
    static_assert(ResidentHeadScreenPolicy{}.screen_matches(false, true, true));
    for (unsigned width = 1U; width <= 64U; ++width) {
        for (const bool sampled_neighbor : {false, true}) {
            const bool tensor = mini::mini_served_pass_screened(true, sampled_neighbor,
                !policy.screen_matches(false, true, true), width, width, 64U);
            const bool bf16 = mini::mini_served_pass_screened(true, sampled_neighbor,
                !policy.screen_matches(false, false, false), width, width, 64U);
            require(!tensor && bf16 == (width > 1U && !sampled_neighbor), "served screens keep one head reduction");
        }
    }
}

// Zero-flag served FAST on HIP: the options strix-serve hands to the HIP cohort carry no grouped MoE (the startup row
// cannot match before the device is bound); the load-time binding with the bound device (mini_bind_hip_startup_device,
// as make_mini_hip_cohort and the HIP command line call it) turns on the grouped MoE FAST default on gfx1151, keeps it
// off on another device and in EXACT, and an explicit route/MoE override declines it with the strix-decline/v1 line.
void served_zero_flag_grouped_moe(const char* root) {
    for (const char* tier : {"fast", "turbo", "exact"}) {
        sv::ServiceFactories factories;
        std::optional<mini::MiniServeOptions> served;
        mini::MiniServeBackends backends;
        backends.hip = [&](const mini::MiniServeOptions& options) -> mini::MiniServeCohort {
            served = options;
            throw std::runtime_error("zero-flag served options captured");
        };
        mini::install_mini_service(factories, std::move(backends),
            [](const std::string&) { return letter_tokenizer(2); },
            [](const sv::Json&, const sv::Json&, const sv::Json&) { return std::string("a"); });
        std::vector<std::string> strings{"strix-serve", "--model", "inkling2-mini", "--registry-root", root,
                                         "--checkpoint", "MODEL.safetensors", "--backend", "hip", "--profile", tier};
        std::vector<char*> argv;
        for (auto& arg : strings) argv.push_back(arg.data());
        std::ostringstream out, error;
        (void)isolated_run(static_cast<int>(argv.size()), argv.data(), factories, out, error, sv::ServeShell{});
        require(served.has_value(), (std::string("zero-flag HIP serve did not reach the cohort factory: ") + error.str()).c_str());
        require(!served->wide_grouped_moe, "the front-end resolution cannot bind a startup row before the device");
        const bool lossy = std::string_view(tier) != "exact";
        auto bound = *served;
        std::ostringstream log;
        const auto resolution = mini::mini_bind_hip_startup_device(bound, "gfx1151", log);
        require(bound.wide_grouped_moe == lossy,
                (std::string("zero-flag served HIP gfx1151 grouped MoE default at load: ") + tier).c_str());
        const auto* entry = resolution.find(mini::kMiniWideGroupedMoe);
        require(entry != nullptr && (entry->value == "1") == lossy, "load resolution names the grouped MoE cell");
        std::printf("strix-served-zero-flag %s gfx1151 wide_grouped_moe=%d%s", tier, bound.wide_grouped_moe ? 1 : 0, "\n");
        auto other = *served;
        (void)mini::mini_bind_hip_startup_device(other, "gfx1150", log);
        require(!other.wide_grouped_moe, "another HIP device keeps packed R1");
        if (!lossy) continue;
        auto overridden = *served;
        overridden.route_prune = true;
        std::ostringstream declined;
        (void)mini::mini_bind_hip_startup_device(overridden, "gfx1151", declined);
        require(!overridden.wide_grouped_moe && declined.str().find("strix-hip-moe-default identity=packed-r1 decline=fast default declined") !=
                    std::string::npos,
                "an explicit override declines the grouped MoE default with a printed line");
        // The pretile half then runs on the same decision (resolve_hip_grouped_switch with the profile default).
        const auto decision = strix::serve::resolve_hip_grouped_switch(bound.wide_grouped_moe, nullptr,
            {.backend = "hip", .grouped_device = true, .packed_route = true});
        require(decision.grouped && decision.identity == "grouped-bf16", "served default reaches the grouped switch");
    }
}

void test_packed_head_role_arbitration() {
    namespace profile = strix::profile;
    using strix::lowprec::TensorWeight;
    constexpr auto sp4 = strix::weight::kSP4TWeightStorage;
    constexpr auto bf16 = strix::weight::kBf16WeightStorage;
    const auto head = profile::resolve_resident_weight_roles({.head = TensorWeight::w6_group32}, {sp4, sp4}, true);
    require(head.head_replaced && !head.attention_replaced && head.compact.head == bf16 &&
            head.compact.attention == sp4 && head.has_compact(), "W6 head retains inherited SP4 attention");
    const auto attention = profile::resolve_resident_weight_roles(
        {.qkvr = TensorWeight::w6_group32, .wo = TensorWeight::w6_group32}, {sp4, sp4, sp4}, true);
    require(!attention.head_replaced && attention.attention_replaced && attention.gate_replaced &&
            attention.compact.head == sp4 && attention.compact.attention == bf16 && attention.compact.gate == bf16,
            "W6 attention retains inherited SP4 head");
    const auto both = profile::resolve_resident_weight_roles(
        {.head = TensorWeight::w6_group32, .qkvr = TensorWeight::w6_group32, .wo = TensorWeight::w6_group32},
        {sp4, sp4}, true);
    require(both.head_replaced && both.attention_replaced && !both.has_compact(),
            "a wholly replaced inherited pack is unnecessary");
    bool refused = false;
    try {
        (void)profile::resolve_resident_weight_roles({.head = TensorWeight::int8_row}, {sp4, sp4}, false);
    } catch (const std::invalid_argument& error) {
        refused = std::string_view(error.what()).find("head") != std::string_view::npos;
    }
    require(refused, "explicit alternatives identify the conflicting role");

    mini::MiniWeightOptions options;
    options.tier.profile = profile::Name::turbo;
    options.tier.env = [](const char* key) -> const char* {
        const std::string_view flag(key);
        return flag == "STRIX_INK_W6_HEAD" || flag == "STRIX_INK_W6_ATTENTION" ? "1" : nullptr;
    };
    auto tier = profile::resolve(mini::kMiniProfile, options.tier);
    for (auto& entry : tier.entries) {
        if (entry.lever->name != mini::kMiniLowBitHead) continue;
        entry.value = "sp4t-attn";
        entry.status = profile::Status::set;
    }
    mini::apply_mini_lowbit_head(options, tier, true);
    require(!options.qualify && !options.governed_sp4 && !options.qualify_decode_only,
            "TURBO W6 head and attention start without the inherited SP4 pack");
}

// The incumbent served lane policy (main before the measured cohort route): the oracle the CUDA server must keep.
// A discovered drafter never takes the served block route; served block and model-only only for a named drafter.
sv::ServedLanePolicy incumbent_served_lane_policy(bool hip, const strix::spec::ResolvedDrafter& block,
                                                  std::uint32_t slots, bool wide_enabled, bool exact, bool sidecar) {
    const bool named = block.enabled() && block.source == strix::spec::DrafterSource::explicit_file;
    const bool automatic = block.enabled() && strix::spec::is_auto_drafter(block.source);
    const bool explicit_round = sv::explicit_block_rounds_requested(named, slots);
    const bool wide_named = named && sv::wide_cohort_admits(slots, wide_enabled);
    const bool proposer = !exact && slots > 1U &&
        strix::envcfg::flag("STRIX_SERVE_ROUND_PROPOSER", true, strix::EnvFlagMatch::exact);
    const bool automatic_round = automatic || (proposer && !named && sidecar);
    const bool mixed = sv::mixed_rounds_enabled(automatic_round || explicit_round || wide_named);
    auto cost_policy = sv::LaneCostPolicy::legacy;
    if (automatic_round) {
        const auto requested = strix::envcfg::number<unsigned>("STRIX_SERVE_LANE_COST_GATE", 1U, 0U, 1U);
        cost_policy = requested == 0U ? sv::LaneCostPolicy::off
                                      : exact ? sv::LaneCostPolicy::exact : sv::LaneCostPolicy::measured;
    }
    const bool round_proposer = mixed && proposer && automatic_round && cost_policy == sv::LaneCostPolicy::measured;
    const auto candidate = automatic ? (hip ? 8U : 64U) : slots;
    const auto live = !mixed ? 1U : round_proposer ? slots : std::min(slots, sv::lane_speculation_max_live(candidate));
    const bool served_block = strix::spec::served_block_verify_enabled(named);
    return {.max_live = live, .served_block = served_block, .model_only = served_block && named,
            .native_block_round = live > 1U && (automatic_round || explicit_round), .automatic_block = automatic,
            .wide_named_block = wide_named, .exact_schedule = exact, .cost_policy = cost_policy,
            .round_proposer = round_proposer};
}

bool same_lane_policy(const sv::ServedLanePolicy& a, const sv::ServedLanePolicy& b) {
    return a.max_live == b.max_live && a.served_block == b.served_block && a.model_only == b.model_only &&
           a.native_block_round == b.native_block_round && a.automatic_block == b.automatic_block &&
           a.wide_named_block == b.wide_named_block && a.exact_schedule == b.exact_schedule &&
           a.cost_policy == b.cost_policy && a.round_proposer == b.round_proposer &&
           a.admission_first == b.admission_first;
}

// CUDA zero-flag FAST/TURBO serve: the route, the lane policy, the startup chain calibration gate and the floor
// resolve as the incumbent server did; HIP keeps the measured cohort route and the floor.
void cuda_served_route_incumbent() {
    namespace spec = strix::spec;
    constexpr const char* switches[] = {"STRIX_SERVE_MIXED_ROUNDS", "STRIX_SERVE_LANE_SPEC_MAX_LIVE",
        "STRIX_SERVE_EXPLICIT_BLOCK_ROUNDS", "STRIX_SERVE_LANE_COST_GATE", "STRIX_SERVE_ROUND_PROPOSER",
        "STRIX_SERVE_BLOCK_ROUTE", "STRIX_SERVE_SPEC_FLOOR", "STRIX_SERVE_SCHEDULED_SPECULATION",
        "STRIX_SERVE_WIDE_VERIFY"};
    for (const auto* name : switches) set_env(name, nullptr);
    const spec::ResolvedDrafter absent{{}, spec::DrafterSource::absent, {}};
    const spec::ResolvedDrafter discovered{"dflash2", spec::DrafterSource::beside_model, {}};
    const spec::ResolvedDrafter sibling{"dflash2", spec::DrafterSource::sibling_directory, {}};
    const spec::ResolvedDrafter named{"dflash2", spec::DrafterSource::explicit_file, {}};
    const auto served_route = [](const spec::ResolvedDrafter& block, bool hip, bool production) {
        return spec::resolve_block_route(block, production, mini::mini_resident_block_default(hip),
                                         mini::mini_served_measured_cohort(hip));
    };
    require(!mini::mini_served_measured_cohort(false) && mini::mini_served_measured_cohort(true),
            "the measured cohort route is bound on the HIP server only");
    for (const auto* block : {&absent, &discovered, &sibling, &named}) {
        const bool is_named = block->source == spec::DrafterSource::explicit_file;
        const bool installed = block->enabled() && spec::is_auto_drafter(block->source);
        const auto cuda = served_route(*block, false, true);
        if (installed) {
            // rf_cudac1: an installed drafter has no incumbent route; it takes the measured cohort route (resident
            // block, model-only) = the cs + floor0 route (C1 decode 95.5 vs 68.9 tok/s as a chain arm, same ids).
            require(cuda == spec::resolve_block_route(*block, true, true, true) && cuda.measured_cohort &&
                        cuda.resident == spec::served_block_verify_enabled(true) && cuda.model_only == cuda.resident &&
                        !cuda.legacy_named,
                    "CUDA serve: an installed drafter takes the measured cohort route, never a chain arm by default");
            // EXACT stays on the incumbent branch.
            require(served_route(*block, false, false) == spec::resolve_block_route(*block, false, true) &&
                        !served_route(*block, false, false).resident,
                    "CUDA EXACT keeps the incumbent route for an installed drafter");
        } else {
            // CUDA: the production tiers resolve the incumbent route (= the EXACT branch).
            require(cuda == spec::resolve_block_route(*block, false, true) && !cuda.measured_cohort &&
                        cuda.model_only == (block->enabled() && is_named && cuda.resident),
                    "CUDA serve keeps the named-only served block route for a named drafter");
        }
        // HIP: unchanged against the measured cohort binding (75141c6122).
        require(served_route(*block, true, true) == spec::resolve_block_route(*block, true, false),
                "HIP serve keeps the measured cohort route");
        for (const bool exact : {false, true}) {
            for (const bool wide : {false, true}) {
                for (const bool sidecar : {false, true}) {
                    for (const auto slots : {1U, 2U, 4U, 8U, 16U, 32U, 63U, 64U, 128U}) {
                        const auto policy = sv::resolve_served_lane_policy(false, *block,
                            served_route(*block, false, !exact), slots, wide, exact, sidecar);
                        if (installed && !exact) {
                            // The cs + floor0 lane policy: the measured cohort route resolved as on d7d79ed187.
                            require(same_lane_policy(policy, sv::resolve_served_lane_policy(false, *block,
                                        spec::resolve_block_route(*block, true, true, true), slots, wide, exact,
                                        sidecar)),
                                    "CUDA served lane policy of an installed drafter = the measured cohort route");
                            continue;
                        }
                        require(same_lane_policy(policy,
                                    incumbent_served_lane_policy(false, *block, slots, wide, exact, sidecar)),
                                "CUDA served lane policy equals the incumbent at every slot count");
                        // The startup chain calibration needs model_only off (lane_speculation calibrate_lane_depth).
                        require(is_named || !policy.model_only,
                                "CUDA without an installed drafter: model-only stays off, the chain calibration runs");
                    }
                }
            }
        }
    }
    // An explicit route switch selects the measured cohort route on CUDA as well.
    set_env("STRIX_SERVE_BLOCK_ROUTE", "resident");
    require(served_route(discovered, false, true) == spec::resolve_block_route(discovered, true, true) &&
                served_route(discovered, false, true).measured_cohort,
            "STRIX_SERVE_BLOCK_ROUTE=resident selects the measured cohort route on CUDA");
    set_env("STRIX_SERVE_BLOCK_ROUTE", "chain");
    require(served_route(discovered, false, true).measured_cohort && !served_route(discovered, false, true).resident,
            "STRIX_SERVE_BLOCK_ROUTE=chain selects the measured cohort chain on CUDA");
    set_env("STRIX_SERVE_BLOCK_ROUTE", "auto");
    require(!served_route(named, false, true).measured_cohort && served_route(named, true, true).measured_cohort &&
                served_route(discovered, false, true).measured_cohort,
            "STRIX_SERVE_BLOCK_ROUTE=auto is the engine binding (an installed drafter: measured cohort route)");
    set_env("STRIX_SERVE_BLOCK_ROUTE", nullptr);
    {
        const auto route = served_route(discovered, false, true);
        const std::string resident = route.resident ? "1" : "0";
        require(spec::block_route_receipt(route, true, false) ==
                    "strix-block-route/v1 production=1 engine_measured_cohort=0 measured_cohort=1 resident=" +
                        resident + " model_only=" + resident + " named=0 source=engine",
                "the CUDA zero-flag startup route receipt");
        require(spec::block_route_receipt(served_route(named, false, true), true, false).find(" measured_cohort=0 ") !=
                    std::string::npos,
                "the CUDA named route receipt");
    }

    // The speculation floor: the incumbent CUDA server had none; HIP FAST/TURBO keep it; the switch overrides both.
    using strix::profile::Name;
    for (const auto tier : {Name::standard, Name::fast, Name::turbo}) {
        const bool production = tier == Name::fast || tier == Name::turbo;
        for (const bool windows : {false, true}) {
            require(!sv::speculation_floor_enabled(mini::mini_served_speculation_floor(false, windows, tier), false),
                    "CUDA serve binds no speculation floor");
            require(sv::speculation_floor_enabled(mini::mini_served_speculation_floor(true, windows, tier), false) ==
                        (windows && production),
                    "HIP FAST/TURBO keep the floor");
        }
    }
    set_env("STRIX_SERVE_SPEC_FLOOR", "1");
    require(sv::speculation_floor_enabled(mini::mini_served_speculation_floor(false, true, Name::fast), false),
            "STRIX_SERVE_SPEC_FLOOR=1 forces the floor on CUDA");
    set_env("STRIX_SERVE_SPEC_FLOOR", "0");
    require(!sv::speculation_floor_enabled(mini::mini_served_speculation_floor(true, true, Name::fast), false),
            "STRIX_SERVE_SPEC_FLOOR=0 removes it on HIP");
    set_env("STRIX_SERVE_SPEC_FLOOR", nullptr);
}

} // namespace

// A serve preset that binds the SP4 gate arm (options.preset_gate; turbo-wide binds it on plain decode) keeps its
// measured band (kMiniSp4GateDecodeBand: gfx1151, context 2,286..8,230, one lane). Inside: the gate pack is required. Outside (or the arm did not apply): the
// arm lowers to sp4t-attn, the cell states it, and the pack is not required.
void preset_gate_band() {
    struct Case {
        strix::weight::WeightLoadExtent extent;
        std::string_view device;
        bool in_band;
    };
    const Case cases[] = {
        {{2286U, 1U}, "gfx1151", true},  {{8230U, 1U}, "gfx1151", true},  {{4096U, 1U}, "gfx1151", true},
        {{2285U, 1U}, "gfx1151", false}, {{8231U, 1U}, "gfx1151", false}, {{4096U, 8U}, "gfx1151", false},
        {{4096U, 1U}, "sm_120", false},  {{262144U, 1U}, "gfx1151", false},
    };
    for (const auto& c : cases) {
        mini::MiniWeightOptions options;
        options.qualify = &strix::weight::kAttentionGateHeadSP4TPolicy;
        options.qualify_decode_only = true;
        options.preset_gate = true;
        strix::profile::Entry cell;
        cell.value = "sp4t-attn-gate";
        cell.status = strix::profile::Status::explicit_env;
        mini::mini_preset_gate_admission(options, cell, c.device, c.extent);
        if (c.in_band) {
            require(options.require_decode_pack && options.preset_gate && cell.value == "sp4t-attn-gate" &&
                        options.qualify == &strix::weight::kAttentionGateHeadSP4TPolicy,
                    "inside the band the preset gate arm runs and requires its pack");
        } else {
            require(!options.require_decode_pack && !options.preset_gate && cell.value == "sp4t-attn" &&
                        cell.requested == "sp4t-attn-gate" && cell.reason.find("band") != std::string::npos &&
                        options.qualify == &strix::weight::kAttentionHeadSP4TPolicy,
                    "outside the band the preset gate arm lowers to sp4t-attn with a decline");
        }
    }
    // Not applied (another arm took the matrices): declined loudly, never reported as the gate.
    mini::MiniWeightOptions other;
    other.preset_gate = true;
    strix::profile::Entry cell;
    cell.value = "0";
    mini::mini_preset_gate_admission(other, cell, "gfx1151", {4096U, 1U});
    require(!other.preset_gate && cell.value == "0" && cell.requested == "sp4t-attn-gate" &&
                cell.reason.find("not applied") != std::string::npos,
            "a preset gate arm that did not apply is declined");
    // Explicit (not preset-bound): no band check.
    mini::MiniWeightOptions own;
    own.qualify = &strix::weight::kAttentionGateHeadSP4TPolicy;
    strix::profile::Entry own_cell;
    own_cell.value = "sp4t-attn-gate";
    mini::mini_preset_gate_admission(own, own_cell, "gfx1151", {262144U, 8U});
    require(own_cell.value == "sp4t-attn-gate" && !own.require_decode_pack, "an explicit gate arm keeps its own admission");
}

// Every preset member's prerequisites are bound too: the turbo-wide image (all members, as the option stage binds
// them) goes through the real profile resolution and the resident tensor-weight admission of the command line and the
// server (resolve_mini_profile + mini_tensor_weights), which refuse a member whose prerequisite lever is missing
// (e.g. W6 register-B without the tiled W6 attention). Generic: no member list is repeated here.
// plain: speculation off, so the plain member set (SP4 gate arm, no W6 attention) replaces its switches.
void preset_members_admitted(bool plain) {
    std::optional<strix::profile::Name> tier;
    strix::profile::Lookup env = [](const char* key) -> const char* {
        return std::string_view(key) == "STRIX_SERVE_PRESET" ? "turbo-wide" : nullptr;
    };
    (void)mini::bind_mini_serve_preset_options("hip", tier, false, plain, nullptr, env,
                                               [](const char*, const char*) { return true; });
    require(tier == strix::profile::Name::turbo, "turbo-wide binds TURBO");
    for (const auto& member : mini::mini_serve_preset::kTurboWideMembers) {
        std::string_view want = member.value;
        if (plain)
            for (const auto& over : mini::mini_serve_preset::kTurboWidePlainMembers)
                if (over.env == member.env) want = over.value;
        const char* v = strix::profile::environment(env, std::string(member.env).c_str());
        require(v != nullptr && std::string_view(v) == want, "every member is in the bound lookup");
    }
    mini::MiniWeightOptions options;
    options.tier.profile = tier;
    options.tier.backend = "hip";
    options.tier.env = env;
    try {
        const auto resolution = mini::resolve_mini_profile(options, true);
        (void)mini::mini_tensor_weights(resolution, true);
    } catch (const std::invalid_argument& error) {
        std::cerr << "turbo-wide member refused: " << error.what() << '\n';
        require(false, "every turbo-wide member's prerequisites are bound (resolution + tensor weights admit the set)");
    }
}

// strix-serve --backend reaches the adapter wherever it is written. Matrix: backends built (HIP, CUDA, both) x
// the shell's --backend before `--` x the family's --backend after `--`. The selected backend is the one named; a
// contradiction and a backend this build lacks are refused during validation (inspection: no device, no weights).
void backend_selection(const std::string& root) {
    const auto unreachable = [](const mini::MiniServeOptions&) -> mini::MiniServeCohort {
        throw std::logic_error("backend inspection constructed a cohort");
    };
    struct Built { const char* name; bool hip, cuda; };
    for (const Built built : {Built{"hip", true, false}, Built{"cuda", false, true}, Built{"both", true, true}}) {
        sv::ServiceFactories factories;
        mini::MiniServeBackends backends;
        if (built.hip) backends.hip = unreachable;
        if (built.cuda) backends.cuda = unreachable;
        mini::install_mini_service(factories, std::move(backends));
        for (const std::string shell : {"", "hip", "cuda"}) {
            for (const std::string family : {"", "hip", "cuda"}) {
                std::vector<std::string> args{"strix-serve", "--registry-root", root, "--model", "inkling2-mini"};
                if (!shell.empty()) args.insert(args.end(), {"--backend", shell});
                args.insert(args.end(), {"--family-inspect", "--", "--checkpoint", "MODEL.safetensors", "--speculation", "off"});
                if (!family.empty()) args.insert(args.end(), {"--backend", family});
                std::vector<char*> argv;
                for (auto& arg : args) argv.push_back(arg.data());
                std::ostringstream out, error;
                const int rc = isolated_run(static_cast<int>(argv.size()), argv.data(), factories, out, error);
                const std::string what = std::string("built=") + built.name + " shell=" + (shell.empty() ? "-" : shell) +
                                         " family=" + (family.empty() ? "-" : family) + ": ";
                const auto fail = [&](const std::string& why) {
                    std::cerr << what << why << " (rc " << rc << ", error: " << error.str() << ")\n";
                    require(false, "strix-serve --backend selection matrix");
                };
                if (!shell.empty() && !family.empty() && shell != family) {
                    if (rc != 2 || error.str().find("contradicts") == std::string::npos) fail("a contradiction is refused");
                    continue;
                }
                const std::string requested = !shell.empty() ? shell : family;
                const std::string selected = !requested.empty() ? requested : built.hip ? "hip" : "cuda";
                if (!(selected == "hip" ? built.hip : built.cuda)) {
                    // Never the other backend: the shell has no CUDA launcher here, the adapter has no such cohort.
                    if (rc != 2 || (error.str().find("Inkling backend " + selected + " is not built") == std::string::npos &&
                                    error.str().find("no CUDA launcher in this build") == std::string::npos))
                        fail("a backend this build lacks is refused");
                    continue;
                }
                if (rc != 0) fail("the selected backend is admitted");
                else if (out.str().find("backend " + selected + " context ") == std::string::npos)
                    fail("the adapter resolves backend " + selected);
            }
        }
    }
    // The adapter's own duplicate is held to the same rule as the shell's.
    const auto refuses = [](const auto& action, std::string_view diagnostic) {
        try { action(); }
        catch (const std::invalid_argument& error) {
            return std::string_view(error.what()).find(diagnostic) != std::string_view::npos;
        }
        return false;
    };
    sv::ServiceFactories factories;
    mini::MiniServeBackends backends;
    backends.hip = unreachable;
    backends.cuda = unreachable;
    mini::install_mini_service(factories, std::move(backends));
    sv::ServiceSelection selection;
    selection.model.name = "inkling2-mini";
    selection.arguments = {"--checkpoint", "MODEL.safetensors", "--backend", "hip", "--backend", "cuda"};
    require(refuses([&] { factories.find("inkling2")->validate(selection); }, "contradicts --backend cuda"),
            "two family --backend values that differ are refused");
    selection.arguments = {"--checkpoint", "MODEL.safetensors"};
    selection.backend = "vulkan";
    require(refuses([&] { factories.find("inkling2")->validate(selection); }, "Inkling --backend requires hip or cuda"),
            "an unknown typed backend is refused");
}

void small_specification_does_not_bind_mini(const std::string& root) {
    sv::ServiceFactories factories;
    mini::install_mini_service(factories, {});
    const auto run = [&](std::vector<std::string> args, std::ostream& out, std::ostream& err) {
        std::vector<char*> argv;
        for (auto& arg : args) argv.push_back(arg.data());
        return isolated_run(static_cast<int>(argv.size()), argv.data(), factories, out, err);
    };
    std::ostringstream alias, alias_error;
    require(run({"strix-serve", "--registry-root", root, "--model", "inkling2", "--inspect"}, alias, alias_error) == 0 &&
            alias.str().starts_with("inkling2_mini\tinkling2-mini\t"), "the Inkling family alias selects Mini");

    std::ostringstream out, error;
    require(run({"strix-serve", "--registry-root", root, "--model", "inkling2-small",
                 "--checkpoint", "MODEL.safetensors"}, out, error) == 2 &&
            error.str().find("Inkling 2 Small provides host inspection and planning only") != std::string::npos,
            "Small refuses the Mini serve adapter before resolving its assets");
}

int main(int argc, char** argv) try {
    http_media();
    preset_members_admitted(false);
    preset_members_admitted(true);
    preset_gate_band();
    test_resident_screen_identity();
    test_packed_head_role_arbitration();
    cuda_served_route_incumbent();
    if (argc == 3 && std::string_view(argv[2]) == "--profile-parity") {
        profile_parity(argv[1]);
        return 0;
    }
    if (argc == 3 && std::string_view(argv[2]) == "--local-assets") {
        profile_parity(argv[1], true);
        return 0;
    }
    if (argc == 3 && std::string_view(argv[2]) == "--controller-planes-only") {
        wiring(argv[1], "cuda", false);
        wiring(argv[1], "cuda", false, false, W4a4::bf16, "fast", false, false, false, {}, true);
        return 0;
    }
    if (argc == 3 && std::string_view(argv[2]) == "--conversations") {
        conversations(argv[1]);
        return 0;
    }
    require(argc == 2, "expected repository root");
    small_specification_does_not_bind_mini(argv[1]);
    backend_selection(argv[1]);
    set_image_env(nullptr);
    // The wiring matrix pins the round fold off (its own switch); its default (on) is checked below.
    set_round_fold_env("0");
    set_cli_route_env(nullptr);
    const auto co_forward_on = [](const char*) { return "1"; };
    const auto co_forward_off = [](const char*) { return "0"; };
    const auto co_forward_unset = [](const char*) -> const char* { return nullptr; };
    using Profile = strix::profile::Name;
    {
        using strix::inkling2::mini_co_forward_requested;
        using strix::inkling2::mini_co_forward_mode;
        using strix::inkling2::MiniCoForwardMode;
        strix::profile::Regime cuda{}, hip{};
        cuda.backend = "cuda";
        hip.backend = "hip";
        const auto stages = [](const char*) { return "2"; };
        require(mini_co_forward_mode(Profile::fast, stages, hip) == MiniCoForwardMode::stages &&
                mini_co_forward_mode(Profile::turbo, stages, hip) == MiniCoForwardMode::stages &&
                mini_co_forward_mode(Profile::standard, stages, hip) == MiniCoForwardMode::off &&
                mini_co_forward_mode(Profile::fast, stages, cuda) == MiniCoForwardMode::phases,
                "stage co-forward is explicit HIP FAST/TURBO; EXACT declines and CUDA keeps phase programs");
        std::ostringstream declined;
        // EXACT never runs it; FAST / TURBO provisional: the CUDA startup row binds, HIP declines with a receipt;
        // explicit values win on every backend.
        require(!mini_co_forward_requested(Profile::standard, co_forward_unset, cuda) &&
                !mini_co_forward_requested(Profile::standard, co_forward_on, cuda) &&
                mini_co_forward_requested(Profile::fast, co_forward_unset, cuda) &&
                mini_co_forward_requested(Profile::turbo, co_forward_unset, cuda) &&
                !mini_co_forward_requested(Profile::fast, co_forward_off, cuda) &&
                !mini_co_forward_requested(Profile::turbo, co_forward_off, cuda) &&
                !mini_co_forward_requested(Profile::fast, co_forward_unset, hip, &declined) &&
                !mini_co_forward_requested(Profile::turbo, co_forward_unset, hip) &&
                !mini_co_forward_requested(Profile::fast, co_forward_unset) &&
                mini_co_forward_requested(Profile::fast, co_forward_on, hip) &&
                mini_co_forward_requested(Profile::turbo, co_forward_on, hip),
                "co-forward: refused in EXACT, provisional FAST/TURBO on CUDA only, explicit 0/1 win");
        require(declined.str().find("strix-decline/v1 lever=serve.chunked-prefill") != std::string::npos,
                "co-forward: the HIP provisional decline is a strix-decline/v1 receipt");
        // The device caller's regime (serve_device.hpp) under the model preset strix-serve sets: CUDA still binds.
        strix::profile::Regime device{strix::profile::Phase::prefill, 4096U, 64U, "sm_120"};
        device.backend = "cuda";
        std::ostringstream served;
        set_env(strix::profile::kPresetEnv, "1");
        const bool cuda_served = mini_co_forward_requested(Profile::fast, co_forward_unset, device, &served) &&
                                 mini_co_forward_requested(Profile::turbo, co_forward_unset, device, &served);
        device.backend = "hip";
        const bool hip_served = mini_co_forward_requested(Profile::fast, co_forward_unset, device);
        set_env(strix::profile::kPresetEnv, nullptr);
        require(cuda_served && served.str().empty() && !hip_served,
                "co-forward: the preset device regime binds on CUDA without a decline and declines on HIP");
    }
    prompt_group_policy();
    admission();
    sampling();
    for (const auto* backend : {"hip", "cuda"}) {
        wiring(argv[1], backend, false);
        wiring(argv[1], backend, true);
        // The deployed TURBO preset with the served route switch unset: the engine's column for this backend; TURBO nests FAST, so
        // the Q8_0 qualification arm stays admitted.
        wiring(argv[1], backend, true, false, W4a4::bf16, "turbo");
        // Every tier keeps the held-back served shape without the lever (CUDA: the command line's chunk, incumbent lane
        // cap), also for chunks above the context and explicit slots.
        for (const auto* tier : {"exact", "fast", "turbo"})
            for (const ServedShape shape : {ServedShape{}, ServedShape{{}, 15U, {}}, ServedShape{8192U, 15U, {}},
                                            ServedShape{{}, 15U, 9U}, ServedShape{32U, {}, {}}, ServedShape{32U, {}, 4U}})
                wiring(argv[1], backend, false, false, W4a4::bf16, tier, false, false, false, shape);
    }
    wiring(argv[1], "cuda", false, true);
    wiring(argv[1], "cuda", false, false, W4a4::bf16, "fast", false, false, false, {}, true);
    // Every lever value reaches the served decoder as its own class (mse used to run nearest@1 there).
    for (const auto& [value, expected] : {std::pair{"1", W4a4::nvfp4}, std::pair{"mse", W4a4::nvfp4_mse},
                                          std::pair{"mse-gate-up", W4a4::nvfp4_mse_gate_up},
                                          std::pair{"mse-r2-gate-up", W4a4::nvfp4_mse_r2_gate_up},
                                          std::pair{"mse-r2", W4a4::nvfp4_mse_r2},
                                          std::pair{"r2", W4a4::nvfp4_r2}}) {
        set_w4a4_env(value);
        wiring(argv[1], "cuda", false, false, expected);
        hip_refuses(argv[1], expected);
    }
    set_w4a4_env(nullptr);
    served_zero_flag_grouped_moe(argv[1]);
    set_w4a4_env("0");
    wiring(argv[1], "hip", false);  // the off switch still serves HIP
    set_w4a4_env(nullptr);
    // The round fold is on by default in every profile (unset and an explicit 1 reach the adapter), an explicit 0 keeps
    // it off; the image selection is off by default (no profile selects it).
    set_image_env(nullptr);
    for (const char* fold : {static_cast<const char*>(nullptr), "1"}) {
        set_round_fold_env(fold);
        for (const auto* backend : {"hip", "cuda"}) wiring(argv[1], backend, false, false, W4a4::bf16, "fast", false, true);
    }
    set_round_fold_env("0");
    wiring(argv[1], "hip", false);
    set_image_env("1");
    for (const auto* backend : {"hip", "cuda"})
        wiring(argv[1], backend, false, false, W4a4::bf16, "fast", true);
    set_image_env("0");
    wiring(argv[1], "hip", false);
    set_image_env(nullptr);
    // The served route lever: on by default on CUDA in every tier (above), HIP only with an explicit 1; an explicit 0
    // keeps the held-back route on both.
    set_cli_route_env("1");
    for (const auto* backend : {"hip", "cuda"})
        for (const auto* tier : {"exact", "fast", "turbo"})
            for (const ServedShape shape : {ServedShape{}, ServedShape{{}, 15U, {}}, ServedShape{8192U, 15U, {}},
                                            ServedShape{32U, {}, {}}, ServedShape{{}, {}, 9U}})
                wiring(argv[1], backend, false, false, W4a4::bf16, tier, false, false, true, shape);
    set_cli_route_env("0");
    wiring(argv[1], "hip", false);
    // An explicit 0: the held-back shape (CUDA: the chunk ladder and its long pieces) on both backends.
    for (const auto* backend : {"hip", "cuda"})
        for (const ServedShape shape : {ServedShape{}, ServedShape{{}, 15U, {}}, ServedShape{8192U, 15U, {}},
                                        ServedShape{32U, {}, {}}, ServedShape{{}, {}, 9U}})
            wiring(argv[1], backend, false, false, W4a4::bf16, "exact", false, false, false, shape);
    set_cli_route_env(nullptr);
    // The projected-bias lever per tier (default on after its RTX identity receipts): unset and 1 select the projected
    // flash, an explicit 0 keeps the image route;
    // tests/inkling2/mini_gate_cli_test.cpp pins the same table through the CLI.
    for (const auto* tier : {"exact", "fast", "turbo"}) {
        const PresetEnvRestore restore_tier;  // a TURBO case's tier-default exports end with it
        for (const auto& [value, expected] : {std::pair<const char*, bool>{nullptr, true}, {"0", false}, {"1", true}}) {
            set_env("STRIX_INK_ATTN_PROJECTED_BIAS", value);
            wiring(argv[1], "cuda", false, false, W4a4::bf16, tier, false, false, false, {}, false, expected);
        }
    }
    set_env("STRIX_INK_ATTN_PROJECTED_BIAS", nullptr);
    // The screened-head lever per backend and tier (default on after its RTX identity receipts; HIP ignores the value
    // in its binding but the resolver carries it): unset and 1 select the screened head, an explicit 0 keeps the full head;
    // tests/inkling2/mini_gate_cli_test.cpp pins the same table through the CLI.
    for (const auto* backend : {"cuda", "hip"}) {
        for (const auto* tier : {"exact", "fast", "turbo"}) {
            const PresetEnvRestore restore_tier;  // a TURBO case's tier-default exports end with it
            for (const auto& [value, expected] :
                 {std::pair<const char*, bool>{nullptr, true}, {"0", false}, {"1", true}}) {
                set_env("STRIX_INK_SCREENED_HEAD", value);
                wiring(argv[1], backend, false, false, W4a4::bf16, tier, false, false, false, {}, false, true,
                       expected);
            }
        }
    }
    set_env("STRIX_INK_SCREENED_HEAD", nullptr);
    return 0;
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
