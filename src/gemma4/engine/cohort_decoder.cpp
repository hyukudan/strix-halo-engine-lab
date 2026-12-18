#include "cohort_decoder.hpp"

#include "gemma4/prefill/prefill.hpp"
#include "strix/env_flags.hpp"
#include "strix/serve/greedy_row_selection.hpp"
#include "strix/serve/host_draft_round.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>

namespace strix::gemma4::engine {
namespace {
void require(bool ok, const char* message) {
    if (!ok) throw std::invalid_argument(message);
}
void contract(bool ok, const char* message) {
    if (!ok) throw std::logic_error(message);
}
HiddenDemand demand(const DraftSession* draft) { return draft ? draft->hidden_demand() : HiddenDemand::none; }
bool wants_taps(const DraftSession* draft) { return draft && draft->wants_taps(); }
std::uint32_t mode_word(DraftMode mode) {
    switch (mode) {
    case DraftMode::off: return 0U;
    case DraftMode::on: return 1U;
    case DraftMode::automatic: return 2U;
    }
    return 2U;
}
DraftMode word_mode(std::uint32_t word) {
    switch (word) {
    case 0U: return DraftMode::off;
    case 1U: return DraftMode::on;
    case 2U: return DraftMode::automatic;
    default: throw std::invalid_argument("Gemma4 cohort traits: unknown drafter mode");
    }
}
}  // namespace

std::vector<std::uint32_t> cohort_traits(std::span<const std::uint32_t> prompt, std::uint32_t max_tokens, bool sampled,
                                         DraftMode mode) {
    std::vector<std::uint32_t> words;
    words.reserve(prompt.size() + 3U);
    words.push_back(kCohortTraitsTag);
    words.push_back(max_tokens);
    words.push_back((sampled ? 1U : 0U) | (mode_word(mode) << 1U));
    words.insert(words.end(), prompt.begin(), prompt.end());
    return words;
}

struct Gemma4CohortDecoder::Slot {
    // Request words (bind_slot).
    std::vector<std::uint32_t> prompt;
    std::uint32_t max_tokens = 0;
    bool sampled = false, bound = false;
    DraftMode mode = DraftMode::automatic;
    // Physical state of the request.
    std::unique_ptr<StreamState> state;
    std::unique_ptr<DraftSession> draft;
    std::unique_ptr<KvTxn> tx;  // a staged mixed window (stage_slot_rows -> commit_slot_rows)
    std::uint32_t index = 0;  // the slot (RowPlan::stream, as the Coordinator's slot index)
    std::uint64_t generation = 0;
    std::size_t processed = 0;  // prompt rows committed
    std::uint32_t pending = 0;  // the greedy token after the last committed row (the drafter's anchor)
    bool has_pending = false;
    std::optional<DraftSession::RoundProposal> proposal;
    std::uint32_t proposal_room = 0;
    std::uint64_t proposal_position = 0;
    // The staged window: its first row in the staged pass and its first position.
    std::size_t staged_row = 0;
    std::uint64_t staged_position = 0;
    std::uint32_t staged_rows = 0;
    // The final hidden row of the last committed position, kept while the drafter reads hidden rows (a retained
    // prefix seeds the next drafter with it).
    std::vector<float> last_hidden;
    bool restored = false;  // started from a retained prefix: the first prefill call continues it
    void reset() {
        tx.reset();
        if (draft) draft->discard();
        draft.reset();
        state.reset();
        processed = 0;
        has_pending = false;
        proposal.reset();
        staged_rows = 0;
        last_hidden.clear();
        restored = false;
    }
};

struct Gemma4CohortDecoder::Retained {
    std::vector<std::uint32_t> tokens;        // the committed tokens [0, F)
    std::shared_ptr<const StreamState> state; // a fork at F
    std::vector<float> hidden;                // the final hidden row of position F - 1 (empty: not kept)
    std::uint64_t bytes = 0;
};

Gemma4CohortDecoder::Gemma4CohortDecoder(Backend& backend, DraftFactory drafts, std::uint32_t draft_k)
    : backend_(backend), drafts_(std::move(drafts)), draft_k_(std::min(draft_k, kFrameRows - 1U)),
      chunk_(backend.prefill_chunk_rows()) {
    if (device_drafts()) {
        // The factory's sessions are of one kind: one probe answers for all of them.
        auto probe = drafts_();
        if (!probe) drafts_ = {};
        else multi_stream_ = probe->multi_stream_candidate() && strix::env_flag_default_on("STRIX_G4_DRAFT_MULTI");
    }
}
Gemma4CohortDecoder::~Gemma4CohortDecoder() = default;

void Gemma4CohortDecoder::allocate_slots(std::uint32_t lanes) {
    require(lanes > 0U && lanes <= kPassRows, "Gemma4 cohort: 1..32 slots, native frames of at most eight rows");
    slots_.clear();
    for (std::uint32_t i = 0; i < lanes; ++i) {
        slots_.push_back(std::make_unique<Slot>());
        slots_.back()->index = i;
    }
}

Gemma4CohortDecoder::Slot& Gemma4CohortDecoder::slot(std::uint32_t index) {
    contract(index < slots_.size(), "Gemma4 cohort: slot outside the allocation");
    return *slots_[index];
}

void Gemma4CohortDecoder::bind_slot(std::uint32_t index, std::uint64_t, std::span<const std::uint32_t> traits) {
    auto& s = slot(index);
    require(traits.size() >= 5U && traits[0] == kCohortTraitsTag, "Gemma4 cohort: request traits missing");
    s.reset();
    s.max_tokens = traits[1];
    s.sampled = (traits[2] & 1U) != 0U;
    s.mode = word_mode((traits[2] >> 1U) & 3U);
    s.prompt.assign(traits.begin() + 3, traits.end());
    const auto& c = backend_.config();
    require(s.prompt.size() >= 2U && s.max_tokens > 0U && s.prompt.size() <= c.max_positions &&
                s.max_tokens <= c.max_positions - s.prompt.size(),
            "Gemma4 cohort: request exceeds context capacity");
    for (const auto id : s.prompt) require(id < c.vocab, "prompt token outside vocabulary");
    s.bound = true;
}

void Gemma4CohortDecoder::release_slot(std::uint32_t index) {
    auto& s = slot(index);
    s.reset();
    s.bound = false;
    s.prompt.clear();
}

// The request starts: a fresh stream admitting prompt + max_tokens positions bound with the SOLO regime (one lane, the
// one-prompt command line's), and the drafter the Coordinator would give it (greedy, mode not off, STRIX_G4_DFLASH).
void Gemma4CohortDecoder::start(Slot& s) {
    contract(s.bound, "Gemma4 cohort: a slot starts without its request traits (bind_slot)");
    s.reset();
    s.generation = ++generation_;
    const auto prompt = static_cast<std::uint32_t>(s.prompt.size());
    s.state = backend_.create_stream(prompt + s.max_tokens);
    require(s.state && s.state->frontier() == 0U, "backend must provide a fresh stream");
    s.state->bind_request(prompt, 1U);
    select_draft(s);
    if (s.draft) s.draft->attach(*s.state);
}

void Gemma4CohortDecoder::select_draft(Slot& s) {
    if (device_drafts() && !s.sampled && s.mode != DraftMode::off && dflash::enabled_from_environment()) s.draft = drafts_();
}

void Gemma4CohortDecoder::keep_hidden(Slot& s, std::span<const float> row) {
    if (prefix_.enabled && demand(s.draft.get()) != HiddenDemand::none) s.last_hidden.assign(row.begin(), row.end());
}

void Gemma4CohortDecoder::set_prefix_policy(const PrefixPolicy& policy) {
    prefix_ = policy;
    if (!prefix_.enabled) retained_.clear();
    evict_prefixes();
}

void Gemma4CohortDecoder::evict_prefixes() {
    std::uint64_t bytes = 0;
    std::size_t keep = 0;
    // Most recently used first. An entry that does not fit the remaining bytes is dropped alone: the walk goes on, so
    // a smaller entry behind it is still kept (in its recency order) while the entry and byte budgets admit it.
    for (std::size_t i = 0; i < retained_.size() && keep < prefix_.max_entries; ++i) {
        if (retained_[i].bytes > prefix_.max_bytes - bytes) continue;
        bytes += retained_[i].bytes;
        if (keep != i) retained_[keep] = std::move(retained_[i]);
        ++keep;
    }
    prefix_stats_.evicted += retained_.size() - keep;
    retained_.resize(keep);
    prefix_stats_.bytes = bytes;
    prefix_stats_.entries = keep;
}

std::uint64_t Gemma4CohortDecoder::restore_slot(std::uint32_t index, std::span<const std::uint32_t> prompt) {
    auto& s = slot(index);
    if (!prefix_.enabled || !s.bound) return 0U;
    if (!backend_.prefill_matches_decode()) {
        // Nothing is retained on this backend (capture skips): the lookup is a miss, so the stats show why no hit.
        ++prefix_stats_.missed;
        return 0U;
    }
    contract(std::equal(prompt.begin(), prompt.end(), s.prompt.begin(), s.prompt.end()),
             "Gemma4 cohort: a restore of another prompt than the slot's request");
    // The longest retained prefix that leaves the last prompt row to a prefill or decode call.
    std::size_t best = retained_.size();
    for (std::size_t i = 0; i < retained_.size(); ++i) {
        const auto& tokens = retained_[i].tokens;
        if (tokens.size() + 1U > prompt.size() || !std::equal(tokens.begin(), tokens.end(), prompt.begin())) continue;
        if (best == retained_.size() || tokens.size() > retained_[best].tokens.size()) best = i;
    }
    if (best == retained_.size()) {
        ++prefix_stats_.missed;
        return 0U;
    }
    const auto rows = retained_[best].tokens.size();
    s.reset();
    const auto request = static_cast<std::uint32_t>(s.prompt.size());
    select_draft(s);
    const bool wants_hidden = demand(s.draft.get()) != HiddenDemand::none;
    const auto& hidden = retained_[best].hidden;
    if ((s.draft && !s.draft->can_seed_prompt()) || (wants_hidden && hidden.size() != backend_.config().hidden)) {
        s.reset();
        ++prefix_stats_.declined;
        return 0U;
    }
    auto state = retained_[best].state->fork(request + s.max_tokens);
    if (!state || state->frontier() != rows) {
        s.reset();
        ++prefix_stats_.declined;
        return 0U;
    }
    s.generation = ++generation_;
    s.state = std::move(state);
    s.state->bind_request(request, 1U);
    if (s.draft) {
        s.draft->attach(*s.state);
        if (!s.draft->seed(std::span<const std::uint32_t>(s.prompt).first(rows + 1U),
                           wants_hidden ? std::span<const float>(hidden) : std::span<const float>{})) {
            s.reset();
            ++prefix_stats_.declined;
            return 0U;
        }
        if (wants_hidden) s.last_hidden = hidden;
    }
    s.processed = rows;
    s.restored = true;
    if (s.processed + 1U == s.prompt.size()) {
        s.pending = s.prompt.back();
        s.has_pending = true;
    }
    std::rotate(retained_.begin(), retained_.begin() + static_cast<std::ptrdiff_t>(best),
                retained_.begin() + static_cast<std::ptrdiff_t>(best) + 1);
    ++prefix_stats_.restored;
    prefix_stats_.restored_rows += rows;
    return rows;
}

void Gemma4CohortDecoder::capture_slot(std::uint32_t index, std::span<const std::uint32_t> committed) {
    auto& s = slot(index);
    if (!prefix_.enabled) return;
    const auto skip = [&] { ++prefix_stats_.skipped; };
    // Decode rows stand in for a later prompt's prefill rows only where the two are the same bytes.
    if (!backend_.prefill_matches_decode() || !s.state || s.tx) return skip();
    const auto rows = s.state->frontier();
    if (rows == 0U || committed.size() < rows) return skip();
    const bool wants_hidden = demand(s.draft.get()) != HiddenDemand::none;
    if (wants_hidden && s.last_hidden.empty()) return skip();
    // The metadata alone can rule out admission without a fork. The
    // trimmed state owns its own allocation, so charge its actual bytes.
    if (!prefix_.max_entries || rows > prefix_.max_bytes / sizeof(std::uint32_t)) return skip();
    auto metadata = rows * sizeof(std::uint32_t);
    if (wants_hidden) {
        if (s.last_hidden.size() > (prefix_.max_bytes - metadata) / sizeof(float)) return skip();
        metadata += s.last_hidden.size() * sizeof(float);
    }
    if (rows > backend_.config().max_positions) return skip();
    const auto capacity = static_cast<std::uint32_t>(rows);
    if (backend_.prefix_payload_floor(capacity) > prefix_.max_bytes - metadata) return skip();
    auto state = s.state->fork(capacity);
    if (!state) return skip();
    // A state that cannot state its bytes is not charged to a budget, so it is not kept.
    const auto payload = state->payload_bytes();
    if (!payload || *payload > prefix_.max_bytes - metadata) return skip();
    Retained entry;
    entry.tokens.assign(committed.begin(), committed.begin() + static_cast<std::ptrdiff_t>(rows));
    entry.state = std::move(state);
    if (wants_hidden) entry.hidden = s.last_hidden;
    entry.bytes = *payload + metadata;
    std::erase_if(retained_, [&](const Retained& other) { return other.tokens == entry.tokens; });
    retained_.insert(retained_.begin(), std::move(entry));
    ++prefix_stats_.captured;
    evict_prefixes();
}

void Gemma4CohortDecoder::prefill_slot(std::uint32_t index, std::span<const std::uint32_t> tokens, bool first) {
    auto& s = slot(index);
    if (first && !s.restored) start(s);
    s.restored = false;
    contract(bool(s.state), "Gemma4 cohort: prefill of a slot that has not started");
    contract(s.processed + tokens.size() + 1U <= s.prompt.size() &&
                 std::equal(tokens.begin(), tokens.end(), s.prompt.begin() + static_cast<std::ptrdiff_t>(s.processed)),
             "Gemma4 cohort: prefill rows are not the slot's next prompt rows");
    prompt_rows(s, tokens.size());
}

// `count` prompt rows of the slot, split as the Coordinator splits the prompt alone.
void Gemma4CohortDecoder::prompt_rows(Slot& s, std::size_t count) {
    const std::size_t end = s.processed + count;
    while (s.processed < end) {
        const std::size_t left = end - s.processed;
        auto n = prompt_chunk_rows(s.prompt.size(), s.processed, s.state->frontier(), chunk_);
        if (n == 0U) {
            prompt_pass(s, std::min<std::size_t>(left, kFrameRows));
            continue;
        }
        // A slice that ends inside a chunk changes where prefill_rows ends; bit-safe only when prefill rows equal
        // decode rows (the shared decoder cuts there only under prefill_piece_rule()).
        contract(n <= left || backend_.prefill_matches_decode(), "Gemma4 cohort: a prompt slice cuts a prefill chunk");
        n = std::min(n, left);
        auto tx = s.state->begin();
        const std::uint64_t position = s.state->frontier();
        require(tx->frontier() == position, "prefill transaction frontier");
        const std::span<const std::uint32_t> rows(s.prompt.data() + s.processed, n);
        ++calls_.prefill;
        calls_.prefill_rows += n;
        const auto out = backend_.prefill_rows(*tx, rows, demand(s.draft.get()), prompt_taps(s.draft.get()));
        finish_chunk(s, *tx, out, position, n);
    }
    if (s.processed + 1U == s.prompt.size()) {
        s.pending = s.prompt.back();
        s.has_pending = true;
    }
}

// The Coordinator's post-processing of one prefill_rows chunk: layout checks, the drafter's rows in groups of 8, the
// target commit, publication.
void Gemma4CohortDecoder::finish_chunk(Slot& s, KvTxn& tx, const PrefillRows& rows, std::uint64_t position,
                                       std::size_t n) {
    const auto width = std::size_t(backend_.config().hidden);
    const auto prompt = rows.prompt_rows(n, width, demand(s.draft.get()), prompt_taps(s.draft.get()),
                                         (rows.levers & prefill::lever_device_finite) != 0U);
    const auto commit = [&] {
        if (!prompt.hidden.empty()) keep_hidden(s, prompt.hidden.last(width));
        tx.commit(n);
    };
    if (s.draft) {
        const auto next = std::span(s.prompt).subspan(s.processed + 1U, n);
        prompt.append<dflash::block>(position, next,
            [&](const spec::PromptGroup& group) { s.draft->stage_prompt(group); }, commit,
            [&] { s.draft->publish(); }, [&] { s.draft->discard(); });
    } else commit();
    s.processed += n;
}

// Prompt rows through one forward_rows pass (a remainder of at most 8 rows, or every row of a backend without a
// many-row prefill), as the Coordinator's decode pass carries them.
void Gemma4CohortDecoder::prompt_pass(Slot& s, std::size_t n) {
    auto tx = s.state->begin();
    const std::uint64_t position = tx->frontier();
    const bool hidden = demand(s.draft.get()) != HiddenDemand::none, taps = wants_taps(s.draft.get());
    std::vector<RowPlan> plans;
    for (std::size_t r = 0; r < n; ++r)
        plans.push_back({s.index, s.generation, position + r, s.prompt[s.processed + r], tx.get(), r, true, hidden,
                         false, taps});
    const auto out = forward(plans);
    std::vector<std::uint64_t> positions;
    std::vector<std::uint32_t> next;
    for (std::size_t r = 0; r < n; ++r) {
        positions.push_back(position + r);
        next.push_back(s.prompt[s.processed + r + 1U]);
    }
    if (s.draft) stage_context(s, out, 0, n, next, positions);
    if (hidden) keep_hidden(s, std::span<const float>(out.hidden).last(std::size_t(backend_.config().hidden)));
    tx->commit(n);
    if (s.draft) s.draft->publish();
    s.processed += n;
}

// One pass: a single native frame while the rows fit it (the incumbent call, plan for plan), else consecutive frames
// of whole lanes. The frames' results are concatenated in row order, so the callers read a pass as one result.
ForwardResult Gemma4CohortDecoder::forward(std::span<const RowPlan> plans) {
    contract(!plans.empty() && plans.size() <= kPassRows, "Gemma4 cohort: a pass of 1..32 rows");
    if (plans.size() <= kFrameRows) return forward_frame(plans);
    ++calls_.split_passes;
    // One export layout for every frame of the pass (arithmetic and state never depend on the export flags).
    const bool logits = std::any_of(plans.begin(), plans.end(), [](const RowPlan& p) { return p.export_logits; });
    const bool taps = std::any_of(plans.begin(), plans.end(), [](const RowPlan& p) { return p.export_taps; });
    const bool hidden = std::any_of(plans.begin(), plans.end(), [](const RowPlan& p) { return p.export_hidden; });
    ForwardResult pass;
    std::array<RowPlan, kFrameRows> frame{};
    for (std::size_t first = 0; first < plans.size();) {
        std::size_t count = 0;
        while (first + count < plans.size()) {
            const auto* tx = plans[first + count].transaction;
            std::size_t lane = 1U;
            while (first + count + lane < plans.size() && plans[first + count + lane].transaction == tx) ++lane;
            contract(lane <= kFrameRows, "Gemma4 cohort: a lane's rows exceed one native frame");
            if (count + lane > kFrameRows) break;
            count += lane;
        }
        for (std::size_t r = 0; r < count; ++r) {
            contract(plans[first + r].output_row == first + r, "Gemma4 cohort: pass rows are not in output order");
            frame[r] = plans[first + r];
            frame[r].output_row = r;
            frame[r].export_logits = logits;
            frame[r].export_taps = taps;
            frame[r].export_hidden = hidden;
        }
        auto out = forward_frame(std::span<const RowPlan>(frame).first(count));
        if (first == 0U) {
            pass.vocab = out.vocab;
            pass.tap_width = out.tap_width;
            pass.device_checked = out.device_checked;
        } else {
            require(out.device_checked == pass.device_checked && out.selected.empty() == pass.selected.empty() &&
                        out.logits.empty() == pass.logits.empty() && out.taps.empty() == pass.taps.empty() &&
                        out.hidden.empty() == pass.hidden.empty(),
                    "Gemma4 cohort: the frames of one pass returned different layouts");
        }
        pass.logits.insert(pass.logits.end(), out.logits.begin(), out.logits.end());
        pass.taps.insert(pass.taps.end(), out.taps.begin(), out.taps.end());
        pass.hidden.insert(pass.hidden.end(), out.hidden.begin(), out.hidden.end());
        pass.selected.insert(pass.selected.end(), out.selected.begin(), out.selected.end());
        first += count;
    }
    pass.rows = plans.size();
    return pass;
}

ForwardResult Gemma4CohortDecoder::forward_frame(std::span<const RowPlan> plans) {
    contract(!plans.empty() && plans.size() <= kFrameRows, "Gemma4 cohort: a native frame of 1..8 rows");
    ++calls_.forward;
    calls_.max_frame_rows = std::max(calls_.max_frame_rows, static_cast<std::uint32_t>(plans.size()));
    calls_.forward_rows += plans.size();
    auto out = backend_.forward_rows(plans);
    const auto& c = backend_.config();
    const bool wanted_logits = std::any_of(plans.begin(), plans.end(), [](const RowPlan& p) { return p.export_logits; });
    const bool wanted_taps = std::any_of(plans.begin(), plans.end(), [](const RowPlan& p) { return p.export_taps; });
    require(out.rows == plans.size() && out.vocab == c.vocab && out.tap_width == 5U * c.hidden &&
                (out.logits.size() == out.rows * out.vocab || (out.device_checked && !wanted_logits && out.logits.empty())) &&
                (out.taps.size() == out.rows * out.tap_width || (out.device_checked && !wanted_taps && out.taps.empty())) &&
                (out.selected.empty() || out.selected.size() == out.rows) && (!out.device_checked || !out.selected.empty()),
            "invalid backend result layout");
    if (!out.device_checked) {
        for (const auto x : out.logits) require(std::isfinite(x), "nonfinite backend logits");
        for (const auto x : out.taps) require(std::isfinite(x), "nonfinite backend taps");
    }
    const bool any_hidden = std::any_of(plans.begin(), plans.end(), [](const RowPlan& p) { return p.export_hidden; });
    require(!any_hidden || out.hidden.size() == out.rows * c.hidden, "missing exported hidden rows");
    return out;
}

// The greedy winner of a row: the backend's device winner, else the shared tie rule over the capped logits.
std::uint32_t Gemma4CohortDecoder::pick(const ForwardResult& out, std::size_t row) const {
    if (out.device_checked) return strix::serve::select_greedy_row(out.vocab, {}, out.selected[row]);
    return strix::serve::select_greedy_row(out.vocab, std::span(out.logits).subspan(row * out.vocab, out.vocab));
}

void Gemma4CohortDecoder::stage_context(Slot& s, const ForwardResult& out, std::size_t first_row, std::size_t rows,
                                        std::span<const std::uint32_t> next, std::span<const std::uint64_t> positions) {
    const auto width = std::size_t(backend_.config().hidden);
    const std::span<const float> hidden = demand(s.draft.get()) != HiddenDemand::none
                                              ? std::span<const float>(out.hidden.data() + first_row * width, rows * width)
                                              : std::span<const float>{};
    s.draft->stage_rows(out.taps.empty() ? std::span<const float>{}
                                         : std::span<const float>(out.taps.data() + first_row * out.tap_width,
                                                                  rows * out.tap_width),
                        hidden, next, positions);
}

void Gemma4CohortDecoder::decode_slots(std::span<const std::uint32_t> slots, std::span<const std::uint32_t> tokens,
                                       std::span<std::uint32_t> top, bool reads_scores) {
    contract(slots.size() == tokens.size() && top.size() == tokens.size(), "Gemma4 cohort: decode window shape");
    logits_.clear();
    logit_rows_ = 0;
    std::vector<std::unique_ptr<KvTxn>> txs;
    std::vector<RowPlan> plans;
    std::vector<std::uint64_t> positions;
    for (std::size_t row = 0; row < slots.size(); ++row) {
        auto& s = slot(slots[row]);
        contract(s.state && !s.tx && s.processed + 1U == s.prompt.size(), "Gemma4 cohort: decode of a slot not decoding");
        require(tokens[row] < backend_.config().vocab, "decode token outside vocabulary");
        txs.push_back(s.state->begin());
        const std::uint64_t position = txs.back()->frontier();
        positions.push_back(position);
        plans.push_back({s.index, s.generation, position, tokens[row], txs.back().get(), row, true,
                         demand(s.draft.get()) != HiddenDemand::none, reads_scores || s.sampled,
                         wants_taps(s.draft.get())});
    }
    auto out = forward(plans);
    for (std::size_t row = 0; row < slots.size(); ++row) top[row] = pick(out, row);
    for (std::size_t row = 0; row < slots.size(); ++row) {
        auto& s = slot(slots[row]);
        if (s.draft) stage_context(s, out, row, 1U, top.subspan(row, 1U), std::span(positions).subspan(row, 1U));
        if (demand(s.draft.get()) != HiddenDemand::none) {
            const auto width = std::size_t(backend_.config().hidden);
            keep_hidden(s, std::span<const float>(out.hidden).subspan(row * width, width));
        }
        txs[row]->commit(1U);
        txs[row].reset();
        if (s.draft) s.draft->publish();
        s.pending = top[row];
        s.has_pending = true;
    }
    if (!out.logits.empty()) {
        logits_ = std::move(out.logits);
        logit_rows_ = slots.size();
    }
}

std::uint32_t Gemma4CohortDecoder::logit_width() const { return backend_.config().vocab; }

void Gemma4CohortDecoder::read_slot_logits(std::uint32_t row, std::span<float> out) const {
    const auto vocab = std::size_t(backend_.config().vocab);
    contract(row < logit_rows_ && out.size() == vocab, "Gemma4 cohort: no exported score row for this read");
    std::copy_n(logits_.begin() + static_cast<std::ptrdiff_t>(row * vocab), vocab, out.begin());
}

void Gemma4CohortDecoder::stage_slot_rows(std::span<const strix::serve::SlotRows> lanes, std::span<const std::uint32_t> tokens,
                                          std::span<std::uint32_t> top) {
    logits_.clear();
    logit_rows_ = 0;
    std::vector<RowPlan> plans;
    std::size_t at = 0;
    try {
        for (const auto& lane : lanes) {
            auto& s = slot(lane.slot);
            contract(s.state && !s.tx && s.processed + 1U == s.prompt.size() && lane.rows >= 1U &&
                         lane.rows <= max_slot_window(),
                     "Gemma4 cohort: a staged window of a slot not decoding");
            s.tx = s.state->begin();
            s.staged_row = at;
            s.staged_position = s.tx->frontier();
            s.staged_rows = lane.rows;
            for (std::uint32_t r = 0; r < lane.rows; ++r, ++at) {
                contract(at < tokens.size(), "Gemma4 cohort: staged tokens do not match the lanes");
                require(tokens[at] < backend_.config().vocab, "draft token outside vocabulary");
                plans.push_back({s.index, s.generation, s.staged_position + r, tokens[at], s.tx.get(), at, true,
                                 demand(s.draft.get()) != HiddenDemand::none, s.sampled, wants_taps(s.draft.get())});
            }
        }
        contract(at == tokens.size() && top.size() == tokens.size(), "Gemma4 cohort: staged tokens do not match the lanes");
        staged_ = forward(plans);
        staged_picks_.resize(at);
        for (std::size_t row = 0; row < at; ++row) staged_picks_[row] = top[row] = pick(staged_, row);
    } catch (...) {
        for (const auto& lane : lanes) {
            if (lane.slot >= slots_.size()) continue;
            auto& s = *slots_[lane.slot];
            s.tx.reset();
            s.staged_rows = 0;
        }
        throw;
    }
}

void Gemma4CohortDecoder::commit_slot_rows(std::span<const strix::serve::SlotRows> lanes, std::span<const std::uint32_t>,
                                           std::span<const std::uint32_t> keep) {
    contract(keep.size() == lanes.size(), "Gemma4 cohort: one kept count per staged lane");
    for (std::size_t i = 0; i < lanes.size(); ++i) {
        auto& s = slot(lanes[i].slot);
        if (!s.tx) continue;  // released since the stage
        const auto kept = keep[i];
        contract(kept <= s.staged_rows, "Gemma4 cohort: kept rows beyond the staged window");
        if (kept == 0U) {
            if (s.draft) s.draft->discard();
            s.tx.reset();  // the overlay is discarded unpublished
            s.staged_rows = 0;
            continue;
        }
        std::vector<std::uint64_t> positions;
        for (std::uint32_t r = 0; r < kept; ++r) positions.push_back(s.staged_position + r);
        const auto next = std::span<const std::uint32_t>(staged_picks_).subspan(s.staged_row, kept);
        if (s.draft) stage_context(s, staged_, s.staged_row, kept, next, positions);
        if (demand(s.draft.get()) != HiddenDemand::none) {
            const auto width = std::size_t(backend_.config().hidden);
            keep_hidden(s, std::span<const float>(staged_.hidden).subspan((s.staged_row + kept - 1U) * width, width));
        }
        s.tx->commit(kept);
        s.tx.reset();
        if (s.draft) s.draft->publish();
        s.pending = next.back();
        s.has_pending = true;
        s.staged_rows = 0;
    }
}

std::uint32_t Gemma4CohortDecoder::proposal_room(const Slot& s, std::uint32_t room) const {
    // Match the Coordinator's context reservation.
    if (!s.draft || !s.state || !s.has_pending || s.state->frontier() + 7U >= backend_.config().max_positions)
        return 0U;
    return std::min(room, draft_k_);
}

void Gemma4CohortDecoder::propose_slots(std::span<const strix::serve::CohortProposal> lanes) {
    for (auto& s : slots_) s->proposal.reset();
    if (lanes.size() < 2U) return;
    contract(lanes.size() <= slots_.size(), "Gemma4 cohort: too many proposal lanes");
    std::array<DraftRoundOffer, kPassRows> offers{};
    std::array<std::optional<DraftSession::RoundProposal>, kPassRows> replies{};
    std::size_t count = 0;
    for (auto lane : lanes) {
        auto& s = slot(lane.lane);
        lane.room = proposal_room(s, lane.room);
        if (!lane.room || lane.output != strix::serve::CohortOutput::greedy ||
            lane.position != s.state->frontier() || lane.pending != s.pending) continue;
        offers[count++] = {s.draft.get(), lane, false};
    }
    strix::serve::collect_host_draft_round(std::span(offers).first(count), std::span(replies).first(count));
    for (std::size_t i = 0; i < count; ++i) {
        const auto& lane = offers[i].lane;
        auto& s = slot(lane.lane);
        s.proposal = std::move(replies[i]);
        s.proposal_room = lane.room;
        s.proposal_position = lane.position;
    }
}

void Gemma4CohortDecoder::propose_slot(std::uint32_t index, std::uint32_t room, std::vector<std::uint32_t>& tokens,
                                       std::vector<double>& probability) {
    tokens.clear();
    probability.clear();
    auto& s = slot(index);
    auto queued = std::exchange(s.proposal, std::nullopt);
    const auto k = proposal_room(s, room);
    if (!k) return;
    const auto position = s.state->frontier();
    const auto draft = queued && s.proposal_position == position && s.proposal_room == k
        ? queued->draft : s.draft->propose_admitted(s.pending, position, k, true);
    require(draft.window <= draft.drafted && draft.drafted <= k, "invalid cohort proposal window");
    for (const auto token : std::span(draft.tokens).first(draft.window))
        require(token < backend_.config().vocab, "draft token outside vocabulary");
    tokens.assign(draft.tokens.begin(), draft.tokens.begin() + draft.window);
}

strix::serve::PrefillGroupCapacity Gemma4CohortDecoder::prefill_group_capacity() const {
    strix::serve::PrefillGroupCapacity capacity;
    const bool batching = chunk_ != 0U && backend_.prefill_batch_supported() &&
                          strix::env_flag_default_on("STRIX_G4_PREFILL_BATCH");
    // A grouped prompt pass keeps the incumbent bound (one native frame of members) at every lane count.
    capacity.members = batching ? std::min<std::size_t>(slots_.size(), kFrameRows) : 1U;
    capacity.rows = capacity.member_rows = chunk_;
    capacity.rejected_class_mask = 1U;  // class 1: a prompt not read by ONE prefill_rows chunk
    capacity.reason = batching ? "gemma4-prefill-batch" : "gemma4-prefill-batch-off";
    return capacity;
}

// Class 0: a whole prompt of `rows` rows before its anchor is ONE prefill_rows chunk alone (9..chunk rows, the
// Coordinator's joinable chunks). Class 1: any other split (forward_rows rows, or more than one chunk).
std::uint32_t Gemma4CohortDecoder::prefill_route_class(std::uint64_t rows) const {
    if (chunk_ == 0U || rows > chunk_) return 1U;
    return prompt_chunk_rows(std::size_t(rows) + 1U, 0U, 0U, chunk_) == rows ? 0U : 1U;
}

void Gemma4CohortDecoder::prefill_slots(std::span<const strix::serve::CohortPrompt> members) {
    struct Item {
        Slot* slot;
        std::unique_ptr<KvTxn> tx;
        std::uint64_t position;
        std::size_t rows;
    };
    std::vector<Item> joined;
    std::size_t used = 0;
    const bool group_requested = strix::serve::prefill_group_auto_requested();
    for (const auto& member : members) {
        auto& s = slot(member.lane);
        if (member.first && !s.restored) start(s);
        s.restored = false;
        contract(bool(s.state), "Gemma4 cohort: grouped prefill of a slot that has not started");
        const auto n = prompt_chunk_rows(s.prompt.size(), s.processed, s.state->frontier(), chunk_);
        const bool one_chunk = member.first && n == member.tokens.size() && n > 8U && used + n <= chunk_ &&
                               std::equal(member.tokens.begin(), member.tokens.end(), s.prompt.begin());
        // Bind the same per-member hidden-demand admission as the Coordinator.
        if (!one_chunk || !backend_.prefill_batch_supported() ||
            (group_requested && backend_.prefill_batch_class(n, demand(s.draft.get())) == 0U)) {
            if (one_chunk && group_requested)
                strix::serve::report_prefill_group_opt_in_refusal("unqualified-prefill-member",
                    strix::profile::DeclineOrigin::request);
            prefill_slot(member.lane, member.tokens, false);
            continue;
        }
        auto tx = s.state->begin();
        const std::uint64_t position = s.state->frontier();
        require(tx->frontier() == position, "prefill transaction frontier");
        joined.push_back({&s, std::move(tx), position, n});
        used += n;
    }
    if (joined.empty()) return;
    HiddenDemand any_hidden = HiddenDemand::none;
    auto any_taps = spec::TapRequest::none;
    std::vector<PrefillItem> items;
    for (const auto& item : joined) {
        any_hidden = merge(any_hidden, demand(item.slot->draft.get()));
        any_taps = merge(any_taps, prompt_taps(item.slot->draft.get()));
        items.push_back({item.tx.get(), {item.slot->prompt.data() + item.slot->processed, item.rows}});
    }
    std::vector<PrefillRows> results;
    if (joined.size() > 1U) {
        ++calls_.prefill_batch;
        results = backend_.prefill_rows_batch(items, any_hidden, any_taps);
        if (results.size() == joined.size() && group_requested)
            strix::serve::report_prefill_group_dispatch(joined.size(), used);
    }
    require(results.empty() || results.size() == joined.size(), "backend batched prefill returned another segment count");
    for (std::size_t k = 0; k < joined.size(); ++k) {
        auto& item = joined[k];
        ++calls_.prefill;
        calls_.prefill_rows += item.rows;
        if (results.empty()) {
            // A solo result can borrow the backend's one reusable workspace.
            // Retire that view before the next solo call overwrites it.
            const auto one = backend_.prefill_rows(*item.tx, items[k].tokens, demand(item.slot->draft.get()),
                                                    prompt_taps(item.slot->draft.get()));
            finish_chunk(*item.slot, *item.tx, one, item.position, item.rows);
        } else {
            finish_chunk(*item.slot, *item.tx, results[k], item.position, item.rows);
        }
        if (item.slot->processed + 1U == item.slot->prompt.size()) {
            item.slot->pending = item.slot->prompt.back();
            item.slot->has_pending = true;
        }
    }
}

strix::serve::PromptPieceRule Gemma4CohortDecoder::prefill_piece_rule() const {
    // Where prefill rows equal decode rows a chunk may end anywhere (the Coordinator's STRIX_G4_SERVE_PREFILL_ROWS cut);
    // a remainder of at most 8 rows rides in its piece, as the Coordinator never leaves it alone. Elsewhere: no cut.
    if (chunk_ != 0U && backend_.prefill_matches_decode()) return {8U, 8U};
    return {};
}

strix::serve::MixedVerifyPass cohort_verify_pass() {
    const auto* value = strix::envcfg::text("STRIX_SERVE_MIXED_SINGLE_PASS");
    if (value == nullptr || *value == 0) return strix::serve::MixedVerifyPass::split;
    return strix::serve::mixed_verify_pass(true, true);
}

strix::serve::CohortConfig cohort_config(const Backend& backend, const Gemma4CohortDecoder& decoder, std::uint32_t decoding_rows) {
    strix::serve::CohortConfig config;
    config.context_draft = false;  // the Coordinator drafts from the engine drafter only
    config.max_draft = decoder.draft_limit();
    config.sampled_drafts = false;  // position-coupled plain sampling uses only the target's scores
    if (decoder.proposes_in_round()) {
        auto& lanes = config.lane_speculation;
        lanes.enabled = true;
        lanes.model_only = true;
        lanes.batch_verify = true;
        // The attached draft session owns model offers at every width, including C1.
        config.exact_schedule = true;
        lanes.max_live = Gemma4CohortDecoder::kPassRows;
        // The cohort route shares rows: its cap is the shared-row default (7) unless STRIX_G4_DRAFT_MULTI_K is set.
        lanes.max_rows = std::min(config.max_draft, MultiStreamConfig::from_environment(true).max_k) + 1U;
        lanes.verify_pass = cohort_verify_pass();
    } else if (config.max_draft) {
        config.max_draft_by_live = {config.max_draft, 0U};
    }
    const auto chunk = backend.prefill_chunk_rows();
    config.prompt_slice = chunk != 0U ? static_cast<std::uint32_t>(chunk) : 64U;
    const auto rule = decoder.prefill_piece_rule();
    if (rule.cuttable() && decoding_rows < config.prompt_slice &&
        std::uint64_t{decoding_rows} / rule.align * rule.align > 2ULL * rule.short_rows + rule.align)
        config.prompt_slice_decoding = decoding_rows;
    config.prompt_group.max_rows = config.prompt_slice;
    config.prompt_group.short_rows = config.prompt_slice + 1U;  // whole prompts of at most one chunk group
    // Pacing of the Coordinator: every round prefills the waiting prompts' chunks (batched) and decodes; a prompt never
    // waits for decode time (prompt_share 0). The shared default share 1 holds the next admission until the decoders
    // got as many ms as the previous prompt pass took.
    config.prompt_share = 0.0;
    return config;
}

}  // namespace strix::gemma4::engine
