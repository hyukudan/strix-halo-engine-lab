// Host-only tests for the shared conversation lane home (strix/serve/conversation_lane_cache.hpp), both storage
// forms. Invariant under test: retention is optional, and a capture that fails (returns nothing, returns another
// size, throws) stores nothing AND evicts nothing: the entries kept before it are still there and still restore.
#include "strix/serve/conversation_lane_cache.hpp"

#include <cstdint>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

using namespace strix::serve;

namespace {

int failures = 0;
void check(bool value, const std::string& label) {
    if (!value) {
        ++failures;
        std::cerr << "FAIL: " << label << '\n';
    }
}

enum class Fault { none, empty, wrong_size, throws };

class FakeBackend final : public CohortBackend {
public:
    explicit FakeBackend(bool paged) : paged_(paged) {}
    std::uint32_t lanes() const override { return 4U; }
    std::uint32_t rows_per_forward() const override { return 64U; }
    std::uint32_t max_positions() const override { return 4096U; }
    void prefill(std::uint32_t, std::span<const std::uint32_t>, bool) override {}
    void verify(std::span<const CohortGroup>, std::span<const std::uint32_t>, std::span<std::uint32_t>) override {}
    void commit(std::span<const std::uint32_t>) override {}
    void release(std::uint32_t) override {}

    struct Image final : CohortPrefixImage {
        explicit Image(std::uint64_t n) : rows(n) {}
        std::uint64_t rows;
    };
    unsigned paged_kv_block_rows() const override { return paged_ ? 16U : 0U; }
    std::uint64_t lane_prefix_bytes(std::uint32_t, std::uint64_t rows) override { return rows * 4U; }
    std::unique_ptr<const CohortPrefixImage> capture_lane_prefix(std::uint32_t, std::uint64_t rows) override {
        ++captures;
        if (fault == Fault::throws) throw std::runtime_error("capture failed");
        if (fault != Fault::none) return nullptr;
        return std::make_unique<Image>(rows);
    }
    bool restore_lane_prefix(std::uint32_t, std::uint64_t rows, const CohortPrefixImage& image) override {
        return dynamic_cast<const Image&>(image).rows == rows;
    }

    std::uint64_t lane_checkpoint_bytes(std::uint32_t, std::uint64_t rows) override { return rows * 4U; }
    std::vector<std::uint8_t> capture_lane_checkpoint(std::uint32_t, std::uint64_t rows) override {
        ++captures;
        if (fault == Fault::throws) throw std::runtime_error("capture failed");
        if (fault == Fault::empty) return {};
        return std::vector<std::uint8_t>(static_cast<std::size_t>(rows * 4U + (fault == Fault::wrong_size ? 1U : 0U)),
                                         static_cast<std::uint8_t>(rows));
    }
    bool restore_lane_checkpoint(std::uint32_t, std::uint64_t rows, std::span<const std::uint8_t> state) override {
        return state.size() == rows * 4U;
    }

    bool whole = false;
    bool prefill_emits_first() const override { return whole; }
    Fault fault = Fault::none;
    unsigned captures = 0;

private:
    bool paged_;
};

CohortRequest request(std::uint32_t seed, std::size_t tokens) {
    CohortRequest r;
    r.id = seed;
    for (std::size_t i = 0; i < tokens; ++i) r.prompt.push_back(seed * 1000U + static_cast<std::uint32_t>(i));
    return r;
}

std::span<const std::uint32_t> key(const CohortRequest& r, std::size_t rows) {
    return std::span<const std::uint32_t>(r.prompt).first(rows);
}

constexpr std::uint32_t kSlice = 16U;

// Paged home with room for exactly one 16-row image: storing a second needs the first evicted.
void test_paged(Fault fault, const char* name) {
    const std::string tag = std::string("paged ") + name + ": ";
    FakeBackend backend(true);
    const auto one = ConversationKeep::charged_bytes(16U * 4U + 64U, 16U);
    ConversationLaneCache home(backend, one, kSlice, ConversationLaneCache::Storage::paged);
    const auto warm = request(1U, 20U), next = request(2U, 20U);
    home.prefill_checkpoint(0U, warm, key(warm, 16U));
    check(home.entries() == 1U && home.retained_bytes() == one, tag + "the warm entry is kept");
    check(home.admit(1U, warm) == 16U, tag + "the warm entry restores");

    backend.fault = fault;
    const auto before = backend.captures;
    home.prefill_checkpoint(2U, next, key(next, 16U));
    check(backend.captures == before + 1U, tag + "the capture ran");
    if (fault == Fault::none) {
        check(home.entries() == 1U && home.retained_bytes() == one, tag + "the new entry replaced the oldest");
        check(home.admit(1U, next) == 16U && home.admit(1U, warm) == 0U, tag + "the new entry restores, the old is gone");
        return;
    }
    check(home.entries() == 1U && home.retained_bytes() == one, tag + "a failed capture evicts nothing");
    check(home.has_paged_prefix(warm) && home.admit(3U, warm) == 16U, tag + "the warm entry still restores");
    check(!home.has_paged_prefix(next) && home.admit(3U, next) == 0U, tag + "nothing was stored for the failed capture");

    // the home recovers: the same checkpoint succeeds once the backend captures again
    backend.fault = Fault::none;
    home.prefill_checkpoint(2U, next, key(next, 16U));
    check(home.entries() == 1U && home.admit(1U, next) == 16U, tag + "a later capture is kept");
}

// An image that can never fit is refused before the capture and before any eviction.
void test_prompt_leaf(bool paged) {
    FakeBackend backend(paged);
    backend.whole = true;
    const auto storage = paged ? ConversationLaneCache::Storage::paged : ConversationLaneCache::Storage::lane;
    const auto r = request(1U, kSlice);
    const strix::session::PromptLeafKey plan{"private", "ids", "solo", "exact", 1, 3};
    const float scores[]{1.0F, 2.0F, -0.0F};
    auto row = strix::session::PromptLeaf::seal(plan, r.prompt, scores);
    ConversationLaneCache home(backend, 16384U, kSlice, storage);
    home.prompt_leaf(0, r, r.prompt, row);
    check(home.entries() == 1 && home.retained_bytes() >= row->bytes() + std::span(r.prompt).size_bytes(),
          "retained leaf accounts for scores");
    std::shared_ptr<const strix::session::PromptLeaf> lease;
    const auto lane = paged ? 1U : 0U;
    check(home.admit_with_leaf(lane, r, plan, lease) == kSlice && lease && lease->logits[1] == scores[1],
          "exact prompt restores complete state and row");
    home.retire(lane, r, r.prompt, true);
    auto stale = plan;
    ++stale.generation;
    check(!home.admit_with_leaf(lane, r, stale, lease) && !lease, "stale plans never reuse a leaf");
    if (!paged) check(home.entries() == 0U, "lane reuse forgets borrowed history");
    else {
        const auto bytes = home.retained_bytes();
        ConversationLaneCache bounded(backend, bytes, kSlice, storage);
        bounded.prompt_leaf(0, r, r.prompt, row);
        auto different = request(3, kSlice);
        bounded.prompt_leaf(1, different, different.prompt, row);
        check(!bounded.admit_with_leaf(lane, different, plan, lease), "refuse same-length foreign leaf");
        bounded.prompt_leaf(1, different, different.prompt,
                            strix::session::PromptLeaf::seal(plan, different.prompt, scores));
        check(bounded.entries() == 1U && !bounded.admit_with_leaf(lane, r, plan, lease) && !lease,
              "paged eviction drops the corresponding score");
        check(bounded.admit_with_leaf(lane, different, plan, lease) == kSlice && lease,
              "new generation owns both payloads");
    }
}

void test_paged_oversize() {
    FakeBackend backend(true);
    const auto one = ConversationKeep::charged_bytes(16U * 4U + 64U, 16U);
    ConversationLaneCache home(backend, one, kSlice, ConversationLaneCache::Storage::paged);
    const auto warm = request(3U, 20U), big = request(4U, 40U);
    home.prefill_checkpoint(0U, warm, key(warm, 16U));
    const auto before = backend.captures;
    home.prefill_checkpoint(1U, big, key(big, 32U));
    check(backend.captures == before, "paged oversize: no capture for an image above the budget");
    check(home.entries() == 1U && home.admit(2U, warm) == 16U, "paged oversize: the warm entry stays");
}

// Lane form: lane 0 holds a 16-row checkpoint; a deeper checkpoint on the same lane replaces it only when its
// capture succeeds.
void test_lane(Fault fault, const char* name) {
    const std::string tag = std::string("lane ") + name + ": ";
    FakeBackend backend(false);
    ConversationLaneCache home(backend, std::uint64_t{1} << 20U, kSlice);
    auto longer = request(5U, 36U);   // checkpoint at 32 rows
    auto shorter = longer;            // the same conversation one slice earlier: checkpoint at 16 rows
    shorter.prompt.resize(20U);
    home.prefill_checkpoint(0U, shorter, key(shorter, 16U));
    check(home.entries() == 1U && home.resident_prefix_rows(0U, shorter) == 16U, tag + "the first checkpoint is kept");
    const auto bytes = home.retained_bytes();

    backend.fault = fault;
    const auto before = backend.captures;
    home.prefill_checkpoint(0U, longer, key(longer, 32U));
    check(backend.captures == before + 1U, tag + "the capture ran");
    if (fault == Fault::none) {
        check(home.entries() == 1U && home.resident_prefix_rows(0U, longer) == 32U, tag + "the deeper checkpoint replaced it");
        check(home.admit(0U, longer) == 32U, tag + "the deeper checkpoint restores");
        return;
    }
    check(home.entries() == 1U && home.retained_bytes() == bytes, tag + "a failed capture keeps the previous checkpoint");
    check(home.resident_prefix_rows(0U, shorter) == 16U, tag + "the previous checkpoint still matches its conversation");
    check(home.admit(0U, shorter) == 16U, tag + "the previous checkpoint still restores");

    backend.fault = Fault::none;
    home.prefill_checkpoint(0U, longer, key(longer, 32U));
    check(home.entries() == 1U && home.resident_prefix_rows(0U, longer) == 32U, tag + "a later capture replaces it");
}

}  // namespace

int main() {
    test_prompt_leaf(true);
    test_prompt_leaf(false);
    test_paged(Fault::none, "ok");
    test_paged(Fault::empty, "null capture");
    test_paged(Fault::throws, "throwing capture");
    test_paged_oversize();
    test_lane(Fault::none, "ok");
    test_lane(Fault::empty, "empty capture");
    test_lane(Fault::wrong_size, "capture of another size");
    test_lane(Fault::throws, "throwing capture");
    if (failures != 0) {
        std::cerr << failures << " failure(s)\n";
        return 1;
    }
    std::cout << "conversation lane cache tests passed\n";
    return 0;
}
