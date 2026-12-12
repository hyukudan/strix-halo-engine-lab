// The step observer checks every physical row, including those of a padded arena. Compare the shared device
// functors on the host against one validated launch per row. No per-model geometry or device SDK required.
#include "strix/spec/dflash/post_mix_capture.hpp"
#include "strix/spec/dflash/post_mix_ledger.hpp"
#include "strix/spec/dflash/post_mix_steps.hpp"
#include "strix/spec/target_tap.hpp"
#include "strix/core/row_index.hpp"

#include <array>
#include <cstdint>
#include <limits>
#include <optional>
#include <stdexcept>
#include <type_traits>
#include <vector>

namespace {
using strix::spec::dflash::PostMixTapBatch;
using strix::spec::dflash::PostMixTapLedger;
using strix::spec::dflash::PostMixTapRow;
using strix::spec::dflash::PostMixTapRun;
using strix::spec::TargetTapPoint;
namespace tap = strix::spec::target_tap;

void check(bool condition, const char* text) {
    if (!condition) throw std::runtime_error(text);
}

void row_mapping() {
    using strix::core::rows::RowIndex32;
    static_assert(RowIndex32(1U, UINT32_MAX)(UINT32_MAX - 1U).row == UINT32_MAX - 1U);
    static_assert(RowIndex32(10240U, UINT32_MAX)(20479U).column == 10239U);
    const auto verify = [](std::uint32_t width, std::uint32_t element) {
        const auto [row, column] = RowIndex32(width, UINT32_MAX)(element);
        check(row == element / width && column == element % width, "row index differs from integer division");
    };
    for (unsigned w = 1U; w <= 129U; ++w)
        for (unsigned i = 0U; i < 8192U; ++i) verify(w, i);
    for (const auto w : {1U, 2U, 3U, 2047U, 2048U, 2049U, 10240U, 65537U, 0x80000000U, UINT32_MAX}) {
        const auto boundary = RowIndex32::max_rows(w) * w;
        for (const auto i : {0U, w - 1U, w, boundary - 1U, boundary, UINT32_MAX - 1U, UINT32_MAX}) verify(w, i);
    }
    std::uint32_t seed = 0x72bb15U;
    const auto next = [&] { return seed = 1664525U * seed + 1013904223U; };
    for (unsigned n = 0U; n < 100000U; ++n) {
        const auto width = next() | 1U;
        verify(width, next());
        verify((width >> 16U) + 1U, next());
    }
    for (const auto width : {0U, 1U}) {
        bool refused = false;
        try { (void)RowIndex32(width, std::uint64_t{UINT32_MAX} + width); }
        catch (const std::invalid_argument&) { refused = true; }
        check(refused, "invalid launch extent admitted");
    }
    const std::array layers{0U};
    const auto contract = strix::spec::TargetTapContract::post_mix_stream0(1U, 1U, layers);
    const std::array<std::uint16_t, 2U> input{0x3f80U, 0x4000U};
    std::array<std::uint16_t, 4U> output{};
    unsigned failed = 0U;
    for (const auto slots : {3U, 4U}) {
        const auto op = tap::copy_post_mix_stream0(contract, 1U, 0U, input.data(), input.size(),
            output.data(), UINT64_C(0x1ffffffff), slots, &failed);
        bool refused = false;
        try {
            const tap::PitchedTapCopy copy{op.copy, 1U, op.elements};
            for (std::size_t i = 0; i < op.elements; ++i) copy(i);
        } catch (const std::invalid_argument&) { refused = true; }
        check(refused == (slots == 3U), "invalid mask geometry");
    }
    check(output[3] == input[0] && output[0] == input[1] && !failed, "64-bit tap wrap");
}

struct Site {
    std::optional<unsigned> capture_layer(const PostMixTapRow& row) const { return row.layer; }
    bool writes_tap_row(const PostMixTapRow& row) const { return row.bytes == 64U; }
};

struct Recorder {
    PostMixTapBatch batch{4096U};
    std::vector<PostMixTapRun> launches;
    unsigned finishes = 0U;
    bool fail = false;
    void emit(const PostMixTapRun& run) { launches.push_back(run); }
};

struct Store {
    Recorder& recorder;
    const char* operator()(unsigned, const PostMixTapRow& row) const {
        recorder.batch.push(row, [&](const auto& run) { recorder.emit(run); });
        return nullptr;
    }
    const char* finish_step() const {
        ++recorder.finishes;
        recorder.batch.flush([&](const auto& run) { recorder.emit(run); });
        return recorder.fail ? "launch" : nullptr;
    }
};

void steps() {
    using Steps = strix::spec::dflash::PostMixStepTaps<Site, PostMixTapRow, Store>;
    const Site site;
    Recorder record;
    constexpr unsigned prompt = 1U << 20U, tile = 16384U, keep = 2048U;
    Steps taps(site, Store{record}, prompt + 64U, keep);
    std::uint64_t first = 0U;
    unsigned lookups = 0U;
    const auto row = [&](unsigned r) {
        ++lookups;
        return PostMixTapRow{3U, first + r, 1024U + r * 80U, 64U, 2U, 7U, nullptr};
    };
    taps.begin_prompt(prompt);
    for (; first < prompt; first += tile) taps.block(row, tile);
    check(taps.stopped().empty() && taps.rows() == keep + 1U && record.launches.size() == 2U &&
          record.launches[0].first.position == 0U && record.launches[0].count == 1U &&
          record.launches[1].first.position == prompt - keep && record.launches[1].count == keep &&
          record.launches[1].pitch == 80U, "long prompt should keep only the marker and the last window");
    check(lookups == prompt / tile + keep && record.finishes == 2U, "resolved rows below the floor");
    first = 0U;
    taps.begin_prompt(9U);
    taps.block(row, 9U);
    check(record.launches.back().count == 9U, "a shorter request inherited an old floor");
    first = 9U;
    taps.tap(row(0U));
    check(record.launches.back().count == 1U && record.finishes == 4U, "serial row outlived its producer");
    first = 10U;
    taps.window([&](unsigned r) {
        if (r >= 3U) throw std::invalid_argument("end of this lane");
        return row(r);
    }, 8U);
    check(taps.stopped().empty() && record.launches.back().count == 3U && record.finishes == 5U,
          "short lane lost its last run");
    first = 13U;
    taps.block([&](unsigned r) {
        auto value = row(r);
        if (r == 2U) value.bytes = 0U;
        return value;
    }, tile / 16U);
    check(!taps.stopped().empty() && record.launches.back().count == 2U && record.finishes == 6U,
          "invalid context left a borrowed row pending");
    record.fail = true;
    Steps failed(site, Store{record}, prompt, keep);
    failed.window(row, 8U);
    check(failed.stopped() == "launch" && record.finishes == 7U, "ignored the flush failure");
    // Compare every retained logical row with a direct scan for unknown, finite and full contexts.
    for (unsigned n = 1U; n <= 80U; ++n)
        for (const auto width : {0U, 1U, 5U, 23U, 80U})
            for (const auto chunk : {1U, 3U, 7U, 32U, 128U}) {
                Recorder fixture;
                Steps lane(site, Store{fixture}, n, width);
                lane.begin_prompt(n);
                for (first = 0U; first < n; first += chunk)
                    lane.block(row, std::min(chunk, n - static_cast<unsigned>(first)));
                std::vector<std::uint64_t> have, want;
                for (const auto& run : fixture.launches)
                    for (unsigned i = 0U; i < run.count; ++i) have.push_back(run.first.position + i);
                for (auto i = 0U; i < n; ++i)
                    if (!i || !width || n - i <= width) want.push_back(i);
                check(lane.stopped().empty() && have == want, "prompt suffix differs from the direct reference");
            }
}

void runs() {
    std::vector<PostMixTapRun> out;
    const auto emit = [&](PostMixTapRun run) { out.push_back(run); };
    PostMixTapBatch batch(8U);
    PostMixTapRow row{3U, 15U, 1024U, 64U, 2U, 7U, nullptr};
    const auto push = [&](unsigned pitch) {
        batch.push(row, emit);
        ++row.position;
        row.address += pitch;
    };
    push(80U);
    push(80U);
    push(72U);
    push(72U);
    push(72U);
    batch.flush(emit);
    batch.flush(emit);
    check(out.size() == 2U && out[0].count == 3U && out[0].pitch == 80U && out[1].count == 2U &&
          out[1].pitch == 72U && out[1].first.position == 18U, "pitch discontinuity or step boundary");
    out.clear();
    push(64U);
    ++row.position;
    push(64U);
    ++row.layer;
    push(64U);
    ++row.allocation_generation;
    push(64U);
    row.producer = &batch;
    push(64U);
    row.element_bytes = 4U;
    push(64U);
    row.bytes = 48U;
    push(16U);
    push(64U);
    row.address -= 192U;
    push(64U);
    batch.flush(emit);
    check(out.size() == 9U, "merged across a gap, generation, stream, width, overlap or backwards address");
    for (const auto& run : out) check(run.count == 1U, "unsafe multi-row run");
    out.clear();
    for (unsigned i = 0U; i < 17U; ++i) push(64U);
    batch.flush(emit);
    check(out.size() == 3U && out[0].count == 8U && out[1].count == 8U && out[2].count == 1U,
          "more than one write per slot");
    PostMixTapBatch flat(1U);
    out.clear();
    flat.push(row, emit);
    check(out.size() == 1U, "off must enqueue immediately");
    for (const auto bad : {std::uintptr_t{0U}, std::uintptr_t{3U}, UINTPTR_MAX - 3U}) {
        row.address = bad;
        bool refused = false;
        try { flat.push(row, emit); } catch (const std::invalid_argument&) { refused = true; }
        check(refused && out.size() == 1U, "invalid source address accepted");
    }
    row.address = 1024U;
    batch.push(row, emit);
    try { batch.flush([](const auto&) { throw std::runtime_error("launch"); }); }
    catch (const std::runtime_error&) {}
    batch.flush(emit);
    check(out.size() == 1U, "a failed step retained a borrowed pointer");
}

void masks() {
    PostMixTapLedger ledger(2U, 1024U, 8U);
    ledger.begin_sequence();
    auto action = ledger.capture_rows(0U, 0U, 1U);
    check(action.restart && !action.skip, "lost restart");
    action = ledger.capture_rows(0U, 6U, 8U);
    check(!action.restart && !action.skip, "bad suffix");
    action = ledger.capture_rows(1U, 3U, 8U);
    check(action.skip == 3U && !ledger.complete(5U) && ledger.complete(6U) && ledger.complete(10U),
          "retired prefix copied through a live alias");
    check(ledger.commit_through(11U, 5U) && ledger.serves(11U, 5U), "partial commit");
    for (const auto first : {11U, 1023U}) {
        bool refused = false;
        try { (void)ledger.capture_rows(0U, first, first == 11U ? 9U : 2U); }
        catch (const std::invalid_argument&) { refused = true; }
        check(refused && ledger.pending_rows() == 0U, "invalid run touched pending masks");
    }
}

template <class T>
void equivalent(TargetTapPoint point, unsigned padding, unsigned slots, bool nonfinite) {
    constexpr unsigned count = 7U, first = 13U, hidden = 9U;
    constexpr std::array layers{0U, 3U};
    const auto contract = strix::spec::TargetTapContract::at(point, hidden, 3U, layers);
    const auto pitch = hidden * contract.source_streams() + padding;
    const auto value = [](float x) -> T {
        if constexpr (std::is_same_v<T, float>) return x;
        else return strix::attn::cache_rows::encode(x);
    };
    const auto inf = value(std::numeric_limits<float>::infinity());
    std::vector<T> input(pitch * count, inf);
    for (unsigned r = 0U; r < count; ++r)
        for (unsigned i = 0U; i < pitch - padding; ++i)
            input[r * pitch + i] = value((static_cast<float>(r * pitch + i) - 30.0F) / 17.0F);
    if (nonfinite) input[3U * pitch + 4U] = inf;
    std::vector<std::uint16_t> one((slots ? slots : first + count) * contract.tap_width(), 0xabcdU), many = one;
    unsigned failed_one = 0U, failed_many = 0U;
    const auto run = [&](const auto& op, bool batch) {
        for (std::size_t i = 0U; i < op.elements; ++i) {
            if (batch) tap::PitchedTapCopy{op.copy, std::size_t{pitch}, op.elements}(i);
            else op.copy(i);
        }
    };
    for (const auto layer : layers) {
        const auto copy = [&](const T* src, unsigned n, std::uint16_t* plane, unsigned p, unsigned* failure) {
            if (point == TargetTapPoint::post_mix_stream_mean)
                run(tap::copy_post_mix_stream_mean(contract, 4U, layer, src, n, plane, p, slots, failure), n > 1U);
            else
                run(tap::copy_post_mix_stream0(contract, 4U, layer, src, n, plane, p, slots, failure), n > 1U);
        };
        for (unsigned r = 0U; r < count; ++r)
            copy(input.data() + r * pitch, 1U, one.data(), first + r, &failed_one);
        copy(input.data(), count, many.data(), first, &failed_many);
    }
    check(many == one && failed_one == failed_many && failed_one == static_cast<unsigned>(nonfinite),
          "pitched copy changed BF16 stores, padding or the failure word");
}
}  // namespace

int main() {
    row_mapping();
    steps();
    runs();
    masks();
    for (const auto point : {TargetTapPoint::block_input, TargetTapPoint::post_mix_stream0,
                             TargetTapPoint::post_mix_stream_mean})
        for (const auto padding : {0U, 16U})
            for (const auto slots : {0U, 16U})
                for (const bool invalid : {false, true}) {
                    equivalent<float>(point, padding, slots, invalid);
                    equivalent<std::uint16_t>(point, padding, slots, invalid);
                }
}
