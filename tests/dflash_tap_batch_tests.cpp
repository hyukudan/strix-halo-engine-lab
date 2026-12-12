// The step observer checks every physical row, including those of a padded arena. Compare the shared device
// functors on the host against one validated launch per row. No per-model geometry or device SDK required.
#include "strix/spec/dflash/post_mix_capture.hpp"
#include "strix/spec/dflash/post_mix_ledger.hpp"
#include "strix/spec/target_tap.hpp"

#include <array>
#include <cstdint>
#include <limits>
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
            if (batch) tap::PitchedTapCopy{op.copy, std::size_t{pitch}}(i);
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
