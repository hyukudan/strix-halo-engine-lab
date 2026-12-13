// Host proofs for the device PLE lookup (strix/ple_device_gather.hpp, strix/weight/formats/ggml_exact.hpp):
//   - the per-element Q5_1 and Q8_0 decoders the device gather binds give the bits of the host row decode
//     (ggml_dequant::dequantize_row, what the file lookup rounds to BF16), also under a fused multiply-add;
//   - a gather through the hot row cache equals the direct gather bit for bit for any row stream, slot
//     count and thread order, and each slot has one writer per fill;
//   - cache geometry and the captured-graph device mode admission.
#include "strix/ggml_dequant.hpp"
#include "strix/numeric/bf16_bits.hpp"
#include "strix/ple_device_gather.hpp"
#include "strix/weight/formats/ggml_exact.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <numeric>
#include <span>
#include <string_view>
#include <vector>

namespace {

using namespace strix;
using namespace strix::ple_device;

int failures = 0;

void expect(bool ok, const char* what) {
    if (!ok) {
        ++failures;
        std::fprintf(stderr, "FAIL %s\n", what);
    }
}

std::uint64_t mix(std::uint64_t x) {
    x ^= x >> 33U;
    x *= 0xff51afd7ed558ccdULL;
    x ^= x >> 33U;
    x *= 0xc4ceb9fe1a85ec53ULL;
    return x ^ (x >> 33U);
}

// fp16 bit patterns that exercise zero, subnormal, normal, both signs and (when asked) the non-finite class.
std::uint16_t scale_bits(std::uint64_t seed, bool allow_non_finite) {
    const auto r = mix(seed);
    switch (r % 9U) {
    case 0: return 0x0000U;
    case 1: return 0x8000U;
    case 2: return static_cast<std::uint16_t>(1U + (r >> 8U) % 0x3ffU);             // subnormal
    case 3: return static_cast<std::uint16_t>(0x8000U | (1U + (r >> 8U) % 0x3ffU));  // negative subnormal
    case 4: return 0x7bffU;                                                           // largest finite
    case 5:
        if (allow_non_finite) return static_cast<std::uint16_t>(0x7c00U | ((r >> 8U) % 0x400U) | ((r >> 20U) & 0x8000U));
        [[fallthrough]];
    default: {
        const auto bits = static_cast<std::uint16_t>(r >> 16U);
        return (bits & 0x7c00U) == 0x7c00U ? static_cast<std::uint16_t>(bits & 0xbfffU) : bits;
    }
    }
}

constexpr std::uint32_t kQ5_1 = 7U, kQ8_0 = 8U, kBf16 = 30U;

void test_q5_1_exact() {
    std::array<std::byte, 24> block{};
    std::array<float, 32> reference{};
    std::uint64_t compared = 0, refused = 0;
    for (std::uint64_t trial = 0; trial < 200000U; ++trial) {
        const auto d = scale_bits(trial * 2U + 1U, true), m = scale_bits(trial * 2U + 2U, true);
        block[0] = static_cast<std::byte>(d & 255U);
        block[1] = static_cast<std::byte>(d >> 8U);
        block[2] = static_cast<std::byte>(m & 255U);
        block[3] = static_cast<std::byte>(m >> 8U);
        for (std::size_t i = 4; i < block.size(); ++i) block[i] = static_cast<std::byte>(mix(trial * 131U + i) & 255U);
        const auto* bytes = reinterpret_cast<const std::uint8_t*>(block.data());
        ggml_dequant::dequantize_row(kQ5_1, block, reference);
        const bool finite = std::all_of(reference.begin(), reference.end(), [](float v) { return std::isfinite(v); });
        // The device refuses a block exactly when the host lookup throws for it.
        if (weight::ggml_exact::q5_1_finite(bytes) != finite) {
            expect(false, "Q5_1 finite test differs from the host decode");
            return;
        }
        if (!finite) {
            ++refused;
            continue;
        }
        const float scale = ggml_dequant::fp16(d), minimum = ggml_dequant::fp16(m);
        for (std::uint32_t i = 0; i < 32U; ++i) {
            const float value = weight::ggml_exact::q5_1_value(bytes, i);
            const auto bits = std::bit_cast<std::uint32_t>(value);
            if (bits != std::bit_cast<std::uint32_t>(reference[i])) {
                expect(false, "Q5_1 element differs from the host row decode");
                return;
            }
            // The code times the scale is exact, so a contracted multiply-add gives the same bits.
            const std::uint32_t high = (bytes[4U + i / 8U] >> (i % 8U)) & 1U;
            const std::uint32_t nibble = i < 16U ? bytes[8U + i] & 0x0fU : bytes[8U + i - 16U] >> 4U;
            const float fused = std::fma(static_cast<float>(nibble | (high << 4U)), scale, minimum);
            if (std::bit_cast<std::uint32_t>(fused) != bits) {
                expect(false, "Q5_1 fused multiply-add differs from multiply then add");
                return;
            }
            if (numeric::bf16_bits::float_to_bf16(value) != numeric::bf16_bits::rne(bits)) {
                expect(false, "Q5_1 BF16 rounding differs");
                return;
            }
            ++compared;
        }
    }
    expect(compared > 4000000U && refused > 1000U, "Q5_1 coverage of finite and refused blocks");
}

void test_q8_0_exact() {
    std::array<std::byte, 34> block{};
    std::array<float, 32> reference{};
    for (std::uint64_t trial = 0; trial < 50000U; ++trial) {
        const auto d = scale_bits(trial + 77U, false);
        block[0] = static_cast<std::byte>(d & 255U);
        block[1] = static_cast<std::byte>(d >> 8U);
        for (std::size_t i = 2; i < block.size(); ++i) block[i] = static_cast<std::byte>(mix(trial * 37U + i) & 255U);
        ggml_dequant::dequantize_row(kQ8_0, block, reference);
        const auto* bytes = reinterpret_cast<const std::uint8_t*>(block.data());
        for (std::uint32_t i = 0; i < 32U; ++i)
            if (std::bit_cast<std::uint32_t>(weight::ggml_exact::q8_0_value(bytes, i)) !=
                std::bit_cast<std::uint32_t>(reference[i])) {
                expect(false, "Q8_0 element differs from the host row decode");
                return;
            }
    }
}

// A synthetic resident table of `rows` x `width` in one of the device formats, and its direct gather: the
// bits the host file lookup produces (dequantize_row, then BF16 round to nearest even).
struct Table {
    std::uint32_t type = 0, width = 0;
    std::uint64_t row_bytes = 0;
    std::vector<std::byte> bytes;

    Table(std::uint32_t table_type, std::uint32_t table_width, std::uint64_t rows, std::uint64_t seed)
        : type(table_type), width(table_width), row_bytes(ple_resident_row_bytes(table_type, table_width)),
          bytes(static_cast<std::size_t>(rows * row_bytes)) {
        for (std::size_t i = 0; i < bytes.size(); ++i) bytes[i] = static_cast<std::byte>(mix(seed + i) & 255U);
        if (type == kBf16) return;
        const std::size_t block = type == kQ5_1 ? 24U : 34U;  // keep every fp16 header finite
        for (std::size_t at = 0; at < bytes.size(); at += block)
            for (std::size_t header = 0; header < (type == kQ5_1 ? 2U : 1U); ++header) {
                const auto bits = scale_bits(seed * 3U + at + header, false);
                bytes[at + header * 2U] = static_cast<std::byte>(bits & 255U);
                bytes[at + header * 2U + 1U] = static_cast<std::byte>(bits >> 8U);
            }
    }

    // Element (row, feature) exactly as the device gather kernel decodes it.
    [[nodiscard]] std::uint16_t device_element(std::uint64_t row, std::uint32_t feature) const {
        const auto* data = reinterpret_cast<const std::uint8_t*>(bytes.data());
        if (type == kBf16) return weight::ggml_exact::load16(data + (row * width + feature) * 2U);
        if (type == kQ8_0)
            return numeric::bf16_bits::float_to_bf16(
                weight::ggml_exact::q8_0_value(data + (row * (width / 32U) + feature / 32U) * 34U, feature % 32U));
        return numeric::bf16_bits::float_to_bf16(
            weight::ggml_exact::q5_1_value(data + (row * (width / 32U) + feature / 32U) * 24U, feature % 32U));
    }

    // The host lookup's row: whole-row reference decode, BF16 round to nearest even.
    [[nodiscard]] std::vector<std::uint16_t> host_row(std::uint64_t row) const {
        std::vector<std::uint16_t> out(width);
        const std::span<const std::byte> stored(bytes.data() + static_cast<std::size_t>(row * row_bytes),
                                                static_cast<std::size_t>(row_bytes));
        if (type == kBf16) {
            const auto* data = reinterpret_cast<const std::uint8_t*>(stored.data());
            for (std::uint32_t i = 0; i < width; ++i) out[i] = weight::ggml_exact::load16(data + i * 2U);
            return out;
        }
        std::vector<float> values(width);
        ggml_dequant::dequantize_row(type, stored, values);
        for (std::uint32_t i = 0; i < width; ++i)
            out[i] = numeric::bf16_bits::rne(std::bit_cast<std::uint32_t>(values[i]));
        return out;
    }
};

// Host model of the two device kernels over the cache arrays. `order` permutes the (head, feature) threads
// of each kernel to show the result does not depend on scheduling.
struct CacheModel {
    HotCacheLayout layout;
    std::uint32_t width;
    std::vector<std::uint64_t> tags;
    std::vector<std::uint16_t> rows;
    std::vector<std::uint64_t> words;  // per head: table row id and hit bit (hot_cache_fill_word)
    std::uint64_t hits = 0, misses = 0;

    CacheModel(HotCacheLayout cache, std::uint32_t head_dim, std::uint32_t heads)
        : layout(cache), width(head_dim), tags(static_cast<std::size_t>(cache.slots), 0U),
          rows(static_cast<std::size_t>(cache.slots) * head_dim, 0xdeadU), words(heads, 0U) {}

    void gather(const Table& table, std::span<const std::uint64_t> row_ids, std::span<const std::uint32_t> order,
                std::span<std::uint16_t> gathered) {
        for (const auto element : order) {
            const auto head = element / width, feature = element % width;
            const auto row = row_ids[head];
            const auto slot = static_cast<std::size_t>(hot_cache_slot(row, layout.shift));
            const bool hit = tags[slot] == hot_cache_tag(row);
            if (feature == 0U) {
                ++(hit ? hits : misses);
                words[head] = hot_cache_fill_word(row, hit);  // what the probe leaves for the fill
            }
            gathered[element] = hit ? rows[slot * width + feature] : table.device_element(row, feature);
        }
    }

    // Fill from the words the last gather left. The device rule stores an owner only when its probe missed
    // (hot_cache_fill_stores); every_owner = true stores every slot owner (hot_cache_fill_owner), the
    // reference the skip must equal. Returns the number of slots that stored a tag.
    std::uint32_t fill(std::span<const std::uint32_t> order, std::span<const std::uint16_t> gathered,
                       bool every_owner = false) {
        std::uint32_t writers = 0;
        for (const auto element : order) {
            const auto head = element / width, feature = element % width;
            const bool stores = every_owner ? hot_cache_fill_owner(words.data(), head, layout.shift)
                                            : hot_cache_fill_stores(words.data(), head, layout.shift);
            if (!stores) continue;
            const auto row = hot_cache_fill_row(words[head]);
            const auto slot = static_cast<std::size_t>(hot_cache_slot(row, layout.shift));
            rows[slot * width + feature] = gathered[element];
            if (feature == 0U) {
                tags[slot] = hot_cache_tag(row);
                ++writers;
            }
        }
        return writers;
    }
};

void test_cached_gather(std::uint32_t type, std::uint64_t cache_bytes, std::uint64_t seed, bool roomy) {
    constexpr std::uint32_t kWidth = 64U, kHeads = 16U;
    constexpr std::uint64_t kTableRows = 4096U;
    const Table table(type, kWidth, kTableRows, seed);
    const auto layout = hot_cache_layout(cache_bytes, kWidth * 2ULL, 2U);
    expect(layout.slots >= 2U, "test cache has slots");
    CacheModel forward(layout, kWidth, kHeads), shuffled(layout, kWidth, kHeads), every(layout, kWidth, kHeads);
    std::vector<std::uint16_t> cached_every(kHeads * kWidth);
    std::vector<std::uint32_t> identity(kHeads * kWidth), permuted(kHeads * kWidth);
    std::iota(identity.begin(), identity.end(), 0U);
    std::vector<std::uint64_t> row_ids(kHeads);
    std::vector<std::uint16_t> direct(kHeads * kWidth), cached(kHeads * kWidth), cached_shuffled(kHeads * kWidth);
    for (std::uint64_t step = 0; step < 3000U; ++step) {
        // A skewed stream: most heads revisit a small hot set, some rows repeat inside one gather.
        for (std::uint32_t head = 0; head < kHeads; ++head) {
            const auto r = mix(seed ^ (step * 977U + head));
            row_ids[head] = r % 5U == 0U ? (r >> 8U) % kTableRows : (r >> 8U) % 96U;
            if (head != 0U && r % 11U == 0U) row_ids[head] = row_ids[head - 1U];
        }
        for (std::uint32_t head = 0; head < kHeads; ++head) {
            const auto host = table.host_row(row_ids[head]);
            std::copy(host.begin(), host.end(), direct.begin() + head * kWidth);
        }
        std::copy(identity.begin(), identity.end(), permuted.begin());
        for (std::size_t i = permuted.size(); i > 1U; --i)
            std::swap(permuted[i - 1U], permuted[static_cast<std::size_t>(mix(seed + step * 31U + i) % i)]);
        forward.gather(table, row_ids, identity, cached);
        shuffled.gather(table, row_ids, permuted, cached_shuffled);
        every.gather(table, row_ids, identity, cached_every);
        if (cached != direct || cached_shuffled != direct || cached_every != direct) {
            expect(false, "cached gather differs from the host lookup rows");
            return;
        }
        std::vector<std::size_t> slots;
        for (const auto row : row_ids) slots.push_back(static_cast<std::size_t>(hot_cache_slot(row, layout.shift)));
        std::sort(slots.begin(), slots.end());
        const auto distinct = static_cast<std::uint32_t>(std::unique(slots.begin(), slots.end()) - slots.begin());
        // Slot owners whose probe hit: their slot already holds their row, so the device fill skips them.
        std::uint32_t owner_hits = 0;
        for (std::uint32_t head = 0; head < kHeads; ++head)
            if (hot_cache_fill_owner(forward.words.data(), head, layout.shift) && (forward.words[head] & kHotCacheHitBit) != 0U)
                ++owner_hits;
        const auto writers = forward.fill(identity, cached);
        const auto writers_shuffled = shuffled.fill(permuted, cached_shuffled);
        const auto writers_every = every.fill(identity, cached_every, true);
        if (writers_every != distinct || writers + owner_hits != distinct || writers_shuffled != writers) {
            expect(false, "a cache slot did not get exactly one owner, or a hit was stored");
            return;
        }
        if (forward.tags != shuffled.tags || forward.rows != shuffled.rows) {
            expect(false, "cache content depends on thread order");
            return;
        }
        if (forward.tags != every.tags || forward.rows != every.rows) {
            expect(false, "skipping hits changed the cache content");
            return;
        }
        // Every tagged slot holds exactly its row.
        if (step % 97U == 0U)
            for (std::size_t slot = 0; slot < forward.tags.size(); ++slot) {
                if (forward.tags[slot] == 0U) continue;
                const auto host = table.host_row(forward.tags[slot] - 1U);
                if (!std::equal(host.begin(), host.end(), forward.rows.begin() + static_cast<std::ptrdiff_t>(slot * kWidth))) {
                    expect(false, "a tagged cache slot does not hold its table row");
                    return;
                }
            }
    }
    expect(forward.hits == shuffled.hits && forward.misses == shuffled.misses, "hit count is order independent");
    expect(forward.hits != 0U && (!roomy || forward.hits > forward.misses), "a skewed stream hits a roomy cache");
    expect(forward.hits + forward.misses == 3000ULL * kHeads, "every head is counted once");
}

void test_layout() {
    constexpr auto standard = hot_cache_layout(kDefaultHotCacheBytes, 128U);
    static_assert(standard.slots == (1ULL << 18U) && standard.shift == 46U && standard.row_bytes == 128U &&
                  standard.tag_bytes == (1ULL << 21U) && standard.total_bytes == (1ULL << 18U) * 136U &&
                  standard.total_bytes <= kDefaultHotCacheBytes);
    static_assert(hot_cache_layout(0U, 128U).slots == 0U && hot_cache_layout(kDefaultHotCacheBytes, 0U).slots == 0U &&
                  hot_cache_layout(kDefaultHotCacheBytes, 127U).slots == 0U);
    // 32 entries is the default minimum (one gather's heads); 31 entries' worth of bytes gives no cache.
    static_assert(hot_cache_layout(32U * 136U, 128U).slots == 32U && hot_cache_layout(32U * 136U - 1U, 128U).slots == 0U);
    static_assert(hot_cache_layout(2U * 136U, 128U, 2U).slots == 2U && hot_cache_layout(136U, 128U, 1U).slots == 0U);
    for (const std::uint64_t budget : {4352ULL, 100000ULL, 1ULL << 20U, 64ULL << 20U, 1ULL << 34U})
        for (const std::uint64_t row_bytes : {64ULL, 128ULL, 512ULL}) {
            const auto layout = hot_cache_layout(budget, row_bytes, 2U);
            if (layout.slots == 0U) continue;
            expect(std::has_single_bit(layout.slots) && layout.total_bytes == layout.slots * (row_bytes + 8U) &&
                   layout.total_bytes <= budget, "layout fits the budget");
            expect(layout.slots * 2U * (row_bytes + 8U) > budget, "layout uses the largest power of two");
            expect(layout.shift == 64U - static_cast<std::uint32_t>(std::countr_zero(layout.slots)), "shift matches slots");
            for (std::uint64_t row = 0; row < 5000U; ++row)
                if (hot_cache_slot(mix(row), layout.shift) >= layout.slots) {
                    expect(false, "slot out of range");
                    return;
                }
        }
    // Sequential row ids spread over the slots (Fibonacci hashing has no short cycles).
    const auto layout = hot_cache_layout(1ULL << 20U, 128U);
    std::vector<std::uint32_t> load(static_cast<std::size_t>(layout.slots), 0U);
    for (std::uint64_t row = 0; row < layout.slots; ++row) ++load[static_cast<std::size_t>(hot_cache_slot(row, layout.shift))];
    expect(*std::max_element(load.begin(), load.end()) <= 3U, "sequential rows spread over the slots");
    static_assert(hot_cache_tag(0U) == 1U);
    const std::array<std::uint64_t, 4> rows{10U, 11U, 10U, 12U};
    expect(hot_cache_fill_owner(rows.data(), 0U, layout.shift) && hot_cache_fill_owner(rows.data(), 1U, layout.shift) &&
           !hot_cache_fill_owner(rows.data(), 2U, layout.shift) && hot_cache_fill_owner(rows.data(), 3U, layout.shift),
           "a repeated row is written by its lowest head");
    // Fill words: the hit bit never changes the row or the slot owner; a hit owner stores nothing.
    static_assert(hot_cache_fill_row(hot_cache_fill_word(12345U, true)) == 12345U &&
                  hot_cache_fill_row(hot_cache_fill_word(12345U, false)) == 12345U &&
                  hot_cache_fill_word(7U, false) == 7U && (hot_cache_fill_word(7U, true) & kHotCacheHitBit) != 0U);
    const std::array<std::uint64_t, 4> words{hot_cache_fill_word(10U, true), hot_cache_fill_word(11U, false),
                                             hot_cache_fill_word(10U, false), hot_cache_fill_word(12U, true)};
    expect(hot_cache_fill_owner(words.data(), 0U, layout.shift) && hot_cache_fill_owner(words.data(), 1U, layout.shift) &&
           !hot_cache_fill_owner(words.data(), 2U, layout.shift) && hot_cache_fill_owner(words.data(), 3U, layout.shift),
           "the hit bit does not change slot ownership");
    expect(!hot_cache_fill_stores(words.data(), 0U, layout.shift) && hot_cache_fill_stores(words.data(), 1U, layout.shift) &&
           !hot_cache_fill_stores(words.data(), 2U, layout.shift) && !hot_cache_fill_stores(words.data(), 3U, layout.shift),
           "only an owner whose probe missed stores");
    // The table's row count caps the slots: no more than the smallest power of two that holds the table.
    static_assert(hot_cache_layout(kDefaultHotCacheBytes, 128U, 32U, 0U).slots == (1ULL << 18U));
    static_assert(hot_cache_layout(kDefaultHotCacheBytes, 128U, 32U, 1000U).slots == 1024U &&
                  hot_cache_layout(kDefaultHotCacheBytes, 128U, 32U, 1024U).slots == 1024U &&
                  hot_cache_layout(kDefaultHotCacheBytes, 128U, 32U, 1025U).slots == 2048U &&
                  hot_cache_layout(kDefaultHotCacheBytes, 128U, 32U, 1ULL << 30U).slots == (1ULL << 18U));
    static_assert(hot_cache_layout(kDefaultHotCacheBytes, 128U, 32U, 16U).slots == 0U,
                  "a table smaller than one gather's heads gets no cache");
    static_assert(hot_cache_layout(kDefaultHotCacheBytes, 128U, 32U, 1000U).total_bytes == 1024U * 136U);
    // A BF16 table is gathered without the cache; the block formats use it.
    static_assert(!hot_cache_serves(30U) && hot_cache_serves(8U) && hot_cache_serves(7U));
}

void test_history_hash() {
    struct Contract {
        std::uint32_t ngram_size = 3, heads_per_ngram = 8, head_count = 16, head_dim = 64, eos_token_id = 1;
        std::array<std::uint64_t, 8> multipliers{};
        std::array<std::uint64_t, 32> head_offsets{}, head_vocab_sizes{};
    } contract;
    for (std::size_t i = 0; i < 8U; ++i) contract.multipliers[i] = 100U + i;
    for (std::size_t i = 0; i < 32U; ++i) {
        contract.head_offsets[i] = 1000U * i;
        contract.head_vocab_sizes[i] = 7U + i;
    }
    const auto h = history_hash(contract);
    expect(h.ngram == 3U && h.heads_per_ngram == 8U && h.heads == 16U && h.width == 64U && h.eos == 1U &&
           h.multipliers[7] == 107U && h.offsets[31] == 31000U && h.vocabularies[31] == 38U, "kernel hash argument");
    static_assert(sizeof(HistoryHash) == 24U + 8U * (8U + 32U + 32U));
}

void test_graph_mode() {
    const auto decide = [](const GraphModeInput& in) { return graph_mode(in).mode; };
    GraphModeInput in;
    expect(decide(in) == GraphMode::omitted, "no host members keeps the incumbent admission");
    in.launcher_device_path = true;
    in.table_resident = true;
    in.table_type = kQ5_1;
    in.head_dim = 64U;
    expect(decide(in) == GraphMode::omitted, "device facts alone do not change the mode");
    in.host_lookup = true;
    expect(decide(in) == GraphMode::device, "host lookup as fallback with a resident Q5_1 table");
    for (const std::uint32_t type : {kBf16, kQ8_0, kQ5_1}) {
        in.table_type = type;
        expect(decide(in) == GraphMode::device, "BF16, Q8_0 and Q5_1 are device formats");
    }
    in.table_type = 20U;
    expect(decide(in) == GraphMode::device, "IQ4_NL uses the resident device gather");
    in.table_type = kQ8_0;
    in.head_dim = 48U;
    expect(decide(in) == GraphMode::refused, "partial blocks are refused");
    in.head_dim = 64U;
    in.table_resident = false;
    expect(decide(in) == GraphMode::refused, "a mapped table is refused");
    in.table_resident = true;
    in.launcher_device_path = false;
    expect(decide(in) == GraphMode::refused, "the launcher must bind the device path");
    in.launcher_device_path = true;
    in.host_contract = true;
    in.host_contract_identity = 5U;
    in.model_contract_identity = 6U;
    expect(decide(in) == GraphMode::refused, "a foreign hash contract is refused");
    in.host_contract_identity = 0U;
    in.model_contract_identity = 0U;
    expect(decide(in) == GraphMode::refused, "an unset contract identity is refused");
    in.host_contract_identity = in.model_contract_identity = 6U;
    expect(decide(in) == GraphMode::device, "the model's contract is admitted");
    in.host_prefetch = true;
    expect(decide(in) == GraphMode::device, "an idle prefetch state is admitted");
    in.prefetch_active = true;
    expect(decide(in) == GraphMode::refused, "a lookup in flight is refused");
    GraphModeInput orphan;
    orphan.host_contract = true;
    expect(decide(orphan) == GraphMode::refused, "a contract without its backend is refused");
    expect(std::string_view(graph_mode(orphan).reason).find("lookup backend") != std::string_view::npos, "reason names the cause");

    // Host-prefix mode: only where the owner allowed it and the device mode has no gather for the table.
    GraphModeInput split;
    split.host_prefix_allowed = true;
    expect(decide(split) == GraphMode::omitted, "allowing the prefix does not invent a host lookup");
    split.host_lookup = true;
    split.table_resident = true;
    split.table_type = 21U;
    split.head_dim = 64U;
    expect(decide(split) == GraphMode::host_prefix, "no launcher device path: the eager host prefix");
    split.launcher_device_path = true;
    expect(decide(split) == GraphMode::host_prefix, "unsupported device table uses the eager host prefix");
    split.table_resident = false;
    expect(decide(split) == GraphMode::host_prefix, "a table the device cannot read stays with the host lookup");
    split.table_resident = true;
    split.table_type = kQ5_1;
    expect(decide(split) == GraphMode::device, "a device format keeps the device mode");
    split.prefetch_active = true;
    expect(decide(split) == GraphMode::refused, "the device mode still refuses a lookup in flight");
    split.table_type = 21U;
    expect(decide(split) == GraphMode::host_prefix, "the eager PLE step consumes a lookup in flight itself");
    split.prefetch_active = false;
    split.host_contract = true;
    split.host_contract_identity = 5U;
    split.model_contract_identity = 6U;
    expect(decide(split) == GraphMode::refused, "a foreign hash contract is refused in every mode");
    split.host_contract_identity = 0U;
    split.model_contract_identity = 0U;
    expect(decide(split) == GraphMode::refused, "an unset contract identity is refused in every mode");
    split.host_contract_identity = split.model_contract_identity = 6U;
    expect(decide(split) == GraphMode::host_prefix, "the model's contract is admitted");
    split.host_prefix_allowed = false;
    expect(decide(split) == GraphMode::refused, "without the owner's admission the refusal is unchanged");
    expect(std::string_view(graph_mode(split).reason).find("no device gather") != std::string_view::npos,
           "the unchanged refusal keeps its reason");
    GraphModeInput split_orphan;
    split_orphan.host_prefix_allowed = true;
    split_orphan.host_prefetch = true;
    expect(decide(split_orphan) == GraphMode::refused, "a prefetch state without its backend is refused");
}

}  // namespace

int main() {
    test_q5_1_exact();
    test_q8_0_exact();
    for (const std::uint32_t type : {kBf16, kQ8_0, kQ5_1}) {
        test_cached_gather(type, 16U * 136U, 0x1000U + type, false);  // 16 slots: constant eviction and collisions
        test_cached_gather(type, 4096U * 136U, 0x2000U + type, true);  // roomy: mostly hits
    }
    test_layout();
    test_history_hash();
    test_graph_mode();
    if (failures != 0) {
        std::fprintf(stderr, "PLE device gather tests: %d failure(s)\n", failures);
        return 1;
    }
    std::puts("PLE device gather tests passed");
    return 0;
}
