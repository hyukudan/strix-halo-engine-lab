// Shared Engram component (strix/engram/*): host tests.
// - DS41 re-bind: hash ids and gathered rows of the shared code equal golden digests captured from the DS41-private
//   implementation before it was removed (same synthetic contract, tokens, file and requests), plus the cache sizing.
// - MODEL_B: hash ids from the pack's 12 multipliers and 64 moduli equal vectors computed on the host CPU by the reference
//   formula (modeling_hy_v4_flash hash_ngrams: lookup, int64 products, XOR fold, % head vocab size); padding at the
//   document start; ids at or past the reference table size read the pad; e4m3 decode of all 256 codes; 96-byte rows.
// - Read-ahead: blocks read on the worker equal RowReader::read of the same requests byte for byte (direct and plain),
//   in any wait order; a failed block rethrows on wait and does not stop the blocks after it; release frees.
#include "strix/crc32c.hpp"
#include "strix/ds41_engram.hpp"
#include "strix/ds41_formats.hpp"
#include "strix/engram/hasher.hpp"
#include "strix/engram/hot_snapshot.hpp"
#include "strix/engram/read_ahead.hpp"
#include "strix/engram/row_prep.hpp"
#include "strix/engram/row_reader.hpp"
#include "strix/engram/spec.hpp"
#include "strix/engram/step_prefetch.hpp"
#include "strix/engram/step_worker.hpp"
#include "strix/env_flags.hpp"
#include "strix/profile/decline.hpp"
#include "strix/weight/formats/scalar_float.hpp"
#if defined(STRIX_ENGRAM_HY4)
#include "strix/hy4/engram_spec.hpp"
#endif
#if defined(_WIN32)
#include "../src/core/direct_row_fetch.hpp"
#include <fcntl.h>
#include <io.h>
#endif

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <exception>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {

int failures = 0;
void expect(bool ok, const char* what) {
    if (!ok) { std::fprintf(stderr, "FAIL: %s\n", what); ++failures; }
}
template <class F> bool throws(F&& f) {
    try { f(); } catch (const std::exception&) { return true; }
    return false;
}

std::uint64_t fnv(std::uint64_t h, const void* p, std::size_t n) {
    const auto* b = static_cast<const std::uint8_t*>(p);
    for (std::size_t i = 0; i < n; ++i) { h ^= b[i]; h *= 0x100000001b3ULL; }
    return h;
}
struct Lcg {
    std::uint64_t s;
    std::uint64_t next() { s = s * 6364136223846793005ULL + 1442695040888963407ULL; return s >> 17U; }
};

// ---- DS41 golden (captured from the pre-rebind src/ds41_engram.cpp) ----
constexpr std::uint64_t kDs41HashGolden = 0x885d7837ce424747ULL;
constexpr std::uint64_t kDs41ReadGolden = 0xb7eab9d88e09b794ULL;

strix::deepseek41::EngramContract ds41_contract() {
    strix::deepseek41::EngramContract c;
    c.encoding = "e4m3_e8m0_32_row264";
    c.row_bytes = 264;
    c.layer_ids = {1, 14};
    c.max_ngram_size = 3;
    c.n_heads = 4;
    c.primes = {1009, 1013, 1019, 1021, 1031, 1033, 1039, 1049, 1051, 1061, 1063, 1069, 1087, 1091, 1093, 1097};
    c.rows = {0, 0};
    for (std::size_t e = 0; e < 2; ++e)
        for (std::size_t k = 0; k < 8; ++k) c.rows[e] += c.primes[e * 8 + k];
    c.multipliers = {0x2F3A5C7D9E1B4C6DULL | 1U, 0x1D2C3B4A59687706ULL | 1U, 0x0123456789ABCDEFULL,
                     0x7A6B5C4D3E2F1A0BULL, 0x55AA55AA12345679ULL, 0x0F1E2D3C4B5A6979ULL};
    c.token_map.resize(1000);
    for (std::uint32_t t = 0; t < 1000; ++t) c.token_map[t] = (t * 37U + 11U) % 997U;
    c.compressed_vocab_size = 997;
    c.pad_id = 999;
    return c;
}

std::uint64_t ds41_hash_digest() {
    const auto c = ds41_contract();
    strix::ds41::EngramHasher h(c);
    Lcg g{12345};
    std::vector<std::uint32_t> tokens(600);
    for (auto& t : tokens) {
        t = static_cast<std::uint32_t>(g.next() % 1000U);
        if (g.next() % 23U == 0U) t = strix::ds41::engram_dead_token(t);
    }
    std::uint64_t d = 0xcbf29ce484222325ULL;
    const auto all = h.hash_sequence(tokens);
    d = fnv(d, all.data(), all.size() * sizeof(std::uint64_t));
    h.truncate(400);
    std::vector<std::uint64_t> rows(static_cast<std::size_t>(h.layers()) * h.columns());
    for (std::uint32_t i = 0; i < 50; ++i) {
        h.push(static_cast<std::uint32_t>(g.next() % 1000U), rows);
        d = fnv(d, rows.data(), rows.size() * sizeof(std::uint64_t));
    }
    return d;
}

std::vector<std::uint8_t> row_file_bytes() {
    std::vector<std::uint8_t> bytes(3U * 4096U + 264U * 900U + 77U);
    Lcg g{777};
    for (auto& b : bytes) b = static_cast<std::uint8_t>(g.next());
    return bytes;
}
std::filesystem::path write_file(const char* name, const std::vector<std::uint8_t>& bytes) {
    const auto path = std::filesystem::temp_directory_path() / name;
    std::ofstream(path, std::ios::binary).write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
    return path;
}

// Digest of the DS41 reader's batches; `raw` is the same digest computed from the file bytes directly.
std::uint64_t ds41_read_digest(bool direct, std::uint64_t cache, std::uint64_t& raw, strix::ds41::EngramReaderStats& stats) {
    const auto bytes = row_file_bytes();
    const auto path = write_file("strix_engram_core_rows.bin", bytes);
    const std::vector<strix::ds41::EngramTable> tables{{4096U + 5U, 400U}, {4096U + 5U + 400U * 264U, 500U}};
    std::uint64_t d = 0xcbf29ce484222325ULL;
    raw = d;
    {
        strix::ds41::EngramRowReader reader(path, tables, 4, direct, cache);
        Lcg g{99};
        for (int b = 0; b < 3; ++b) {
            std::vector<strix::ds41::EngramRowRequest> req(300);
            for (auto& r : req) {
                r.table = static_cast<std::uint32_t>(g.next() % 2U);
                r.row = g.next() % (r.table == 0U ? 400U : 500U);
            }
            req[7] = req[3];
            std::vector<std::uint8_t> out(req.size() * 264U);
            reader.read(req, out);
            d = fnv(d, out.data(), out.size());
            for (const auto& r : req) raw = fnv(raw, bytes.data() + tables[r.table].file_offset + r.row * 264U, 264U);
        }
        stats = reader.stats();
    }
    std::filesystem::remove(path);
    return d;
}

void test_ds41_rebind() {
    expect(ds41_hash_digest() == kDs41HashGolden, "DS41 hash ids equal the pre-rebind golden");
    std::uint64_t raw = 0;
    strix::ds41::EngramReaderStats s;
    expect(ds41_read_digest(true, 1U << 20U, raw, s) == kDs41ReadGolden, "DS41 rows (direct + cache) equal the golden");
    expect(raw == kDs41ReadGolden, "DS41 golden is the file's bytes");
    expect(s.cache_capacity == 3542U && s.cache_storage_bytes == 1024528U, "DS41 payload cache sized as before");
    expect(ds41_read_digest(false, 0, raw, s) == kDs41ReadGolden, "DS41 rows (plain) equal the golden");
    // The shared e8m0_per32 row trait decodes exactly as the DS41 row decoder.
    Lcg g{5};
    std::array<std::uint8_t, strix::ds41::engram_row_bytes> row{};
    bool same = true;
    for (int it = 0; it < 64; ++it) {
        for (auto& b : row) b = static_cast<std::uint8_t>(g.next());
        for (std::size_t j = 256; j < 264; ++j) row[j] = static_cast<std::uint8_t>(100U + g.next() % 50U);
        std::array<float, strix::ds41::engram_row_elements> a{}, b{};
        strix::ds41::decode_engram_row(row, a);
        strix::engram::decode_row({256, strix::engram::RowScale::e8m0_per32}, row, b);
        for (std::size_t j = 0; j < a.size(); ++j) same = same && (std::memcmp(&a[j], &b[j], 4) == 0 || (a[j] != a[j] && b[j] != b[j]));
    }
    expect(same, "e8m0_per32 decode equals ds41 decode_engram_row");
    auto c = ds41_contract();
    c.token_map.resize(500);
    c.pad_id = 499;
    strix::ds41::EngramHasher h(c);
    std::vector<std::uint64_t> rows(16);
    expect(throws([&] { h.push(500, rows); }), "DS41 rejects an unmapped token");
    expect(throws([&] { h.advance(500); }) && h.positions() == 0, "advance validates before extending history");
    expect(throws([&] { h.rows_at(std::vector<std::uint32_t>{500}, 0, 0, std::span<std::uint64_t>(rows.data(), h.columns())); }),
           "DS41 rows_at rejects an unmapped token");
    {
        // Stateless rows_at equals the stateful push at every position and layer (dead positions included) and
        // leaves the Hasher's history untouched.
        strix::ds41::EngramHasher sh(ds41_contract());
        Lcg r{777};
        std::vector<std::uint32_t> tokens(300);
        for (auto& t : tokens) {
            t = static_cast<std::uint32_t>(r.next() % 1000U);
            if (r.next() % 11U == 0U) t = strix::ds41::engram_dead_token(t);
        }
        const auto all = sh.hash_sequence(tokens);
        const std::size_t per = static_cast<std::size_t>(sh.layers()) * sh.columns();
        for (const auto width : {1U, 4U, 8U, 16U, 128U}) {
            for (unsigned rank = 0; rank < 2; ++rank) {
                auto local = sh;
                local.reset();
                std::vector<std::uint64_t> actual(per);
                for (std::size_t i = 0; i < tokens.size(); ++i) {
                    if ((i / width) % 2 != rank) local.advance(tokens[i]);
                    else {
                        local.push(tokens[i], actual);
                        expect(std::equal(actual.begin(), actual.end(), all.data() + i * per), "peer history preserves local rows");
                    }
                }
                expect(local.positions() == tokens.size(), "peer positions count toward history");
                local.truncate(0);
                for (std::size_t i = 0; i + 1 < tokens.size(); ++i) local.advance(tokens[i]);
                local.push(tokens.back(), actual);
                expect(std::equal(actual.begin(), actual.end(), all.data() + all.size() - per), "replay preserves continuation");
            }
        }
        for (std::size_t width : {6U, 128U}) {
            strix::ds41::EngramHasher stepped(ds41_contract());
            std::vector<std::uint64_t> result(all.size());
            for (std::size_t begin = 0; begin < tokens.size(); begin += width)
                for (auto i = begin; i < std::min(begin + width, tokens.size()); ++i)
                    stepped.push(tokens[i], std::span<std::uint64_t>(result).subspan(i * per, per));
            expect(result == all, "six-row and wide prompt Engram history");
        }
        std::vector<std::uint64_t> one(sh.columns());
        bool equal_rows = true;
        for (std::size_t t = 0; t < tokens.size(); ++t)
            for (std::uint32_t e = 0; e < sh.layers(); ++e) {
                sh.rows_at(tokens, t, e, one);
                equal_rows = equal_rows && std::equal(one.begin(), one.end(), all.begin() + static_cast<std::ptrdiff_t>(t * per + e * sh.columns()));
            }
        expect(equal_rows, "DS41 rows_at equals push (every position, every layer, dead positions)");
        expect(sh.positions() == tokens.size(), "rows_at does not touch the history");
    }
    c.rows[1] += 1U;
    expect(throws([&] { strix::ds41::EngramHasher bad(c); }), "DS41 primes must sum to the table rows");
}

// ---- HY4 (the model package's Spec adapter; built when it is present) ----
#if defined(STRIX_ENGRAM_HY4)
const std::vector<std::int64_t> kHy4Mult{81853575799317LL, 39690085502883LL, 24229915018165LL, 19457948045719LL, 44729556510419LL, 84779352922315LL, 72974230057307LL, 21530602121221LL, 55998057243097LL, 29128509562787LL, 16745155128523LL, 22474588302733LL};
const std::vector<std::uint64_t> kHy4Moduli{
    10312007ULL, 10312021ULL, 10312039ULL, 10312069ULL, 10312091ULL, 10312121ULL, 10312123ULL, 10312147ULL,
    10312177ULL, 10312187ULL, 10312207ULL, 10312213ULL, 10312229ULL, 10312241ULL, 10312249ULL, 10312259ULL,
    10312277ULL, 10312283ULL, 10312301ULL, 10312343ULL, 10312373ULL, 10312397ULL, 10312409ULL, 10312453ULL,
    10312457ULL, 10312483ULL, 10312507ULL, 10312513ULL, 10312531ULL, 10312543ULL, 10312567ULL, 10312571ULL,
    10312613ULL, 10312619ULL, 10312633ULL, 10312657ULL, 10312681ULL, 10312699ULL, 10312723ULL, 10312747ULL,
    10312759ULL, 10312789ULL, 10312811ULL, 10312823ULL, 10312867ULL, 10312873ULL, 10312889ULL, 10312903ULL,
    10312909ULL, 10312919ULL, 10312927ULL, 10312957ULL, 10312979ULL, 10313011ULL, 10313021ULL, 10313057ULL,
    10313063ULL, 10313117ULL, 10313123ULL, 10313129ULL, 10313161ULL, 10313179ULL, 10313189ULL, 10313201ULL,
};
constexpr std::uint32_t kVocab = 120832, kTable = 120818, kPad = 120002;

strix::hy4::EngramPackMeta hy4_meta() {
    strix::hy4::EngramPackMeta m;
    m.layers = {1, 11, 21, 31};
    m.ngram_size = 3;
    m.heads_per_ngram = 8;
    m.row_elements = 96;
    m.layer_multipliers = kHy4Mult;
    m.head_vocab_sizes = kHy4Moduli;
    std::uint64_t sum = 0;
    for (const auto v : kHy4Moduli) { m.head_offsets.push_back(sum); sum += v; }
    m.pad_token_id = kPad;
    // Synthetic map shaped like the pack's: valid ids -> < 92620, the 14 tail ids map to themselves (as in the GGUF).
    m.token_map.resize(kVocab);
    for (std::uint32_t t = 0; t < kVocab; ++t)
        m.token_map[t] = static_cast<std::int32_t>(t < kTable ? (std::uint64_t{t} * 7919U + 13U) % 92620U : t);
    return m;
}

// Reference vectors: rows within each layer's table, [position][layer][order][head], tokens {120000, 5, 77, 120831}.
const std::vector<std::uint64_t> kHy4Expected{
    // position 0, token 120000
    838358ULL, 12854141ULL, 29219319ULL, 34968805ULL,
    44044266ULL, 59295288ULL, 67222983ULL, 75570692ULL,
    91434672ULL, 96268256ULL, 108240096ULL, 123155526ULL,
    126607944ULL, 138118662ULL, 147094377ULL, 163645724ULL,
    4043117ULL, 14392292ULL, 29984293ULL, 31206861ULL,
    46139439ULL, 55030062ULL, 69800500ULL, 77816244ULL,
    82735764ULL, 102933384ULL, 110942494ULL, 118171657ULL,
    129716157ULL, 134116244ULL, 153568009ULL, 158572683ULL,
    7394443ULL, 11540794ULL, 27781786ULL, 35465053ULL,
    50716066ULL, 58741329ULL, 71765748ULL, 82043906ULL,
    82725396ULL, 101496543ULL, 105810640ULL, 118149020ULL,
    124203336ULL, 135459163ULL, 147599154ULL, 160096747ULL,
    8680520ULL, 18427504ULL, 21835468ULL, 34240402ULL,
    45132088ULL, 58550244ULL, 71425405ULL, 73481184ULL,
    86455967ULL, 96306142ULL, 104794624ULL, 114991084ULL,
    126025997ULL, 142624968ULL, 145883682ULL, 164307190ULL,
    // position 1, token 5
    8058700ULL, 19542669ULL, 25641148ULL, 38199919ULL,
    44346865ULL, 59801788ULL, 70410395ULL, 76609672ULL,
    82924395ULL, 97160290ULL, 105392539ULL, 119924422ULL,
    134015039ULL, 142839122ULL, 151574356ULL, 160546344ULL,
    8696847ULL, 16908896ULL, 25376546ULL, 38471987ULL,
    43587745ULL, 52797670ULL, 67014498ULL, 72751080ULL,
    90542932ULL, 99332645ULL, 107598629ULL, 113971619ULL,
    133113640ULL, 140737898ULL, 145719745ULL, 161260949ULL,
    3569703ULL, 17572642ULL, 22165918ULL, 33749313ULL,
    44124856ULL, 54980947ULL, 63242059ULL, 80607274ULL,
    83012208ULL, 100324756ULL, 103632137ULL, 120968099ULL,
    133953895ULL, 135894727ULL, 154470199ULL, 155773574ULL,
    9011981ULL, 14627882ULL, 27882266ULL, 40382488ULL,
    42610976ULL, 60426113ULL, 62972741ULL, 80083302ULL,
    92545805ULL, 97361200ULL, 107471585ULL, 117663600ULL,
    125271638ULL, 137017197ULL, 151881309ULL, 163829634ULL,
    // position 2, token 77
    1355737ULL, 13130834ULL, 27956652ULL, 33958781ULL,
    48609757ULL, 58190500ULL, 68844551ULL, 79850452ULL,
    89743644ULL, 93627432ULL, 113050221ULL, 123557357ULL,
    130089815ULL, 142134700ULL, 149147716ULL, 164504136ULL,
    388384ULL, 18478853ULL, 27645769ULL, 31701355ULL,
    47730908ULL, 61362703ULL, 69479182ULL, 74192403ULL,
    89835449ULL, 95666762ULL, 104820514ULL, 122429346ULL,
    129524536ULL, 137395176ULL, 154485807ULL, 161710542ULL,
    9320885ULL, 13198923ULL, 27025149ULL, 38591231ULL,
    46535612ULL, 55595559ULL, 64935646ULL, 80965825ULL,
    82954417ULL, 95635823ULL, 107677505ULL, 119954315ULL,
    132106660ULL, 139422440ULL, 150307431ULL, 162433066ULL,
    4072374ULL, 15595589ULL, 27636481ULL, 33255484ULL,
    43296897ULL, 58018349ULL, 68272170ULL, 79888880ULL,
    89404706ULL, 95807100ULL, 108077750ULL, 120368458ULL,
    131254202ULL, 137628065ULL, 151560259ULL, 155976589ULL,
    // position 3, token 120831
    6080894ULL, 15668532ULL, 24381318ULL, 31340220ULL,
    44757741ULL, 59392607ULL, 70573425ULL, 76345610ULL,
    87153690ULL, 96978143ULL, 106396362ULL, 118524006ULL,
    130287788ULL, 144312387ULL, 150246442ULL, 160266523ULL,
    2450425ULL, 13576738ULL, 26111788ULL, 31737052ULL,
    42023572ULL, 59906418ULL, 68628200ULL, 79111905ULL,
    82543375ULL, 95492649ULL, 107611694ULL, 114791330ULL,
    129789913ULL, 139494942ULL, 145824218ULL, 154732106ULL,
    4183005ULL, 17853019ULL, 28119083ULL, 39791388ULL,
    44675050ULL, 59029394ULL, 64923344ULL, 74340864ULL,
    92334986ULL, 102977272ULL, 108199068ULL, 116732238ULL,
    127755726ULL, 142428334ULL, 154105862ULL, 164385215ULL,
    8642094ULL, 15588991ULL, 28250428ULL, 39153827ULL,
    42739983ULL, 60825121ULL, 70437963ULL, 72265122ULL,
    89353686ULL, 97172192ULL, 108482356ULL, 120047370ULL,
    131028122ULL, 140390327ULL, 146582602ULL, 154947748ULL,
};

void test_hy4() {
    const auto meta = hy4_meta();
    const auto spec = strix::hy4::engram_spec(meta);
    expect(spec.columns() == 16U && spec.layers() == 4U && spec.row.bytes() == 96U, "HY4 geometry");
    expect(strix::engram::layer_row_base(spec, 1) == 164994380U && strix::engram::layer_row_base(spec, 3) + strix::engram::layer_rows(spec, 3) == 660006416U,
           "HY4 flat table: pack head_offsets[16] and the 660,006,416 rows");
    expect(strix::engram::products_fit_int64(spec), "HY4 products fit int64");
    strix::engram::Hasher h(spec);
    const std::vector<std::uint32_t> tokens{120000, 5, 77, 120831};
    const auto rows = h.hash_sequence(tokens);
    expect(rows == kHy4Expected, "HY4 hash ids equal the reference formula");
    // Document start: position 0 reads the pad for t-1 and t-2, i.e. equals the token after two pad tokens.
    const auto first = h.hash_sequence(std::vector<std::uint32_t>{77});
    const auto padded = h.hash_sequence(std::vector<std::uint32_t>{kPad, kPad, 77});
    expect(std::equal(first.begin(), first.end(), padded.begin() + 128), "HY4 n-gram padding at document start");
    // Ids at or past the reference table size read the pad, even where the pack's map has its own entry.
    const auto a = h.hash_sequence(std::vector<std::uint32_t>{5, kTable});
    const auto b = h.hash_sequence(std::vector<std::uint32_t>{5, kVocab - 1U});
    const auto c = h.hash_sequence(std::vector<std::uint32_t>{5, kVocab + 7U});
    const auto p = h.hash_sequence(std::vector<std::uint32_t>{5, kPad});
    expect(a == p && b == p && c == p, "HY4 ids >= table size map to the pad");
    // Incremental push equals the sequence hash; truncate rewinds.
    h.reset();
    std::vector<std::uint64_t> one(64);
    for (const auto t : tokens) h.push(t, one);
    expect(std::equal(one.begin(), one.end(), rows.begin() + 192), "HY4 push equals hash_sequence");
    h.truncate(2);
    h.push(77, one);
    expect(std::equal(one.begin(), one.end(), rows.begin() + 128), "HY4 truncate rewinds the history");
    // Stateless rows_at (the Hy4 forwards' entry): equal to push per layer; the 14 ids 120,818..120,831 read the
    // pad's compressed id at every n-gram slot.
    std::vector<std::uint64_t> col(16), pad_col(16);
    bool same = true;
    for (std::size_t t = 0; t < tokens.size(); ++t)
        for (std::uint32_t e = 0; e < 4U; ++e) {
            h.rows_at(tokens, t, e, col);
            same = same && std::equal(col.begin(), col.end(), rows.begin() + static_cast<std::ptrdiff_t>(t * 64U + e * 16U));
        }
    expect(same, "HY4 rows_at equals hash_sequence");
    bool unmapped_pad = true;
    for (std::uint32_t id = kTable; id < kVocab; ++id)
        for (std::size_t slot = 0; slot < 3U; ++slot)
            for (std::uint32_t e = 0; e < 4U; ++e) {
                std::vector<std::uint32_t> w{77, 5, 120000}, wp = w;
                w[2U - slot] = id;
                wp[2U - slot] = kPad;
                h.rows_at(w, 2, e, col);
                h.rows_at(wp, 2, e, pad_col);
                unmapped_pad = unmapped_pad && col == pad_col;
            }
    expect(unmapped_pad, "HY4 ids 120,818..120,831 read the pad at every n-gram slot");
    // Bad packs.
    auto bad = meta;
    bad.layer_multipliers[3] += 1;
    expect(throws([&] { (void)strix::hy4::engram_spec(bad); }), "HY4 even multiplier rejected");
    bad = meta;
    bad.head_offsets[17] += 1U;
    expect(throws([&] { (void)strix::hy4::engram_spec(bad); }), "HY4 head offsets checked");
    bad = meta;
    bad.token_map[3] = 0x7FFFFFFF;
    expect(throws([&] { (void)strix::hy4::engram_spec(bad); }), "HY4 product overflow rejected");
    bad = meta;
    bad.head_vocab_sizes.pop_back();
    expect(throws([&] { (void)strix::hy4::engram_spec(bad); }), "HY4 moduli count checked");
}

#endif  // STRIX_ENGRAM_HY4
// Independent E4M3 (finite variant) value: bias 7, subnormals m * 2^-9, S.1111.111 NaN.
float e4m3_reference(std::uint8_t c) {
    const int e = (c >> 3) & 15, m = c & 7;
    if ((c & 0x7F) == 0x7F) return std::nanf("");
    const float mag = e == 0 ? std::ldexp(static_cast<float>(m), -9) : std::ldexp(1.0F + static_cast<float>(m) / 8.0F, e - 7);
    return (c & 0x80) != 0 ? -mag : mag;
}

void test_decode() {
    std::vector<std::uint8_t> codes(256);
    for (std::size_t i = 0; i < 256; ++i) codes[i] = static_cast<std::uint8_t>(i);
    std::vector<float> out(256);
    strix::engram::decode_row({256, strix::engram::RowScale::none}, codes, out);
    bool ok = true;
    for (std::size_t i = 0; i < 256; ++i) {
        const float r = e4m3_reference(static_cast<std::uint8_t>(i));
        ok = ok && ((r != r) ? out[i] != out[i] : std::memcmp(&r, &out[i], 4) == 0);
    }
    expect(ok, "e4m3 decode of all 256 codes");
    expect(out[0x7E] == 448.0F && out[0xFE] == -448.0F && out[1] == 0.001953125F, "e4m3 extremes");
    std::vector<std::uint8_t> row(100);
    for (std::size_t i = 0; i < 96; ++i) row[i] = static_cast<std::uint8_t>(i * 2U);
    const float scale = 0.375F;
    std::memcpy(row.data() + 96, &scale, 4);
    std::vector<float> scaled(96);
    strix::engram::decode_row({96, strix::engram::RowScale::f32_per_row}, row, scaled);
    expect(scaled[10] == e4m3_reference(20) * scale, "f32_per_row scale");
    expect(throws([&] { strix::engram::decode_row({96, strix::engram::RowScale::none}, row, scaled); }), "row size checked");
}

// The shared reader on 96-byte rows (MODEL_B layout: rows straddle 4 KiB pages), direct + cache and plain.
void test_reader_96() {
    std::vector<std::uint8_t> bytes(4096U * 12U + 13U);
    Lcg g{31};
    for (auto& b : bytes) b = static_cast<std::uint8_t>(g.next());
    const auto path = write_file("strix_engram_core_rows96.bin", bytes);
    const std::vector<strix::engram::Table> tables{{100U, 200U}, {100U + 200U * 96U, 300U}};
    for (int mode = 0; mode < 2; ++mode) {
        strix::engram::ReaderOptions o;
        o.row_bytes = 96;
        o.threads = 3;
        o.direct_io = mode == 0;
        o.payload_cache_bytes = mode == 0 ? (64U << 10U) : 0U;
        strix::engram::RowReader reader(path, tables, o);
        bool same = true;
        for (int b = 0; b < 3; ++b) {
            std::vector<strix::engram::RowRequest> req(257);
            for (auto& r : req) {
                r.table = static_cast<std::uint32_t>(g.next() % 2U);
                r.row = g.next() % (r.table == 0U ? 200U : 300U);
            }
            req[9] = req[2];
            std::vector<std::uint8_t> out(req.size() * 96U);
            reader.read(req, out);
            for (std::size_t i = 0; i < req.size(); ++i)
                same = same && std::memcmp(out.data() + i * 96U, bytes.data() + tables[req[i].table].file_offset + req[i].row * 96U, 96U) == 0;
        }
        expect(same, mode == 0 ? "96-byte rows, direct + cache" : "96-byte rows, plain");
        std::vector<strix::engram::RowRequest> oob{{1U, 300U}};
        std::vector<std::uint8_t> one(96);
        expect(throws([&] { reader.read(oob, one); }), "row out of range rejected");
    }
    strix::engram::ReaderOptions o;
    o.row_bytes = 96;
    expect(throws([&] { strix::engram::RowReader r(path, {{bytes.size() - 50U, 1U}}, o); }), "table outside the file rejected");
    o.row_bytes = 5000;
    expect(throws([&] { strix::engram::RowReader r(path, tables, o); }), "row larger than a page rejected");
    std::filesystem::remove(path);
}

void test_read_ahead() {
    std::vector<std::uint8_t> bytes(4096U * 40U + 7U);
    Lcg g{47};
    for (auto& b : bytes) b = static_cast<std::uint8_t>(g.next());
    const auto path = write_file("strix_engram_core_read_ahead.bin", bytes);
    const std::vector<strix::engram::Table> tables{{64U, 900U}, {64U + 900U * 96U, 700U}};
    for (int mode = 0; mode < 2; ++mode) {
        strix::engram::ReaderOptions o;
        o.row_bytes = 96;
        o.threads = 2;
        o.direct_io = mode == 0;
        strix::engram::RowReader reader(path, tables, o);
        std::vector<std::vector<strix::engram::RowRequest>> blocks(6);
        for (std::size_t k = 0; k < blocks.size(); ++k) {
            blocks[k].resize(k == 3U ? 0U : 64U + 37U * k);  // block 3 empty
            for (auto& r : blocks[k]) {
                r.table = static_cast<std::uint32_t>(g.next() % 2U);
                r.row = g.next() % (r.table == 0U ? 900U : 700U);
            }
            if (blocks[k].size() > 5U) blocks[k][5] = blocks[k][1];  // a duplicate inside the block
        }
        blocks[4].push_back({1U, 700U});  // out of range: block 4 fails, block 5 is still read
        std::vector<std::vector<std::uint8_t>> direct(blocks.size());
        for (std::size_t k = 0; k < blocks.size(); ++k)
            if (k != 4U) {
                direct[k].resize(blocks[k].size() * 96U);
                reader.read(blocks[k], direct[k]);
            }
        strix::engram::ReadAhead ahead(reader);
        std::vector<std::uint64_t> tickets;
        for (const auto& b : blocks) tickets.push_back(ahead.submit(b));
        expect(tickets.front() == 0U && tickets.back() == blocks.size() - 1U, "read-ahead tickets in submission order");
        bool same = true;
        for (const std::size_t k : {std::size_t{5}, std::size_t{0}, std::size_t{2}, std::size_t{1}, std::size_t{3}}) {
            const auto got = ahead.wait(tickets[k]);
            same = same && got.size() == direct[k].size() &&
                   (got.empty() || std::memcmp(got.data(), direct[k].data(), got.size()) == 0);
        }
        expect(same, mode == 0 ? "read-ahead bytes equal RowReader::read (direct)" : "read-ahead bytes equal RowReader::read (plain)");
        expect(throws([&] { (void)ahead.wait(tickets[4]); }), "read-ahead rethrows the failed block");
        expect(ahead.held() == blocks.size(), "read-ahead holds every unreleased block");
        for (const auto t : tickets) ahead.release(t);
        expect(ahead.held() == 0U, "read-ahead release frees");
        expect(throws([&] { (void)ahead.wait(tickets[0]); }), "read-ahead rejects a released ticket");
        const auto st = ahead.stats();
        expect(st.blocks == blocks.size() - 1U, "read-ahead counts the read blocks (empty block not queued)");
        // Stagger this stage's two eligible layers. The next window's first
        // layer can already be staged while its final layer remains deferred.
        {
            const std::uint32_t layers[] = {1U, 21U, 11U, 31U, 11U};
            strix::engram::WindowReadAhead current(ahead, layers, 10U, 30U, true);
            strix::engram::WindowReadAhead next(ahead, layers, 10U, 30U, true);
            std::vector<std::size_t> issued;
            const auto requests = [&](std::size_t ord) {
                issued.push_back(ord);
                return blocks.at(ord);
            };
            current.submit_next(requests);
            expect(ahead.held() == 1U && current.pending(), "stagger submits just the first stage layer");
            expect(throws([&] { (void)current.wait(1U); }), "deferred layer cannot be consumed");
            const auto first = current.wait(2U);
            current.submit_next(requests);
            expect(current.final_layer(1U) && !current.pending(), "stagger reaches the stage's final layer");
            const auto last = current.wait(1U);
            next.submit_next(requests);
            expect(issued == std::vector<std::size_t>{2U, 1U, 2U} && next.pending(), "next window only issues its first layer");
            expect(std::ranges::equal(first, direct[2]) && std::ranges::equal(last, direct[1]) &&
                   std::ranges::equal(next.wait(2U), direct[2]), "stagger preserves all row bytes");
        }
        expect(ahead.held() == 0U, "window releases all issued tickets on destruction");
        // destruction with blocks still queued: finishes them, then joins
        strix::engram::ReadAhead drain(reader);
        for (std::size_t k = 0; k < 3U; ++k) (void)drain.submit(blocks[k]);
    }
    std::filesystem::remove(path);
}

void test_ds41_payload_cache_budget_diagnostic() {
#if !defined(_WIN32)
    auto set_env = [](const char* key, const char* value) {
        if (value) ::setenv(key, value, 1);
        else ::unsetenv(key);
    };
    const char* prev_mib = std::getenv("STRIX_DS41_ENGRAM_PAYLOAD_CACHE_MIB");
    const std::string saved_mib = prev_mib ? prev_mib : "";
    const bool had_mib = prev_mib != nullptr;
    const char* prev_on = std::getenv("STRIX_DS41_ENGRAM_PAYLOAD_CACHE");
    const std::string saved_on = prev_on ? prev_on : "";
    const bool had_on = prev_on != nullptr;

    set_env("STRIX_DS41_ENGRAM_PAYLOAD_CACHE", "1");
    strix::profile::process_declines().clear();

    for (const char* size : {"4096", "8192"}) {
        set_env("STRIX_DS41_ENGRAM_PAYLOAD_CACHE_MIB", size);
        const auto bytes = strix::ds41::engram_payload_cache_budget();
        expect(bytes <= (std::stoull(size) << 20U) && strix::profile::process_declines().snapshot().empty(),
               "explicit multi-GiB payload budget admitted");
    }
    set_env("STRIX_DS41_ENGRAM_PAYLOAD_CACHE_MIB", "8193");
    expect(strix::ds41::engram_payload_cache_budget() == 0U, "MIB > 8192 disables payload cache");
    const auto declines_hi = strix::profile::process_declines().snapshot();
    expect(declines_hi.size() == 1U && declines_hi[0].lever == "STRIX_DS41_ENGRAM_PAYLOAD_CACHE_MIB" &&
               declines_hi[0].requested == "8193" && declines_hi[0].effective == "0" &&
               declines_hi[0].reason.find("8192") != std::string::npos,
           "MIB > 8192 records a clear strix-decline/v1 diagnostic");

    strix::profile::process_declines().clear();
    set_env("STRIX_DS41_ENGRAM_PAYLOAD_CACHE_MIB", "notanumber");
    expect(strix::ds41::engram_payload_cache_budget() == 0U, "invalid MIB disables payload cache");
    const auto declines_bad = strix::profile::process_declines().snapshot();
    expect(declines_bad.size() == 1U && declines_bad[0].lever == "STRIX_DS41_ENGRAM_PAYLOAD_CACHE_MIB" &&
               declines_bad[0].effective == "0",
           "invalid MIB records a strix-decline/v1 diagnostic");

    strix::profile::process_declines().clear();
    set_env("STRIX_DS41_ENGRAM_PAYLOAD_CACHE_MIB", had_mib ? saved_mib.c_str() : nullptr);
    set_env("STRIX_DS41_ENGRAM_PAYLOAD_CACHE", had_on ? saved_on.c_str() : nullptr);
#endif
}

void test_uring_idle_workers_and_step_worker() {
    const auto bytes = row_file_bytes();
    const auto path = write_file("strix_engram_step_worker.bin", bytes);
    const std::vector<strix::engram::Table> tables{{4096U + 5U, 400U}, {4096U + 5U + 400U * 264U, 500U}};
    const std::vector<strix::engram::RowRequest> req0{{0U, 1U}, {0U, 17U}, {0U, 399U}};
    const std::vector<strix::engram::RowRequest> req1{{1U, 0U}, {1U, 42U}, {1U, 499U}};

    // 1. Worker threads are not spawned when io_uring is active; non-ring mode spawns the requested pool.
    {
        strix::engram::ReaderOptions opt;
        opt.row_bytes = 264U;
        opt.threads = 8U;
        opt.direct_io = true;
        opt.ring_io = true;
        opt.ring_depth = 64U;
        strix::engram::RowReader ring_reader(path, tables, opt);
        if (ring_reader.ring_io()) {
            expect(ring_reader.worker_threads() == 0U, "io_uring active: zero idle worker threads at construction");
            std::vector<std::uint8_t> out(req0.size() * 264U);
            ring_reader.read(req0, out);
            expect(ring_reader.worker_threads() == 0U, "io_uring active: zero worker threads after read");
        }
        opt.ring_io = false;
        strix::engram::RowReader pool_reader(path, tables, opt);
        expect(!pool_reader.ring_io() && pool_reader.worker_threads() == 8U,
               "non-ring mode spawns the configured worker pool");
    }

    // 2. StepWorker: lazy start, single persistent thread across steps, staged reads, error propagation, unwinding.
    {
        strix::engram::ReaderOptions opt;
        opt.row_bytes = 264U;
        opt.threads = 2U;
        opt.direct_io = false;
        opt.ring_io = false;
        strix::engram::RowReader reader(path, tables, opt);
        strix::engram::StepWorker worker;
        expect(!worker.started(), "StepWorker does not spawn a thread before first start()");

        std::thread::id first_tid{};
        std::vector<std::uint8_t> out0(req0.size() * 264U), out1(req1.size() * 264U);
        std::vector<std::uint8_t> ref0(req0.size() * 264U), ref1(req1.size() * 264U);
        reader.read(req0, ref0);
        reader.read(req1, ref1);

        {
            auto active = worker.start([&](strix::engram::StepWorker& w) {
                first_tid = std::this_thread::get_id();
                reader.read(req0, out0);
                w.signal_stage(1U);
                reader.read(req1, out1);
                w.signal_stage(2U);
            });
            active.wait_stage(1U);
            expect(out0 == ref0, "StepWorker stage 1 bytes match RowReader::read");
            active.wait_stage(2U);
            expect(out1 == ref1, "StepWorker stage 2 bytes match RowReader::read");
            active.finish();
            expect(!active.active(), "StepWorker::Active becomes inactive after finish()");
        }
        expect(worker.started(), "StepWorker thread persists after step");

        // Second step reuses the exact same thread id (zero per-step thread creation).
        std::thread::id second_tid{};
        {
            auto active = worker.start([&](strix::engram::StepWorker& w) {
                second_tid = std::this_thread::get_id();
                w.signal_stage(1U);
            });
            active.finish();
        }
        expect(first_tid == second_tid && first_tid != std::this_thread::get_id(),
               "StepWorker reuses one persistent worker thread across steps");

        // Error propagation on wait_stage and RAII unwinding safety.
        {
            auto active = worker.start([&](strix::engram::StepWorker&) {
                throw std::runtime_error("simulated engram failure");
            });
            expect(throws([&] { active.wait_stage(1U); }), "StepWorker rethrows task exception on wait_stage");
            // active destructor runs here without throwing (unwinding safety) and resets busy state.
        }
        // Error propagation on finish() when wait_stage is not called.
        {
            auto active = worker.start([&](strix::engram::StepWorker&) {
                throw std::runtime_error("simulated finish failure");
            });
            expect(throws([&] { active.finish(); }), "StepWorker rethrows task exception on finish()");
        }
        // Worker remains healthy after exceptions.
        bool ran = false;
        {
            auto active = worker.start([&](strix::engram::StepWorker& w) {
                ran = true;
                w.signal_stage(1U);
            });
            active.finish();
        }
        expect(ran, "StepWorker remains usable after failed steps");
    }

    std::filesystem::remove(path);
}

void test_multi_shard_row_reader() {
    constexpr std::size_t kShards = 4;
    constexpr std::size_t kRowBytes = 192;  // Hy4.1-flash BF16 row geometry
    std::array<std::vector<std::uint8_t>, kShards> blobs;
    std::array<std::filesystem::path, kShards> paths;
    std::vector<strix::engram::Table> tables;
    Lcg g{913};
    for (std::size_t s = 0; s < kShards; ++s) {
        blobs[s].resize(4096U * 8U + 19U);
        for (auto& b : blobs[s]) b = static_cast<std::uint8_t>(g.next());
        const std::string name = "strix_engram_shard_" + std::to_string(s) + ".bin";
        paths[s] = write_file(name.c_str(), blobs[s]);
        tables.push_back({128U + s * 64U, 120U, paths[s]});
    }
    for (bool direct : {true, false}) {
        strix::engram::ReaderOptions opt;
        opt.row_bytes = kRowBytes;
        opt.threads = 4U;
        opt.direct_io = direct;
        opt.ring_io = direct;
        opt.ring_depth = 64U;
        opt.payload_cache_bytes = direct ? (32U << 10U) : 0U;
        strix::engram::RowReader reader(tables, opt);
        if (reader.ring_io()) expect(reader.worker_threads() == 0U, "multi-shard ring spawns zero fallback workers");
        std::vector<strix::engram::RowRequest> req;
        for (std::uint32_t s = 0; s < kShards; ++s) {
            // Include same-page neighbors, page-crossing rows, and duplicates across all 4 shards.
            req.push_back({s, 0U});
            req.push_back({s, 1U});
            req.push_back({s, 20U});
            req.push_back({s, 21U});
            req.push_back({s, 119U});
            req.push_back({s, 20U});
        }
        std::vector<std::uint8_t> out(req.size() * kRowBytes);
        reader.read(req, out);
        bool same = true;
        for (std::size_t i = 0; i < req.size(); ++i) {
            const auto& r = req[i];
            const auto off = tables[r.table].file_offset + r.row * kRowBytes;
            same = same && std::memcmp(out.data() + i * kRowBytes, blobs[r.table].data() + off, kRowBytes) == 0;
        }
        expect(same, direct ? "4-shard multi-FD reader (direct+ring)" : "4-shard multi-FD reader (plain)");
    }
    for (const auto& p : paths) std::filesystem::remove(p);
}

void set_test_env(const char* key, const char* value) {
#if defined(_WIN32)
    ::_putenv_s(key, value ? value : "");
#else
    if (value) ::setenv(key, value, 1);
    else ::unsetenv(key);
#endif
}

struct ScopedEnv {
    std::string key;
    std::string prev;
    bool had = false;
    explicit ScopedEnv(const char* k) : key(k) {
        if (const char* p = strix::envcfg::lookup_unrecorded(k)) {
            had = true;
            prev = p;
        }
    }
    ~ScopedEnv() { set_test_env(key.c_str(), had ? prev.c_str() : nullptr); }
};

void test_clock_cold_insert_referenced_false() {
    std::vector<std::uint8_t> bytes(96U * 16U);
    for (std::size_t i = 0; i < bytes.size(); ++i) bytes[i] = static_cast<std::uint8_t>((i * 37U + 11U) & 0xFFU);
    const auto path = write_file("strix_engram_clock_cold.bin", bytes);
    const std::vector<strix::engram::Table> tables{{0U, 16U}};
    // row_bytes = 96 -> entry_bytes = 112, +16 index = 128 B/entry -> budget 256 => capacity == 2.
    {
        strix::engram::ReaderOptions o;
        o.row_bytes = 96U;
        o.threads = 1U;
        o.direct_io = false;
        o.ring_io = false;
        o.payload_cache_bytes = 256U;
        strix::engram::RowReader reader(path, tables, o);
        expect(reader.stats().cache_capacity == 2U, "CLOCK test cache capacity == 2");

        std::vector<std::uint8_t> buf(96U);
        auto read_row = [&](std::uint64_t r) {
            const strix::engram::RowRequest req{0U, r};
            reader.read(std::span(&req, 1), buf);
        };
        // Fill A(0) and B(1), then hit both so A.ref=true, B.ref=true.
        read_row(0U);
        read_row(1U);
        read_row(0U);
        read_row(1U);
        expect(reader.stats().payload_hits == 2U && reader.stats().payload_misses == 2U, "A and B promoted to hot");

        // Cold insert C(2): sweeps A(true->false), B(true->false), evicts A at slot 0, inserts C with ref=false, hand=1.
        read_row(2U);
        expect(reader.stats().cache_evictions == 1U, "C evicted A");

        // Promote B(1) back to hot (B.ref=true).
        read_row(1U);
        expect(reader.stats().payload_hits == 3U && reader.stats().payload_misses == 3U, "B is still hot");

        // Cold insert D(3): hand=1 sees B.ref=true -> clears B.ref=false, hand=0 sees C.ref=false -> evicts cold C!
        // (With the old bug C.ref=true, hand would wrap around and evict hot B instead!)
        read_row(3U);
        expect(reader.stats().cache_evictions == 2U, "D triggered one eviction");

        const auto before = reader.stats();
        read_row(1U);  // Hot B must survive!
        const auto after_b = reader.stats();
        expect(after_b.payload_hits == before.payload_hits + 1U && after_b.payload_misses == before.payload_misses,
               "cold insert referenced=false: hot B survived eviction of cold one-shot C");

        read_row(2U);  // Cold C must have been evicted!
        const auto after_c = reader.stats();
        expect(after_c.payload_misses == after_b.payload_misses + 1U,
               "cold insert referenced=false: cold one-shot C was evicted");
        expect(std::fabs(after_c.hit_rate() - static_cast<double>(after_c.payload_hits) /
                                                  static_cast<double>(after_c.payload_hits + after_c.payload_misses)) < 1e-12,
               "ReaderStats::hit_rate() matches hits / (hits + misses)");
    }
    std::filesystem::remove(path);
}

void test_speculative_commit_gating() {
    std::vector<std::uint8_t> bytes(96U * 32U);
    Lcg g{2026};
    for (auto& b : bytes) b = static_cast<std::uint8_t>(g.next());
    const auto path = write_file("strix_engram_spec_gate.bin", bytes);
    const std::vector<strix::engram::Table> tables{{0U, 32U}};
    // capacity == 4 (4 * 128 = 512 B).
    {
        strix::engram::ReaderOptions o;
        o.row_bytes = 96U;
        o.threads = 2U;
        o.direct_io = false;
        o.ring_io = false;
        o.payload_cache_bytes = 512U;
        strix::engram::RowReader reader(path, tables, o);
        expect(reader.stats().cache_capacity == 4U, "speculative test cache capacity == 4");

        // Warm 4 hot entries H0..H3 (rows 0..3).
        std::vector<strix::engram::RowRequest> hot{{0U, 0U}, {0U, 1U}, {0U, 2U}, {0U, 3U}};
        std::vector<std::uint8_t> hot_out(hot.size() * 96U);
        reader.read(hot, hot_out);
        reader.read(hot, hot_out);
        expect(reader.stats().cache_entries == 4U && reader.stats().cache_evictions == 0U && reader.stats().payload_hits == 4U,
               "hot entries cached and promoted");

        // Speculative verify window of R=4 tokens, 2 heads/token (8 draft rows: rows 10..17).
        std::vector<strix::engram::RowRequest> draft;
        for (std::uint64_t r = 10U; r < 18U; ++r) draft.push_back({0U, r});
        std::vector<std::uint8_t> draft_out(draft.size() * 96U);
        reader.read_speculative(draft, draft_out, /*token_stride=*/2U, /*token_base=*/0U);
        bool bytes_ok = true;
        for (std::size_t i = 0; i < draft.size(); ++i)
            bytes_ok = bytes_ok && std::memcmp(draft_out.data() + i * 96U, bytes.data() + draft[i].row * 96U, 96U) == 0;
        expect(bytes_ok, "read_speculative returns exact file bytes");
        expect(reader.stats().staged_spec_misses == 8U && reader.stats().cache_evictions == 0U,
               "uncommitted draft misses are staged without evicting hot entries");

        // Reject all drafts (kept = 0): zero evictions, all 4 hot rows still hit!
        reader.commit_speculative(0U);
        const auto after_reject = reader.stats();
        expect(after_reject.staged_spec_misses == 0U && after_reject.discarded_spec_misses == 8U &&
                   after_reject.cache_evictions == 0U,
               "rejected draft rows discarded without polluting cache");
        reader.read(hot, hot_out);
        expect(reader.stats().payload_hits == after_reject.payload_hits + 4U &&
                   reader.stats().payload_misses == after_reject.payload_misses,
               "hot entries 100% preserved after full draft rejection");

        // Partial accept (kept = 1 -> accepts token 0's 2 rows {10, 11}, discards tokens 1..3's 6 rows {12..17}).
        reader.read_speculative(draft, draft_out, 2U, 0U);
        const auto before_partial = reader.stats();
        reader.commit_speculative(1U);
        const auto after_partial = reader.stats();
        expect(after_partial.staged_spec_misses == 0U &&
                   after_partial.committed_inserts == before_partial.committed_inserts + 2U &&
                   after_partial.discarded_spec_misses == before_partial.discarded_spec_misses + 6U,
               "partial commit admits accepted prefix and discards rejected tail");
        std::vector<strix::engram::RowRequest> accepted{{0U, 10U}, {0U, 11U}};
        std::vector<std::uint8_t> two(2U * 96U);
        reader.read(accepted, two);
        expect(reader.stats().payload_hits == after_partial.payload_hits + 2U, "accepted draft rows hit cache");
        const auto before_rej_check = reader.stats();
        std::vector<strix::engram::RowRequest> rejected{{0U, 16U}, {0U, 17U}};
        reader.read(rejected, two);
        expect(reader.stats().payload_misses == before_rej_check.payload_misses + 2U,
               "rejected draft rows were never admitted to cache");

        // Multi-slot mask commit & discard_speculative.
        std::vector<strix::engram::RowRequest> multi{{0U, 20U}, {0U, 21U}, {0U, 22U}, {0U, 23U}};
        std::vector<std::uint8_t> four(4U * 96U);
        reader.read_speculative(multi, four, 1U, 0U);
        const std::array<std::uint8_t, 4> mask{0U, 1U, 0U, 1U};
        const auto before_mask = reader.stats();
        reader.commit_speculative_mask(mask);
        const auto after_mask = reader.stats();
        expect(after_mask.committed_inserts == before_mask.committed_inserts + 2U &&
                   after_mask.discarded_spec_misses == before_mask.discarded_spec_misses + 2U,
               "commit_speculative_mask admits only masked tokens");
        reader.read_speculative(std::vector<strix::engram::RowRequest>{{0U, 24U}, {0U, 25U}}, two, 1U, 0U);
        const auto before_disc = reader.stats();
        reader.discard_speculative();
        expect(reader.stats().staged_spec_misses == 0U &&
                   reader.stats().discarded_spec_misses == before_disc.discarded_spec_misses + 2U,
               "discard_speculative clears queue and counts discarded misses");
        expect(throws([&] { reader.read_speculative(accepted, two, 0U, 0U); }), "token_stride == 0 rejected");
    }
    std::filesystem::remove(path);
}

void test_dynamic_payload_cache_sizing() {
    using strix::engram::PayloadCacheBudgetPolicy;
    using strix::engram::compute_payload_cache_budget;
    constexpr std::uint64_t kMiB = 1ULL << 20U;
    constexpr std::uint64_t kGiB = 1ULL << 30U;

    // Pure policy checks across hardware profiles.
    expect(compute_payload_cache_budget(75ULL * kGiB, 0U) == 0U, "default_mib == 0 disables cache");
    expect(compute_payload_cache_budget(0U, 256U) == 256ULL * kMiB, "unknown RAM falls back to default_mib");
    expect(compute_payload_cache_budget(8ULL * kGiB, 256U) == 128ULL * kMiB, "8 GiB free falls back to avail/64");
    expect(compute_payload_cache_budget(16ULL * kGiB, 256U) == 256ULL * kMiB, "16 GiB free boundary uses 256 MiB");
    expect(compute_payload_cache_budget(20ULL * kGiB, 256U) == 4ULL * kGiB, "20 GiB free preserves 16 GiB headroom");
    const auto strix_halo_budget = compute_payload_cache_budget(75ULL * kGiB, 256U);
    expect(strix_halo_budget >= 33ULL * kGiB && strix_halo_budget <= 34ULL * kGiB &&
               (75ULL * kGiB - strix_halo_budget) >= 16ULL * kGiB,
           "128 GiB Strix Halo (75 GiB free) auto-sizes to ~33.75 GiB preserving >= 16 GiB headroom");
    expect(compute_payload_cache_budget(200ULL * kGiB, 256U) == 48ULL * kGiB, "200 GiB free caps at 48 GiB");

    // Monotonicity across available RAM sweep.
    const std::uint64_t samples[] = {
        4ULL * kGiB, 8ULL * kGiB, 16ULL * kGiB, 16ULL * kGiB + 100ULL * kMiB,
        16ULL * kGiB + 512ULL * kMiB, 20ULL * kGiB, 32ULL * kGiB, 75ULL * kGiB, 200ULL * kGiB};
    bool mono = true;
    std::uint64_t prev = 0U;
    for (const auto avail : samples) {
        const auto b = compute_payload_cache_budget(avail, 256U);
        mono = mono && b >= prev && b <= avail;
        prev = b;
    }
    expect(mono, "dynamic payload cache budget is monotonic and never exceeds available RAM");

    // Env overrides via strix::envcfg::* (both primary and alias, plus default OFF i8 switch).
    ScopedEnv save_primary("STRIX_ENGRAM_PAYLOAD_CACHE_MIB");
    ScopedEnv save_alias("STRIX_ENGRAM_CACHE_MIB");
    ScopedEnv save_i8("STRIX_ENGRAM_CACHE_I8");
    set_test_env("STRIX_ENGRAM_PAYLOAD_CACHE_MIB", nullptr);
    set_test_env("STRIX_ENGRAM_CACHE_MIB", nullptr);
    set_test_env("STRIX_ENGRAM_CACHE_I8", nullptr);

    const auto avail_now = strix::engram::available_host_memory_bytes();
    expect(strix::engram::default_payload_cache_budget(256U) == compute_payload_cache_budget(avail_now, 256U),
           "unset env resolves to dynamic free-RAM budget");
    // DS41 adapter delegates to dynamic free-RAM sizing when STRIX_DS41_ENGRAM_PAYLOAD_CACHE_MIB is unset.
    {
        ScopedEnv save_ds41_on("STRIX_DS41_ENGRAM_PAYLOAD_CACHE");
        ScopedEnv save_ds41_mib("STRIX_DS41_ENGRAM_PAYLOAD_CACHE_MIB");
        set_test_env("STRIX_DS41_ENGRAM_PAYLOAD_CACHE", "1");
        set_test_env("STRIX_DS41_ENGRAM_PAYLOAD_CACHE_MIB", nullptr);
        const auto ds41_auto = strix::ds41::engram_payload_cache_budget();
        const auto ref_auto = compute_payload_cache_budget(avail_now, 256U);
        const auto diff = ds41_auto > ref_auto ? (ds41_auto - ref_auto) : (ref_auto - ds41_auto);
        expect(diff <= (64ULL * kMiB), "DS41 unset MiB resolves to dynamic free-RAM budget");
        set_test_env("STRIX_DS41_ENGRAM_PAYLOAD_CACHE_MIB", "320");
        const auto expect_320 = avail_now != 0U ? std::min<std::uint64_t>(320ULL * kMiB, avail_now) : 320ULL * kMiB;
        expect(strix::ds41::engram_payload_cache_budget() == expect_320,
               "DS41 explicit STRIX_DS41_ENGRAM_PAYLOAD_CACHE_MIB overrides dynamic budget");
    }
    set_test_env("STRIX_ENGRAM_PAYLOAD_CACHE_MIB", "0");
    expect(strix::engram::default_payload_cache_budget(256U) == 0U, "STRIX_ENGRAM_PAYLOAD_CACHE_MIB=0 disables cache");
    set_test_env("STRIX_ENGRAM_PAYLOAD_CACHE_MIB", "512");
    const auto expect_512 = avail_now != 0U ? std::min<std::uint64_t>(512ULL * kMiB, avail_now) : 512ULL * kMiB;
    expect(strix::engram::default_payload_cache_budget(256U) == expect_512,
           "STRIX_ENGRAM_PAYLOAD_CACHE_MIB overrides auto budget");
    set_test_env("STRIX_ENGRAM_PAYLOAD_CACHE_MIB", nullptr);
    set_test_env("STRIX_ENGRAM_CACHE_MIB", "384");
    const auto expect_384 = avail_now != 0U ? std::min<std::uint64_t>(384ULL * kMiB, avail_now) : 384ULL * kMiB;
    expect(strix::engram::default_payload_cache_budget(256U) == expect_384,
           "STRIX_ENGRAM_CACHE_MIB alias overrides auto budget");
    set_test_env("STRIX_ENGRAM_CACHE_MIB", "not_a_number");
    expect(throws([] { (void)strix::engram::default_payload_cache_budget(256U); }),
           "invalid cache MiB override throws std::invalid_argument");

    expect(!strix::engram::cache_i8_bf16_enabled(), "STRIX_ENGRAM_CACHE_I8 defaults OFF");
    set_test_env("STRIX_ENGRAM_CACHE_I8", "1");
    expect(strix::engram::cache_i8_bf16_enabled(), "STRIX_ENGRAM_CACHE_I8=1 opts in");
    set_test_env("STRIX_ENGRAM_CACHE_I8", "0");
    expect(!strix::engram::cache_i8_bf16_enabled(), "STRIX_ENGRAM_CACHE_I8=0 opts out");
    set_test_env("STRIX_ENGRAM_CACHE_I8", "maybe");
    expect(throws([] { (void)strix::engram::cache_i8_bf16_enabled(); }), "invalid STRIX_ENGRAM_CACHE_I8 throws");
}

void test_cache_i8_bf16_codec_and_reader() {
    using namespace strix::engram;
    constexpr std::uint32_t kElem = 96U;
    const RowFormat bf16_fmt{kElem, RowScale::bf16};
    const RowFormat i8_fmt{kElem, RowScale::i8_bf16_per_row};
    expect(bf16_fmt.bytes() == 192U && i8_fmt.bytes() == 98U, "BF16 is 192 B and i8_bf16_per_row is 98 B");

    // Generate 64 diverse BF16 rows (random Gaussian-like, zero, negative-only, tiny, large).
    constexpr std::uint32_t kRows = 64U;
    std::vector<std::uint8_t> disk(kRows * 192U, 0U);
    Lcg g{98765};
    auto rand_uniform = [&] { return -1.0F + 2.0F * static_cast<float>(g.next() & 0xFFFFFFU) / 16777216.0F; };
    auto write_bf16 = [](std::uint8_t* dst, float v) {
        const std::uint16_t b = strix::weight::scalar_float::bf16_encode(v);
        dst[0] = static_cast<std::uint8_t>(b & 0xFFU);
        dst[1] = static_cast<std::uint8_t>(b >> 8U);
    };
    for (std::uint32_t r = 0; r < kRows; ++r) {
        std::uint8_t* row = disk.data() + std::size_t{r} * 192U;
        if (r == 0U) continue;  // all zeros
        for (std::uint32_t j = 0; j < kElem; ++j) {
            // Sum of 4 uniforms approximates N(0, 1) like real Engram embeddings.
            float v = 0.5F * (rand_uniform() + rand_uniform() + rand_uniform() + rand_uniform());
            if (r == 1U) v = -std::fabs(v) - 0.05F;  // negative-only
            else if (r == 2U) v *= 1.0e-35F;         // tiny subnormal-scale
            else if (r == 3U) v *= 500.0F;           // large magnitude
            write_bf16(row + 2U * j, v);
        }
    }

    // Round-trip accuracy & post-RMSNorm cosine similarity.
    std::vector<float> norm_w(kElem, 1.0F);
    for (std::uint32_t j = 0; j < kElem; ++j) norm_w[j] = strix::numeric::round_to_bf16(0.5F + 0.5F * std::fabs(rand_uniform()));
    auto cosine = [](std::span<const float> a, std::span<const float> b) {
        double dot = 0.0, na = 0.0, nb = 0.0;
        for (std::size_t i = 0; i < a.size(); ++i) {
            dot += static_cast<double>(a[i]) * static_cast<double>(b[i]);
            na += static_cast<double>(a[i]) * static_cast<double>(a[i]);
            nb += static_cast<double>(b[i]) * static_cast<double>(b[i]);
        }
        return (na > 0.0 && nb > 0.0) ? dot / std::sqrt(na * nb) : 1.0;
    };
    double min_raw_cos = 1.0, min_rms_cos = 1.0;
    bool zero_exact = true;
    std::vector<std::uint8_t> encoded_all(kRows * 98U);
    for (std::uint32_t r = 0; r < kRows; ++r) {
        const auto bf_row = std::span<const std::uint8_t>(disk.data() + std::size_t{r} * 192U, 192U);
        const auto i8_row = std::span<std::uint8_t>(encoded_all.data() + std::size_t{r} * 98U, 98U);
        encode_bf16_row_to_i8_bf16(bf_row, i8_row, kElem);
        std::array<float, kElem> ref_f{}, got_f{};
        decode_row(bf16_fmt, bf_row, ref_f);
        decode_row(i8_fmt, i8_row, got_f);
        if (r == 0U) {
            for (float v : got_f) zero_exact = zero_exact && (v == 0.0F);
            continue;
        }
        min_raw_cos = std::min(min_raw_cos, cosine(ref_f, got_f));
        // Also verify decode_i8_bf16_row_to_bf16 round-trip agrees closely.
        std::array<std::uint8_t, 192U> rt_bf{};
        decode_i8_bf16_row_to_bf16(i8_row, rt_bf, kElem);
        std::array<float, kElem> rt_f{};
        decode_row(bf16_fmt, rt_bf, rt_f);
        min_raw_cos = std::min(min_raw_cos, cosine(ref_f, rt_f));

        // Post-head_rms_bf16 cosine (Hy4.1 Engram eps = 0x1p-23f) for normal rows.
        if (r != 2U) {
            std::array<float, kElem> ref_rms{}, got_rms{};
            RowPrepView rv{RowPrepForm::head_rms_bf16, bf16_fmt, bf_row.data(), 1U, ref_rms.data(), norm_w.data(), 1U, 0x1p-23F};
            RowPrepView gv{RowPrepForm::head_rms_bf16, i8_fmt, i8_row.data(), 1U, got_rms.data(), norm_w.data(), 1U, 0x1p-23F};
            row_prep_reference(rv);
            row_prep_reference(gv);
            min_rms_cos = std::min(min_rms_cos, cosine(ref_rms, got_rms));
        }
    }
    expect(zero_exact, "98 B codec preserves all-zero rows exactly");
    expect(min_raw_cos > 0.9999, "98 B codec raw decode cosine > 0.9999");
    expect(min_rms_cos > 0.9999, "98 B codec post-RMSNorm cosine > 0.9999");

    // End-to-end RowReader + PayloadCache capacity (+75% rows/GiB) + ReadAhead with cache_i8_bf16.
    const auto path = write_file("strix_engram_i8_codec.bin", disk);
    const std::vector<Table> tables{{0U, kRows}};
    constexpr std::uint64_t kBudget = 1ULL << 20U;
    {
        ReaderOptions opt_bf16;
        opt_bf16.row_bytes = 192U;
        opt_bf16.threads = 2U;
        opt_bf16.direct_io = false;
        opt_bf16.payload_cache_bytes = kBudget;
        opt_bf16.cache_i8_bf16 = false;
        RowReader reader_bf16(path, tables, opt_bf16);

        for (const bool direct : {false, true}) {
            ReaderOptions opt_i8 = opt_bf16;
            opt_i8.direct_io = direct;
            opt_i8.cache_i8_bf16 = true;
            RowReader reader_i8(path, tables, opt_i8);
            expect(reader_i8.disk_row_bytes() == 192U && reader_i8.row_bytes() == 98U && reader_i8.cache_i8_bf16(),
                   "RowReader cache_i8_bf16 exposes 192 B disk / 98 B output");
            expect(reader_i8.stats().cache_capacity > (reader_bf16.stats().cache_capacity * 17U) / 10U,
                   "98 B cache codec increases capacity by +75% per byte budget");
            std::vector<RowRequest> req;
            for (std::uint32_t r = 0; r < kRows; ++r) req.push_back({0U, r});
            req.push_back({0U, 5U});  // in-batch duplicate
            std::vector<std::uint8_t> out_miss(req.size() * 98U), out_hit(req.size() * 98U);
            reader_i8.read(req, out_miss);
            reader_i8.read(req, out_hit);
            expect(out_miss == out_hit, "98 B cached hit bytes equal cold miss transcoded bytes");
            bool match_ref = true;
            for (std::size_t i = 0; i < req.size(); ++i)
                match_ref = match_ref &&
                            std::memcmp(out_hit.data() + i * 98U, encoded_all.data() + req[i].row * 98U, 98U) == 0;
            expect(match_ref, "RowReader cache_i8_bf16 output matches encode_bf16_row_to_i8_bf16 bitwise");
            expect(reader_i8.stats().payload_hits == kRows && reader_i8.stats().payload_hit_bytes == kRows * 98U,
                   "98 B cache hit byte accounting uses 98 B/row");
            if (!direct) {
                ReadAhead ahead(reader_i8);
                const auto ticket = ahead.submit(req);
                const auto got = ahead.wait(ticket);
                expect(got.size() == out_hit.size() && std::memcmp(got.data(), out_hit.data(), got.size()) == 0,
                       "ReadAhead supports 98 B cache_i8_bf16 RowReader");
                ahead.release(ticket);
            }
        }
    }
    std::filesystem::remove(path);
}

void test_ds41_lazy_engram_reader() {
    const auto path = std::filesystem::temp_directory_path() / "strix_engram_ds41_lazy_test.bin";
    constexpr std::uint64_t kRows = 16U;
    std::vector<std::uint8_t> data(kRows * 264U, 0U);
    for (std::size_t i = 0; i < data.size(); ++i) data[i] = static_cast<std::uint8_t>((i * 37U + 13U) & 0xffU);
    {
        std::ofstream out(path, std::ios::binary | std::ios::trunc);
        out.write(reinterpret_cast<const char*>(data.data()), static_cast<std::streamsize>(data.size()));
    }
    ScopedEnv save_on("STRIX_DS41_ENGRAM_PAYLOAD_CACHE");
    ScopedEnv save_mib("STRIX_DS41_ENGRAM_PAYLOAD_CACHE_MIB");
    set_test_env("STRIX_DS41_ENGRAM_PAYLOAD_CACHE", "1");
    set_test_env("STRIX_DS41_ENGRAM_PAYLOAD_CACHE_MIB", "1");
    {
        // Construct lazy holder pointing at non-existent path first to prove construction does NOT open/allocate.
        strix::ds41::LazyEngramRowReader never_opened(
            path.parent_path() / "strix_engram_nonexistent_never_opened.bin",
            std::vector<strix::ds41::EngramTable>{{0U, kRows}}, 2U, false);
        expect(!never_opened.initialized(), "LazyEngramRowReader does not construct reader before first get()");

        // Shared lazy holder: initializes once on first get(), returns identical shared_ptr thereafter, honors MiB override.
        auto shared_lazy = std::make_shared<strix::ds41::LazyEngramRowReader>(
            path, std::vector<strix::ds41::EngramTable>{{0U, kRows}}, 2U, false);
        expect(!shared_lazy->initialized(), "shared LazyEngramRowReader starts uninitialized");
        auto r1 = shared_lazy->get();
        expect(shared_lazy->initialized() && r1 != nullptr, "LazyEngramRowReader materializes on first get()");
        auto r2 = shared_lazy->get();
        expect(r1.get() == r2.get(), "LazyEngramRowReader shares single EngramRowReader instance across callers");
        expect(r1->payload_cache(), "LazyEngramRowReader honors STRIX_DS41_ENGRAM_PAYLOAD_CACHE_MIB override");
        expect(r1->stats().cache_storage_bytes <= (1ULL << 20U),
               "LazyEngramRowReader cache storage respects 1 MiB explicit override");
        std::vector<std::uint8_t> out(2U * 264U, 0U);
        r1->read(std::vector<strix::ds41::EngramRowRequest>{{0U, 3U}, {0U, 11U}}, out);
        expect(std::memcmp(out.data(), data.data() + 3U * 264U, 264U) == 0 &&
                   std::memcmp(out.data() + 264U, data.data() + 11U * 264U, 264U) == 0,
               "LazyEngramRowReader returns exact 264-byte DS41 rows");
    }
    std::filesystem::remove(path);
}

void test_hot_snapshot_comprehensive() {
    using namespace strix::engram;
    namespace fs = std::filesystem;

    // Isolated temp directory for all snapshot test files.
    const fs::path root =
        fs::temp_directory_path() / ("strix_engram_hot_snap_test_" +
                                     std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    fs::create_directories(root);
    struct DirGuard {
        fs::path p;
        ~DirGuard() {
            std::error_code ec;
            fs::remove_all(p, ec);
        }
    } cleanup{root};

    auto write_blob = [&](const fs::path& p, const std::vector<std::uint8_t>& data) {
        std::ofstream out(p, std::ios::binary | std::ios::trunc);
        out.write(reinterpret_cast<const char*>(data.data()), static_cast<std::streamsize>(data.size()));
        expect(static_cast<bool>(out), "write test data file");
    };
    auto read_all_bytes = [&](const fs::path& p) {
        std::ifstream in(p, std::ios::binary | std::ios::ate);
        const std::streamoff sz = static_cast<std::streamoff>(in.tellg());
        in.seekg(0, std::ios::beg);
        std::vector<std::uint8_t> buf(static_cast<std::size_t>(sz > 0 ? sz : std::streamoff{0}));
        if (!buf.empty()) in.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(buf.size()));
        return buf;
    };
    auto has_tmp_leaks = [&](const fs::path& dir) {
        for (const auto& entry : fs::directory_iterator(dir)) {
            if (entry.path().filename().string().find(".tmp.") != std::string::npos) return true;
        }
        return false;
    };
    auto recompute_snapshot_crcs = [&](std::vector<std::uint8_t>& buf) {
        SnapshotHeader hdr{};
        std::memcpy(&hdr, buf.data(), sizeof(hdr));
        const auto layout = compute_snapshot_layout(hdr.table_count, hdr.entry_count, hdr.payload_row_bytes,
                                                    hdr.crc_block_shift);
        std::memset(buf.data() + offsetof(SnapshotHeader, directory_crc32c), 0, sizeof(hdr.directory_crc32c));
        const std::uint32_t dir_crc = strix::crc32c::compute(
            std::span<const std::byte>(reinterpret_cast<const std::byte*>(buf.data()),
                                       static_cast<std::size_t>(layout.payload_offset)));
        std::memcpy(buf.data() + offsetof(SnapshotHeader, directory_crc32c), &dir_crc, sizeof(dir_crc));
        const std::uint32_t file_crc = strix::crc32c::compute(
            std::span<const std::byte>(reinterpret_cast<const std::byte*>(buf.data()),
                                       static_cast<std::size_t>(layout.trailer_offset + 8ULL)));
        std::memcpy(buf.data() + static_cast<std::size_t>(layout.trailer_offset + 8ULL), &file_crc, sizeof(file_crc));
    };

    // Guard against inherited STRIX_ENGRAM_SNAPSHOT* env vars during explicit tests.
    ScopedEnv env_snap("STRIX_ENGRAM_SNAPSHOT");
    ScopedEnv env_load("STRIX_ENGRAM_SNAPSHOT_LOAD");
    ScopedEnv env_save("STRIX_ENGRAM_SNAPSHOT_SAVE");
    ScopedEnv env_max("STRIX_ENGRAM_SNAPSHOT_MAX_MIB");
    set_test_env("STRIX_ENGRAM_SNAPSHOT", nullptr);
    set_test_env("STRIX_ENGRAM_SNAPSHOT_LOAD", nullptr);
    set_test_env("STRIX_ENGRAM_SNAPSHOT_SAVE", nullptr);
    set_test_env("STRIX_ENGRAM_SNAPSHOT_MAX_MIB", nullptr);

    // -------------------------------------------------------------------------
    // 1. Multi-shard round-trip across all 3 production formats (192 B, 98 B, 264 B)
    //    + 2. Cross-path & shifted-offset portability.
    // -------------------------------------------------------------------------
    {
        constexpr std::size_t kShards = 4U;
        constexpr std::uint64_t kRowsPerShard = 80U;
        std::array<std::vector<std::uint8_t>, kShards> blobs;
        std::vector<Table> tables_a, tables_b;
        Lcg g{20261224ULL};
        for (std::size_t s = 0U; s < kShards; ++s) {
            blobs[s].resize(4096U + kRowsPerShard * 192U + 128U);
            for (auto& b : blobs[s]) b = static_cast<std::uint8_t>(g.next());
            const auto pa = root / ("hy4_a_" + std::to_string(s) + ".bin");
            write_blob(pa, blobs[s]);
            tables_a.push_back(Table{64U + s * 32U, kRowsPerShard, pa});

            // Copy to different filenames + shifted file offset (portable logical keys!).
            std::vector<std::uint8_t> shifted(256U + blobs[s].size(), 0x5AU);
            std::memcpy(shifted.data() + 256U, blobs[s].data(), blobs[s].size());
            const auto pb = root / ("hy4_b_moved_" + std::to_string(s) + ".bin");
            write_blob(pb, shifted);
            tables_b.push_back(Table{256U + 64U + s * 32U, kRowsPerShard, pb});
        }

        std::vector<RowRequest> hot_reqs;
        for (std::uint32_t s = 0U; s < kShards; ++s) {
            for (std::uint64_t r = 0U; r < 15U; ++r) hot_reqs.push_back({s, r * 4U});
        }
        const std::size_t K = hot_reqs.size();

        // 1a. 4-shard 192 B RowScale::bf16 (Hy4.1 default) + cross-path reload.
        {
            const auto snap_path = root / "hy4_bf16.ehs";
            std::vector<std::uint8_t> ref_out(K * 192U);
            {
                ReaderOptions o;
                o.row_bytes = 192U;
                o.threads = 2U;
                o.direct_io = false;
                o.payload_cache_bytes = 256ULL << 10U;
                o.disk_row_scale = RowScale::bf16;
                o.snapshot = SnapshotOptions{.load_path = {}, .save_path = snap_path, .max_bytes = 16ULL << 20U};
                RowReader r(tables_a, o);
                // Read twice so rows become hot (hits >= 1).
                r.read(hot_reqs, ref_out);
                r.read(hot_reqs, ref_out);
            }
            expect(fs::exists(snap_path) && !has_tmp_leaks(root), "192 B snapshot written atomically with zero tmp leak");

            // Reload against moved paths & shifted base offsets!
            ReaderOptions o2;
            o2.row_bytes = 192U;
            o2.threads = 2U;
            o2.direct_io = false;
            o2.payload_cache_bytes = 256ULL << 10U;
            o2.disk_row_scale = RowScale::bf16;
            o2.snapshot = SnapshotOptions{.load_path = snap_path, .save_path = {}, .max_bytes = 16ULL << 20U};
            RowReader r2(tables_b, o2);
            expect(r2.stats().snapshot_loaded_entries == K && r2.stats().cache_entries == K,
                   "192 B cross-path snapshot preloaded all K entries");
            std::vector<std::uint8_t> got_out(K * 192U, 0U);
            r2.read(hot_reqs, got_out);
            const auto st2 = r2.stats();
            expect(st2.page_reads == 0U && st2.payload_hits == K && st2.payload_misses == 0U && got_out == ref_out,
                   "192 B cross-path snapshot served 100% cache hits with bit-identical bytes");
        }

        // 1b. 4-shard 98 B RowScale::i8_bf16_per_row (Hy4.1 FAST cache codec) + format mismatch check.
        {
            const auto snap_i8 = root / "hy4_i8.ehs";
            std::vector<std::uint8_t> ref_i8(K * 98U);
            {
                ReaderOptions o;
                o.row_bytes = 192U;
                o.threads = 2U;
                o.direct_io = false;
                o.payload_cache_bytes = 256ULL << 10U;
                o.cache_i8_bf16 = true;
                o.disk_row_scale = RowScale::bf16;
                o.snapshot = SnapshotOptions{.load_path = {}, .save_path = snap_i8, .max_bytes = 16ULL << 20U};
                RowReader r(tables_a, o);
                r.read(hot_reqs, ref_i8);
                r.read(hot_reqs, ref_i8);
            }
            {
                ReaderOptions o;
                o.row_bytes = 192U;
                o.threads = 2U;
                o.direct_io = false;
                o.payload_cache_bytes = 256ULL << 10U;
                o.cache_i8_bf16 = true;
                o.disk_row_scale = RowScale::bf16;
                o.snapshot = SnapshotOptions{.load_path = snap_i8, .save_path = {}, .max_bytes = 16ULL << 20U};
                RowReader r(tables_b, o);
                std::vector<std::uint8_t> got(K * 98U, 0U);
                r.read(hot_reqs, got);
                const auto st = r.stats();
                expect(st.snapshot_loaded_entries == K && st.page_reads == 0U && st.payload_hits == K && got == ref_i8,
                       "98 B i8_bf16 snapshot round-trip 100% hits and exact bytes");
            }
            // Format mismatch: 98 B i8 snapshot loaded by 192 B bf16 reader (and vice versa) -> graceful fallback!
            {
                ReaderOptions o_bf;
                o_bf.row_bytes = 192U;
                o_bf.threads = 2U;
                o_bf.direct_io = false;
                o_bf.payload_cache_bytes = 256ULL << 10U;
                o_bf.cache_i8_bf16 = false;
                o_bf.disk_row_scale = RowScale::bf16;
                o_bf.snapshot = SnapshotOptions{.load_path = snap_i8, .save_path = {}, .max_bytes = 16ULL << 20U};
                RowReader r_bf(tables_a, o_bf);
                expect(r_bf.stats().snapshot_loaded_entries == 0U && r_bf.stats().cache_entries == 0U,
                       "98 B snapshot gracefully ignored by 192 B bf16 reader");
                std::vector<std::uint8_t> out(192U);
                r_bf.read(std::vector<RowRequest>{{0U, 0U}}, out);
                expect(std::memcmp(out.data(), blobs[0].data() + tables_a[0].file_offset, 192U) == 0,
                       "192 B reader serves exact disk bytes after ignoring 98 B snapshot");
            }
            {
                ReaderOptions o_i8;
                o_i8.row_bytes = 192U;
                o_i8.threads = 2U;
                o_i8.direct_io = false;
                o_i8.payload_cache_bytes = 256ULL << 10U;
                o_i8.cache_i8_bf16 = true;
                o_i8.disk_row_scale = RowScale::bf16;
                o_i8.snapshot = SnapshotOptions{.load_path = root / "hy4_bf16.ehs", .save_path = {},
                                                .max_bytes = 16ULL << 20U};
                RowReader r_i8(tables_a, o_i8);
                expect(r_i8.stats().snapshot_loaded_entries == 0U && r_i8.stats().cache_entries == 0U,
                       "192 B bf16 snapshot gracefully ignored by 98 B i8 reader");
            }
        }

        // 1c. 2-table 264 B RowScale::e8m0_per32 (DS41).
        {
            std::vector<std::uint8_t> ds_blob(4096U + 200U * 264U);
            for (auto& b : ds_blob) b = static_cast<std::uint8_t>(g.next());
            const auto ds_path = root / "ds41_264.bin";
            write_blob(ds_path, ds_blob);
            const std::vector<Table> ds_tables{{128U, 90U}, {128U + 90U * 264U, 110U}};
            const auto ds_snap = root / "ds41_264.ehs";
            std::vector<RowRequest> ds_reqs;
            for (std::uint64_t i = 0U; i < 20U; ++i) {
                ds_reqs.push_back({0U, i * 3U});
                ds_reqs.push_back({1U, i * 4U});
            }
            std::vector<std::uint8_t> ref_ds(ds_reqs.size() * 264U);
            {
                ReaderOptions o;
                o.row_bytes = 264U;
                o.threads = 2U;
                o.direct_io = false;
                o.payload_cache_bytes = 256ULL << 10U;
                o.disk_row_scale = RowScale::e8m0_per32;
                o.snapshot = SnapshotOptions{.load_path = {}, .save_path = ds_snap, .max_bytes = 16ULL << 20U};
                RowReader r(ds_path, ds_tables, o);
                r.read(ds_reqs, ref_ds);
                r.read(ds_reqs, ref_ds);
            }
            {
                ReaderOptions o;
                o.row_bytes = 264U;
                o.threads = 2U;
                o.direct_io = false;
                o.payload_cache_bytes = 256ULL << 10U;
                o.disk_row_scale = RowScale::e8m0_per32;
                o.snapshot = SnapshotOptions{.load_path = ds_snap, .save_path = {}, .max_bytes = 16ULL << 20U};
                RowReader r(ds_path, ds_tables, o);
                std::vector<std::uint8_t> got(ds_reqs.size() * 264U);
                r.read(ds_reqs, got);
                const auto st = r.stats();
                expect(st.snapshot_loaded_entries == ds_reqs.size() && st.page_reads == 0U &&
                           st.payload_hits == ds_reqs.size() && got == ref_ds,
                       "264 B DS41 e8m0_per32 snapshot round-trip 100% hits and exact bytes");
            }
        }
    }

    // -------------------------------------------------------------------------
    // 3. Top-K Zipf ranking, 0-hit exclusion, & CLOCK-sweep aging.
    // -------------------------------------------------------------------------
    {
        constexpr std::uint32_t kRow = 192U;
        constexpr std::uint64_t kTotalRows = 64U;
        std::vector<std::uint8_t> blob(kTotalRows * kRow);
        for (std::size_t i = 0U; i < blob.size(); ++i) blob[i] = static_cast<std::uint8_t>((i * 41U + 7U) & 0xFFU);
        const auto bin = root / "zipf.bin";
        write_blob(bin, blob);
        const std::vector<Table> tbls{{0U, kTotalRows}};
        const auto snap = root / "zipf_topk.ehs";

        // Cap snapshot so exactly 8 entries fit (64+16 + 8*8 + 4 -> 192 + 8*192 + 16 = 1744 B).
        const std::uint64_t exact_8_bytes = compute_snapshot_layout(1U, 8ULL, kRow).total_file_bytes;
        expect(snapshot_max_entries_for_budget(exact_8_bytes, 1U, kRow) == 8ULL,
               "snapshot_max_entries_for_budget exact boundary");

        {
            ReaderOptions o;
            o.row_bytes = kRow;
            o.threads = 2U;
            o.direct_io = false;
            o.payload_cache_bytes = 128ULL << 10U;
            o.disk_row_scale = RowScale::bf16;
            RowReader r(bin, tbls, o);
            std::vector<std::uint8_t> tmp(kRow);
            // Rows 0..19: 0-hit cold misses (read once -> score == 0, must NEVER be written!).
            for (std::uint64_t row = 0U; row < 20U; ++row) r.read(std::vector<RowRequest>{{0U, row}}, tmp);
            // Rows 20..25: 1-hit warm rows (read twice -> hits == 1).
            for (std::uint64_t row = 20U; row < 26U; ++row) {
                r.read(std::vector<RowRequest>{{0U, row}}, tmp);
                r.read(std::vector<RowRequest>{{0U, row}}, tmp);
            }
            // Rows 30..34: 20-hit super-hot rows (read 21 times -> hits == 20).
            for (std::uint64_t row = 30U; row < 35U; ++row) {
                for (int k = 0; k < 21; ++k) r.read(std::vector<RowRequest>{{0U, row}}, tmp);
            }
            const auto sr = r.save_snapshot(snap, exact_8_bytes);
            expect(sr.ok && sr.saved_entries == 8ULL, "Top-K save selected exactly 8 hottest rows");

            // Also verify explicit save when cache ONLY has 0-hit cold misses writes 0 entries.
            ReaderOptions o_cold = o;
            RowReader r_cold(bin, tbls, o_cold);
            for (std::uint64_t row = 0U; row < 10U; ++row) r_cold.read(std::vector<RowRequest>{{0U, row}}, tmp);
            const auto sr_cold = r_cold.save_snapshot(root / "only_cold.ehs", 1ULL << 20U);
            expect(sr_cold.ok && sr_cold.saved_entries == 0ULL, "0-hit unreferenced probationary rows are never written");
        }
        // Inspect the saved keys directly to verify descending heat order & tie-breaking!
        {
            const auto raw = read_all_bytes(snap);
            const auto layout = compute_snapshot_layout(1U, 8ULL, kRow);
            std::vector<std::uint64_t> saved_keys(8U);
            std::memcpy(saved_keys.data(), raw.data() + static_cast<std::size_t>(layout.keys_offset), 8U * 8U);
            bool top5_hot = true;
            for (std::size_t i = 0U; i < 5U; ++i) {
                top5_hot = top5_hot && (unpack_snapshot_row(saved_keys[i]) == 30ULL + i) &&
                           (unpack_snapshot_heat(saved_keys[i]) == 20U);
            }
            bool next3_warm = true;
            for (std::size_t i = 5U; i < 8U; ++i) {
                const std::uint64_t rw = unpack_snapshot_row(saved_keys[i]);
                next3_warm = next3_warm && (rw >= 20ULL && rw < 26ULL) && (unpack_snapshot_heat(saved_keys[i]) == 1U);
            }
            expect(top5_hot && next3_warm, "Top-K snapshot sorted hottest-first (20-hit rows, then 1-hit rows, 0 cold rows)");
        }

        // CLOCK-sweep aging: an early burst row that endures multiple CLOCK sweeps ages below a freshly hot row.
        {
            // row_bytes = 96 -> entry_bytes = 112 + 16 = 128 B/entry -> budget 512 B => capacity == 4.
            const std::vector<Table> tbl96{{0U, 64U}};
            ReaderOptions o;
            o.row_bytes = 96U;
            o.threads = 2U;
            o.direct_io = false;
            o.payload_cache_bytes = 512U;
            o.disk_row_scale = RowScale::none;
            RowReader r(bin, tbl96, o);
            expect(r.stats().cache_capacity == 4U, "aging test cache capacity == 4");
            std::vector<std::uint8_t> tmp(96U);
            // Warm row 0 with 16 hits, then keep hitting it gently between cold waves so it sweeps & ages!
            for (int k = 0; k < 17; ++k) r.read(std::vector<RowRequest>{{0U, 0U}}, tmp);
            // Drive 4 full CLOCK revolutions with cold misses on rows 10..39 while re-touching row 0 once per wave.
            for (std::uint64_t wave = 0U; wave < 4U; ++wave) {
                for (std::uint64_t c = 0U; c < 4U; ++c) {
                    r.read(std::vector<RowRequest>{{0U, 10U + wave * 4U + c}}, tmp);
                }
                r.read(std::vector<RowRequest>{{0U, 0U}}, tmp);  // keep row 0 alive across sweeps
            }
            // Now freshly warm row 1 with 16 hits (un-aged).
            for (int k = 0; k < 17; ++k) r.read(std::vector<RowRequest>{{0U, 1U}}, tmp);
            const auto snap_age = root / "aged.ehs";
            const auto one_entry_budget = compute_snapshot_layout(1U, 1ULL, 96U).total_file_bytes;
            const auto sr = r.save_snapshot(snap_age, one_entry_budget);
            expect(sr.ok && sr.saved_entries == 1ULL, "aging Top-1 save succeeded");
            const auto raw = read_all_bytes(snap_age);
            const auto lay = compute_snapshot_layout(1U, 1ULL, 96U);
            std::uint64_t top_key = 0U;
            std::memcpy(&top_key, raw.data() + static_cast<std::size_t>(lay.keys_offset), sizeof(top_key));
            expect(unpack_snapshot_row(top_key) == 1ULL && unpack_snapshot_heat(top_key) == 16U,
                   "CLOCK-sweep aging decayed early burst row 0 below fresh hot row 1");
        }
    }

    // -------------------------------------------------------------------------
    // 4. Pinning (referenced = true) on reload.
    // -------------------------------------------------------------------------
    {
        constexpr std::uint32_t kRow = 96U;
        std::vector<std::uint8_t> blob(32U * kRow);
        for (std::size_t i = 0U; i < blob.size(); ++i) blob[i] = static_cast<std::uint8_t>((i * 19U + 3U) & 0xFFU);
        const auto bin = root / "pin.bin";
        write_blob(bin, blob);
        const std::vector<Table> tbls{{0U, 32U}};
        const auto snap = root / "pin.ehs";

        // Capacity == 4 (budget = 512 B for 96 B rows). Save 4 hot rows (0, 1, 2, 3).
        {
            ReaderOptions o;
            o.row_bytes = kRow;
            o.threads = 2U;
            o.direct_io = false;
            o.payload_cache_bytes = 512U;
            o.snapshot = SnapshotOptions{.load_path = {}, .save_path = snap, .max_bytes = 64ULL << 10U};
            RowReader r(bin, tbls, o);
            std::vector<std::uint8_t> tmp(kRow);
            for (std::uint64_t row = 0U; row < 4U; ++row) {
                r.read(std::vector<RowRequest>{{0U, row}}, tmp);
                r.read(std::vector<RowRequest>{{0U, row}}, tmp);
            }
        }
        // Reload the 4 pinned rows into a capacity-4 cache.
        {
            ReaderOptions o;
            o.row_bytes = kRow;
            o.threads = 2U;
            o.direct_io = false;
            o.payload_cache_bytes = 512U;
            o.snapshot = SnapshotOptions{.load_path = snap, .save_path = {}, .max_bytes = 64ULL << 10U};
            RowReader r(bin, tbls, o);
            expect(r.stats().snapshot_loaded_entries == 4U && r.stats().cache_capacity == 4U,
                   "pinning test preloaded full capacity 4");
            std::vector<std::uint8_t> tmp(kRow);
            // 1 cold miss (row 10) sweeps all 4 pinned entries (ref: 1->0), evicts slot 0 (row 0), inserts cold row 10 (ref=0).
            r.read(std::vector<RowRequest>{{0U, 10U}}, tmp);
            // Re-hit warm loaded rows 1, 2, 3 (promoting them back to ref=1).
            const auto before_rehit = r.stats();
            r.read(std::vector<RowRequest>{{0U, 1U}}, tmp);
            r.read(std::vector<RowRequest>{{0U, 2U}}, tmp);
            r.read(std::vector<RowRequest>{{0U, 3U}}, tmp);
            const auto after_rehit = r.stats();
            expect(after_rehit.payload_hits == before_rehit.payload_hits + 3U &&
                       after_rehit.payload_misses == before_rehit.payload_misses,
                   "pinned loaded rows 1..3 survived first cold miss");
            // Now issue cold 1-shot miss 11: sweeps hot rows 1..3 (ref 1->0) and evicts cold row 10 in slot 0!
            r.read(std::vector<RowRequest>{{0U, 11U}}, tmp);
            const auto before_check = r.stats();
            r.read(std::vector<RowRequest>{{0U, 1U}}, tmp);
            r.read(std::vector<RowRequest>{{0U, 2U}}, tmp);
            r.read(std::vector<RowRequest>{{0U, 3U}}, tmp);
            const auto after_check = r.stats();
            expect(after_check.payload_hits == before_check.payload_hits + 3U &&
                       after_check.payload_misses == before_check.payload_misses,
                   "re-hit pinned rows survived cold miss 11 (evicting cold row 10)");
            // Cold miss 12 again evicts cold row 11 in slot 0 while preserving hot rows 1, 2, 3!
            r.read(std::vector<RowRequest>{{0U, 12U}}, tmp);
            const auto before_check2 = r.stats();
            r.read(std::vector<RowRequest>{{0U, 1U}}, tmp);
            r.read(std::vector<RowRequest>{{0U, 2U}}, tmp);
            r.read(std::vector<RowRequest>{{0U, 3U}}, tmp);
            const auto after_check2 = r.stats();
            expect(after_check2.payload_hits == before_check2.payload_hits + 3U &&
                       after_check2.payload_misses == before_check2.payload_misses,
                   "re-hit pinned rows preserved while cold 1-shot misses churn");
        }
    }

    // -------------------------------------------------------------------------
    // 5. Bounded prefix load of oversized snapshot (both single-block 4096->512
    //    AND multi-block 17000->16500 partial-block CRC32C verification!).
    // -------------------------------------------------------------------------
    {
        constexpr std::uint32_t kRow = 98U;  // also tests odd non-8B-aligned payload width!
        constexpr std::uint64_t kRows = 17000U;
        std::vector<std::uint8_t> slab(static_cast<std::size_t>(kRows) * kRow);
        Lcg g{555123ULL};
        for (auto& b : slab) b = static_cast<std::uint8_t>(g.next());

        // Write a 17,000-entry snapshot directly using write_hot_snapshot (2 CRC blocks: 16,384 + 616).
        SnapshotGeometry geom{};
        geom.disk_row_bytes = 192U;
        geom.payload_row_bytes = kRow;
        geom.row_scale = RowScale::i8_bf16_per_row;
        geom.tables.push_back(SnapshotTableView{kRows, 0U});
        std::vector<SnapshotWinner> winners(kRows);
        for (std::uint64_t i = 0U; i < kRows; ++i) {
            const std::uint8_t heat = static_cast<std::uint8_t>(std::clamp<std::uint64_t>(255U - (i / 100U), 1U, 255U));
            winners[static_cast<std::size_t>(i)] =
                SnapshotWinner{pack_snapshot_key(heat, 0U, kRows - 1U - i), static_cast<std::uint32_t>(i),
                               static_cast<std::uint16_t>(heat * 2U + 1U)};
        }
        const auto big_snap = root / "multiblock_17000.ehs";
        const auto wr = write_hot_snapshot(big_snap, geom, winners, slab.data(), kRows);
        expect(wr.ok && wr.saved_entries == kRows, "17,000-entry multi-block 98 B snapshot written");

        // 5a. Prefix load of first 512 entries (mid-block 0 partial-block CRC32C!).
        {
            std::vector<std::uint8_t> out_slab(512U * kRow, 0U);
            std::vector<std::uint64_t> got_keys;
            struct Ctx {
                std::uint8_t* p;
                std::vector<std::uint64_t>* k;
            } ctx{out_slab.data(), &got_keys};
            auto prep = [](void* c, std::span<const std::uint64_t> ks) -> std::uint8_t* {
                auto* x = static_cast<Ctx*>(c);
                x->k->assign(ks.begin(), ks.end());
                return x->p;
            };
            const auto lr = read_hot_snapshot(big_snap, geom, 512ULL, 64ULL << 20U, prep, &ctx);
            expect(lr.ok && lr.file_entries == kRows && lr.loaded_entries == 512ULL &&
                       got_keys.size() == 512U &&
                       std::memcmp(out_slab.data(), slab.data(), 512U * kRow) == 0,
                   "bounded prefix load (cache_capacity=512) verified mid-block 0 CRC32C with exact bytes");
        }
        // 5b. Prefix load via max_bytes budget capping at 512 entries.
        {
            const std::uint64_t budget_512 = compute_snapshot_layout(1U, 512ULL, kRow).total_file_bytes;
            std::vector<std::uint8_t> out_slab(512U * kRow, 0U);
            auto prep = [](void* c, std::span<const std::uint64_t>) -> std::uint8_t* {
                return static_cast<std::uint8_t*>(c);
            };
            const auto lr = read_hot_snapshot(big_snap, geom, kRows, budget_512, prep, out_slab.data());
            expect(lr.ok && lr.loaded_entries == 512ULL &&
                       std::memcmp(out_slab.data(), slab.data(), 512U * kRow) == 0,
                   "bounded prefix load (max_bytes budget=512) loaded top 512 exact bytes");
        }
        // 5c. Prefix load of 16,500 entries (full block 0 + partial block 1 CRC32C!).
        {
            std::vector<std::uint8_t> out_slab(16500U * kRow, 0U);
            auto prep = [](void* c, std::span<const std::uint64_t>) -> std::uint8_t* {
                return static_cast<std::uint8_t*>(c);
            };
            const auto lr = read_hot_snapshot(big_snap, geom, 16500ULL, 64ULL << 20U, prep, out_slab.data());
            expect(lr.ok && lr.loaded_entries == 16500ULL &&
                       std::memcmp(out_slab.data(), slab.data(), 16500U * kRow) == 0,
                   "bounded prefix load across 16K block boundary (16500/17000) verified block 0 + partial block 1 CRC32C");
            // Corrupt a byte in the UNLOADED tail of block 1 (row 16900) and verify partial-block CRC catches it!
            auto bad_buf = read_all_bytes(big_snap);
            const auto lay = compute_snapshot_layout(1U, kRows, kRow);
            bad_buf[static_cast<std::size_t>(lay.payload_offset + 16900ULL * kRow + 5U)] ^= 0x01U;
            const auto bad_tail = root / "multiblock_bad_tail.ehs";
            write_blob(bad_tail, bad_buf);
            const auto lr_bad = read_hot_snapshot(bad_tail, geom, 16500ULL, 64ULL << 20U, prep, out_slab.data());
            expect(!lr_bad.ok, "partial-block CRC32C detects corruption in unloaded tail of final loaded block");
        }
    }

    // -------------------------------------------------------------------------
    // 6. Geometry/digest/key mismatch & 7. Corruption/truncation resilience.
    // -------------------------------------------------------------------------
    {
        constexpr std::uint32_t kRow = 192U;
        constexpr std::uint64_t kRows = 40U;
        std::vector<std::uint8_t> blob(kRows * kRow);
        for (std::size_t i = 0U; i < blob.size(); ++i) blob[i] = static_cast<std::uint8_t>((i * 29U + 5U) & 0xFFU);
        const auto bin = root / "corrupt.bin";
        write_blob(bin, blob);
        const std::vector<Table> tbls{{0U, kRows}};
        const std::array<std::uint8_t, 16> digest_a{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16};
        const std::array<std::uint8_t, 16> digest_b{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 99};
        const auto good_snap = root / "good_base.ehs";
        {
            ReaderOptions o;
            o.row_bytes = kRow;
            o.threads = 2U;
            o.direct_io = false;
            o.payload_cache_bytes = 64ULL << 10U;
            o.disk_row_scale = RowScale::bf16;
            o.snapshot = SnapshotOptions{.load_path = {}, .save_path = good_snap, .max_bytes = 1ULL << 20U,
                                         .model_digest = digest_a};
            RowReader r(bin, tbls, o);
            std::vector<RowRequest> reqs;
            for (std::uint64_t i = 0U; i < 12U; ++i) reqs.push_back({0U, i});
            std::vector<std::uint8_t> out(reqs.size() * kRow);
            r.read(reqs, out);
            r.read(reqs, out);
        }

        auto verify_ignored_and_serves_disk = [&](const fs::path& p, const std::vector<Table>& t,
                                                  std::optional<std::array<std::uint8_t, 16>> d, const char* label) {
            ReaderOptions o;
            o.row_bytes = kRow;
            o.threads = 2U;
            o.direct_io = false;
            o.payload_cache_bytes = 64ULL << 10U;
            o.disk_row_scale = RowScale::bf16;
            o.snapshot = SnapshotOptions{.load_path = p, .save_path = {}, .max_bytes = 1ULL << 20U, .model_digest = d};
            RowReader r(bin, t, o);
            const auto st0 = r.stats();
            std::vector<std::uint8_t> out(kRow);
            r.read(std::vector<RowRequest>{{0U, 0U}}, out);
            expect(st0.snapshot_loaded_entries == 0U && st0.cache_entries == 0U &&
                       std::memcmp(out.data(), blob.data(), kRow) == 0,
                   label);
        };

        // 6a. Geometry & digest mismatches.
        verify_ignored_and_serves_disk(good_snap, tbls, digest_b, "wrong model_digest gracefully ignored");
        verify_ignored_and_serves_disk(good_snap, std::vector<Table>{{0U, kRows - 1U}}, digest_a,
                                       "wrong table row count gracefully ignored");
        verify_ignored_and_serves_disk(good_snap, std::vector<Table>{{0U, 20U}, {20U * kRow, 20U}}, digest_a,
                                       "wrong table_count gracefully ignored");

        const auto good_bytes = read_all_bytes(good_snap);
        const auto lay = compute_snapshot_layout(1U, 12ULL, kRow);

        // 6b. Crafted valid-CRC file with out-of-range row_id.
        {
            auto crafted = good_bytes;
            const std::uint64_t bad_key = pack_snapshot_key(5U, 0U, kRows + 7U);
            std::memcpy(crafted.data() + static_cast<std::size_t>(lay.keys_offset), &bad_key, sizeof(bad_key));
            recompute_snapshot_crcs(crafted);
            const auto p = root / "bad_rowid.ehs";
            write_blob(p, crafted);
            verify_ignored_and_serves_disk(p, tbls, digest_a, "out-of-range row_id rejected cleanly");
        }
        // 6c. Crafted valid-CRC file with duplicate (table, row) key.
        {
            auto crafted = good_bytes;
            std::uint64_t k0 = 0U;
            std::memcpy(&k0, crafted.data() + static_cast<std::size_t>(lay.keys_offset), sizeof(k0));
            std::memcpy(crafted.data() + static_cast<std::size_t>(lay.keys_offset + 8ULL), &k0, sizeof(k0));
            recompute_snapshot_crcs(crafted);
            const auto p = root / "dup_key.ehs";
            write_blob(p, crafted);
            verify_ignored_and_serves_disk(p, tbls, digest_a, "duplicate (table, row) key rejected cleanly");
        }

        // 7. Bit flips, truncation, trailing garbage, and 0-byte file.
        struct CorruptCase {
            const char* name;
            std::vector<std::uint8_t> bytes;
        };
        std::vector<CorruptCase> cases;
        {
            auto b = good_bytes; b[10] ^= 0x01U;
            cases.push_back({"header bit flip detected", std::move(b)});
        }
        {
            auto b = good_bytes; b[static_cast<std::size_t>(lay.keys_offset + 3ULL)] ^= 0x80U;
            cases.push_back({"keys bit flip detected", std::move(b)});
        }
        {
            auto b = good_bytes; b[static_cast<std::size_t>(lay.payload_offset + 5U * kRow + 17U)] ^= 0x04U;
            cases.push_back({"payload middle bit flip detected", std::move(b)});
        }
        {
            auto b = good_bytes; b[b.size() - 6U] ^= 0x02U;
            cases.push_back({"trailer bit flip detected", std::move(b)});
        }
        {
            auto b = good_bytes; b.resize(b.size() - 8U);
            cases.push_back({"truncated snapshot (-8 B) detected", std::move(b)});
        }
        {
            auto b = good_bytes; b.insert(b.end(), 8U, 0xEEU);
            cases.push_back({"appended garbage (+8 B) detected", std::move(b)});
        }
        {
            cases.push_back({"0-byte empty file handled gracefully", {}});
        }
        for (std::size_t idx = 0U; idx < cases.size(); ++idx) {
            const auto p = root / ("corrupt_" + std::to_string(idx) + ".ehs");
            write_blob(p, cases[idx].bytes);
            verify_ignored_and_serves_disk(p, tbls, digest_a, cases[idx].name);
        }
    }

    // -------------------------------------------------------------------------
    // 8. Atomic overwrite, zero temp-file leak, non-existent dir no-throw, & dirty=0 no-op.
    // -------------------------------------------------------------------------
    {
        constexpr std::uint32_t kRow = 192U;
        std::vector<std::uint8_t> blob(32U * kRow);
        for (std::size_t i = 0U; i < blob.size(); ++i) blob[i] = static_cast<std::uint8_t>((i * 53U + 1U) & 0xFFU);
        const auto bin = root / "atomic.bin";
        write_blob(bin, blob);
        const std::vector<Table> tbls{{0U, 32U}};
        const auto snap = root / "atomic_replace.ehs";

        // Save v1 (rows 0..3), then overwrite with v2 (rows 4..11).
        {
            ReaderOptions o;
            o.row_bytes = kRow;
            o.threads = 2U;
            o.direct_io = false;
            o.payload_cache_bytes = 64ULL << 10U;
            o.disk_row_scale = RowScale::bf16;
            RowReader r(bin, tbls, o);
            std::vector<std::uint8_t> tmp(kRow);
            for (std::uint64_t row = 0U; row < 4U; ++row) {
                r.read(std::vector<RowRequest>{{0U, row}}, tmp);
                r.read(std::vector<RowRequest>{{0U, row}}, tmp);
            }
            expect(r.save_snapshot(snap).ok && r.stats().snapshot_saved_entries == 4U, "atomic save v1");
            for (std::uint64_t row = 4U; row < 12U; ++row) {
                r.read(std::vector<RowRequest>{{0U, row}}, tmp);
                r.read(std::vector<RowRequest>{{0U, row}}, tmp);
            }
            expect(r.save_snapshot(snap).ok && r.stats().snapshot_saved_entries == 12U, "atomic overwrite v2");
            expect(!has_tmp_leaks(root), "atomic overwrite leaves zero .tmp.* files");
        }

        // Dirty=0 no-op on destructor when load_path == save_path and committed_inserts == 0 && payload_misses == 0.
        {
            const auto old_time = fs::last_write_time(snap) - std::chrono::seconds(120);
            fs::last_write_time(snap, old_time);
            const auto mtime_before = fs::last_write_time(snap);
            {
                ReaderOptions o;
                o.row_bytes = kRow;
                o.threads = 2U;
                o.direct_io = false;
                o.payload_cache_bytes = 64ULL << 10U;
                o.disk_row_scale = RowScale::bf16;
                o.snapshot = SnapshotOptions{.load_path = snap, .save_path = snap, .max_bytes = 1ULL << 20U};
                RowReader r(bin, tbls, o);
                expect(r.stats().snapshot_loaded_entries == 12U, "dirty=0 test loaded 12 entries");
                std::vector<std::uint8_t> tmp(kRow);
                // Only cache hits (0 misses, 0 committed inserts).
                r.read(std::vector<RowRequest>{{0U, 0U}}, tmp);
                r.read(std::vector<RowRequest>{{0U, 5U}}, tmp);
                expect(r.stats().payload_misses == 0U && r.stats().committed_inserts == 0U, "dirty=0 hit-only session");
            }
            expect(fs::last_write_time(snap) == mtime_before,
                   "destructor skips redundant atomic rewrite when dirty=0 (same path, 0 misses/inserts)");

            // Now incur 1 new miss -> destructor MUST rewrite updated snapshot!
            {
                ReaderOptions o;
                o.row_bytes = kRow;
                o.threads = 2U;
                o.direct_io = false;
                o.payload_cache_bytes = 64ULL << 10U;
                o.disk_row_scale = RowScale::bf16;
                o.snapshot = SnapshotOptions{.load_path = snap, .save_path = snap, .max_bytes = 1ULL << 20U};
                RowReader r(bin, tbls, o);
                std::vector<std::uint8_t> tmp(kRow);
                r.read(std::vector<RowRequest>{{0U, 20U}}, tmp);
                r.read(std::vector<RowRequest>{{0U, 20U}}, tmp);
            }
            expect(fs::last_write_time(snap) != mtime_before,
                   "destructor rewrites snapshot when dirty (new miss/insert occurred)");
        }

        // Unwritable / non-existent parent directory: destructor logs without throwing and leaves zero tmp leaks.
        {
            const auto bad_dir = root / "nonexistent_subdir_xyz" / "snap.ehs";
            bool threw = false;
            try {
                ReaderOptions o;
                o.row_bytes = kRow;
                o.threads = 2U;
                o.direct_io = false;
                o.payload_cache_bytes = 64ULL << 10U;
                o.disk_row_scale = RowScale::bf16;
                o.snapshot = SnapshotOptions{.load_path = {}, .save_path = bad_dir, .max_bytes = 1ULL << 20U};
                RowReader r(bin, tbls, o);
                std::vector<std::uint8_t> tmp(kRow);
                r.read(std::vector<RowRequest>{{0U, 0U}}, tmp);
                r.read(std::vector<RowRequest>{{0U, 0U}}, tmp);
            } catch (...) {
                threw = true;
            }
            expect(!threw && !fs::exists(bad_dir) && !has_tmp_leaks(root),
                   "save to non-existent parent directory never throws and leaks zero temp files");
        }
    }

    // -------------------------------------------------------------------------
    // 9. strix::envcfg governance (STRIX_ENGRAM_SNAPSHOT, _LOAD, _SAVE, _MAX_MIB).
    // -------------------------------------------------------------------------
    {
        set_test_env("STRIX_ENGRAM_SNAPSHOT", nullptr);
        set_test_env("STRIX_ENGRAM_SNAPSHOT_LOAD", nullptr);
        set_test_env("STRIX_ENGRAM_SNAPSHOT_SAVE", nullptr);
        set_test_env("STRIX_ENGRAM_SNAPSHOT_MAX_MIB", nullptr);

        const auto def = resolve_snapshot_options();
        expect(def.load_path.empty() && def.save_path.empty() && def.max_bytes == (512ULL << 20U),
               "STRIX_ENGRAM_SNAPSHOT* defaults OFF with 512 MiB cap");

        const auto snap_env = root / "env_unified.ehs";
        const auto snap_env_str = snap_env.string();
        set_test_env("STRIX_ENGRAM_SNAPSHOT", snap_env_str.c_str());
        const auto uni = resolve_snapshot_options(128ULL << 20U);
        expect(uni.load_path == snap_env && uni.save_path == snap_env && uni.max_bytes == (128ULL << 20U),
               "STRIX_ENGRAM_SNAPSHOT sets both load/save and caps by cache budget");

        // Read-only warm start: SAVE=none disables disk writes while keeping LOAD.
        set_test_env("STRIX_ENGRAM_SNAPSHOT_SAVE", "none");
        const auto ro = resolve_snapshot_options();
        expect(ro.load_path == snap_env && ro.save_path.empty(),
               "STRIX_ENGRAM_SNAPSHOT_SAVE=none enables read-only warm load");

        // Cold start + save: LOAD=none forces cold start while saving to SAVE.
        set_test_env("STRIX_ENGRAM_SNAPSHOT_LOAD", "none");
        set_test_env("STRIX_ENGRAM_SNAPSHOT_SAVE", snap_env_str.c_str());
        const auto wo = resolve_snapshot_options();
        expect(wo.load_path.empty() && wo.save_path == snap_env,
               "STRIX_ENGRAM_SNAPSHOT_LOAD=none forces cold start with save enabled");

        // Kill-switch: MAX_MIB=0 disables both load and save.
        set_test_env("STRIX_ENGRAM_SNAPSHOT_LOAD", nullptr);
        set_test_env("STRIX_ENGRAM_SNAPSHOT_MAX_MIB", "0");
        const auto off = resolve_snapshot_options();
        expect(off.load_path.empty() && off.save_path.empty() && off.max_bytes == 0ULL,
               "STRIX_ENGRAM_SNAPSHOT_MAX_MIB=0 disables both load and save");

        // Invalid MAX_MIB throws std::invalid_argument.
        set_test_env("STRIX_ENGRAM_SNAPSHOT_MAX_MIB", "abc");
        expect(throws([] { (void)resolve_snapshot_options(); }),
               "invalid STRIX_ENGRAM_SNAPSHOT_MAX_MIB=abc throws std::invalid_argument");

        // Clean env for end-to-end env-driven RowReader test.
        set_test_env("STRIX_ENGRAM_SNAPSHOT", snap_env_str.c_str());
        set_test_env("STRIX_ENGRAM_SNAPSHOT_LOAD", nullptr);
        set_test_env("STRIX_ENGRAM_SNAPSHOT_SAVE", nullptr);
        set_test_env("STRIX_ENGRAM_SNAPSHOT_MAX_MIB", "64");

        std::vector<std::uint8_t> blob(16U * 192U, 0x3CU);
        const auto bin = root / "env_e2e.bin";
        write_blob(bin, blob);
        const std::vector<Table> tbls{{0U, 16U}};
        {
            ReaderOptions o;
            o.row_bytes = 192U;
            o.threads = 2U;
            o.direct_io = false;
            o.payload_cache_bytes = 64ULL << 10U;
            o.disk_row_scale = RowScale::bf16;
            RowReader r(bin, tbls, o);
            std::vector<std::uint8_t> tmp(192U);
            r.read(std::vector<RowRequest>{{0U, 2U}}, tmp);
            r.read(std::vector<RowRequest>{{0U, 2U}}, tmp);
        }
        expect(fs::exists(snap_env), "env-configured RowReader persisted snapshot on close");
        set_test_env("STRIX_ENGRAM_SNAPSHOT_SAVE", "none");
        {
            ReaderOptions o;
            o.row_bytes = 192U;
            o.threads = 2U;
            o.direct_io = false;
            o.payload_cache_bytes = 64ULL << 10U;
            o.disk_row_scale = RowScale::bf16;
            RowReader r(bin, tbls, o);
            expect(r.stats().snapshot_loaded_entries == 1U, "env-configured read-only RowReader preloaded snapshot");
        }
    }
}

void test_step_prefetch_async_exactness_and_safety() {
    using namespace strix::engram;
    // This test asserts strict uncached speculative-miss discard semantics (pre-K1 behavior).
    ScopedEnv spec_rejected_guard("STRIX_ENGRAM_CACHE_SPEC_REJECTED");
    set_test_env("STRIX_ENGRAM_CACHE_SPEC_REJECTED", "0");
    constexpr std::uint32_t kOrds = 4U;
    constexpr std::uint32_t kHeads = 16U;
    constexpr std::uint32_t kRowsPerShard = 128U;
    constexpr std::uint32_t kDiskRowBytes = 192U;

    // Create 4 distinct shard files matching Hy4.1-flash-INT4 layout (4 x 192 B BF16 shards).
    std::array<std::filesystem::path, kOrds> paths;
    std::array<std::vector<std::uint8_t>, kOrds> shard_bytes;
    Lcg g{424242};
    for (std::uint32_t o = 0; o < kOrds; ++o) {
        shard_bytes[o].resize(std::size_t{kRowsPerShard} * kDiskRowBytes);
        for (auto& b : shard_bytes[o]) b = static_cast<std::uint8_t>(g.next());
        const std::string name = "strix_engram_step_prefetch_shard_" + std::to_string(o) + ".bin";
        paths[o] = write_file(name.c_str(), shard_bytes[o]);
    }
    std::vector<Table> tables;
    for (std::uint32_t o = 0; o < kOrds; ++o) tables.push_back({0U, kRowsPerShard, paths[o]});

    auto make_reqs_for = [&](std::uint32_t ord, std::uint32_t row_seed) {
        std::vector<RowRequest> out;
        out.reserve(kHeads);
        for (std::uint32_t h = 0; h < kHeads; ++h)
            out.push_back({ord, (std::uint64_t{row_seed} * 17U + ord * 13U + h * 7U) % kRowsPerShard});
        return out;
    };

    // Test both 192 B BF16 (EXACT) and 98 B cache_i8_bf16 codecs.
    for (const bool use_i8 : {false, true}) {
        ReaderOptions ro;
        ro.row_bytes = kDiskRowBytes;
        ro.threads = 2U;
        ro.direct_io = false;
        ro.ring_io = false;
        ro.payload_cache_bytes = 1ULL << 20U;
        ro.cache_i8_bf16 = use_i8;
        RowReader sync_reader(tables, ro);
        RowReader async_reader(tables, ro);
        const std::size_t rb = async_reader.row_bytes();
        const std::size_t heads_bytes = std::size_t{kHeads} * rb;

        StepPrefetch prefetch;
        std::atomic<std::uint64_t> watermark{0U};
        std::vector<std::uint64_t> published;
        std::mutex pub_mu;
        auto publish = [&](std::uint64_t seq) {
            watermark.store(seq, std::memory_order_release);
            std::lock_guard<std::mutex> lk(pub_mu);
            published.push_back(seq);
        };

        // 1) R = 1 contiguous step layout (engram_stage [4][heads*rb]).
        {
            std::vector<std::uint8_t> sync_buf(std::size_t{kOrds} * heads_bytes, 0xCC);
            std::vector<std::uint8_t> async_buf(std::size_t{kOrds} * heads_bytes, 0xCC);
            StepPrefetch::StepPlan plan;
            plan.reader = &async_reader;
            plan.rows = 1U;
            plan.heads = kHeads;
            plan.raw_row_bytes = rb;
            plan.speculative = false;
            for (std::uint32_t o = 0; o < kOrds; ++o) {
                plan.ordinals.push_back({o, async_buf.data() + std::size_t{o} * heads_bytes, heads_bytes});
                const auto r = make_reqs_for(o, 1U);
                sync_reader.read(r, std::span<std::uint8_t>(sync_buf.data() + std::size_t{o} * heads_bytes, heads_bytes));
                auto& dst_req = (o == 0U) ? plan.stage1_requests : plan.stage2_requests;
                dst_req.insert(dst_req.end(), r.begin(), r.end());
            }
            published.clear();
            bool unwound = false;
            auto scope = prefetch.start(std::move(plan), publish, [&] { unwound = true; });
            expect(scope.active(), "R=1 async StepPrefetch scope active");
            const auto seq1 = scope.wait_seq(0U);
            const auto seq2 = scope.wait_seq(1U);
            expect(seq1 > 0U && seq2 == seq1 + 1U && scope.wait_seq(2U) == seq2 && scope.wait_seq(3U) == seq2,
                   "stage1 publishes ordinal 0 before stage2 publishes ordinals 1..3");
            scope.finish();
            expect(!unwound, "normal finish() does not invoke on_unwind");
            expect(watermark.load(std::memory_order_acquire) == seq2, "watermark reaches seq2 after finish");
            expect(published.size() == 2U && published[0] == seq1 && published[1] == seq2,
                   "watermarks published strictly monotonically (seq1 then seq2)");
            expect(sync_buf == async_buf, "R=1 async payloads are 100% bit-identical to sync");
        }

        // 2) R = 8 verify window contiguous layout (vr.engram_window_host [ord][max][heads*rb])
        //    + exact speculative commit gating across ALL 4 ordinals!
        {
            constexpr std::uint32_t kR = 8U;
            constexpr std::uint32_t kMaxR = 8U;
            // Use fresh reader without pre-cached rows so commit_speculative counts are deterministic.
            RowReader spec_sync(tables, ro);
            RowReader spec_async(tables, ro);
            std::vector<std::uint8_t> sync_buf(std::size_t{kOrds} * kMaxR * heads_bytes, 0xAA);
            std::vector<std::uint8_t> async_buf(std::size_t{kOrds} * kMaxR * heads_bytes, 0xAA);
            StepPrefetch::StepPlan plan;
            plan.reader = &spec_async;
            plan.rows = kR;
            plan.heads = kHeads;
            plan.raw_row_bytes = rb;
            plan.speculative = true;
            for (std::uint32_t o = 0; o < kOrds; ++o)
                plan.ordinals.push_back({o, async_buf.data() + std::size_t{o} * kMaxR * heads_bytes, heads_bytes});
            for (std::uint32_t o = 0; o < kOrds; ++o) {
                std::vector<RowRequest> ord_reqs;
                for (std::uint32_t r = 0; r < kR; ++r) {
                    const auto rr = make_reqs_for(o, 10U + r);
                    ord_reqs.insert(ord_reqs.end(), rr.begin(), rr.end());
                }
                spec_sync.read_speculative(
                    ord_reqs,
                    std::span<std::uint8_t>(sync_buf.data() + std::size_t{o} * kMaxR * heads_bytes, std::size_t{kR} * heads_bytes),
                    kHeads, 0U);
            }
            for (std::uint32_t r = 0; r < kR; ++r) {
                const auto r0 = make_reqs_for(0U, 10U + r);
                plan.stage1_requests.insert(plan.stage1_requests.end(), r0.begin(), r0.end());
                for (std::uint32_t o = 1U; o < kOrds; ++o) {
                    const auto ro_req = make_reqs_for(o, 10U + r);
                    plan.stage2_requests.insert(plan.stage2_requests.end(), ro_req.begin(), ro_req.end());
                }
            }
            auto scope = prefetch.start(std::move(plan), publish);
            scope.finish();
            expect(sync_buf == async_buf, "R=8 verify window async payloads are 100% bit-identical to sync");

            // Commit kept = 3 tokens: accepted rows [0..2] across all 4 ordinals admitted; [3..7] discarded!
            spec_sync.commit_speculative(3U);
            spec_async.commit_speculative(3U);
            expect(spec_async.stats().committed_inserts == spec_sync.stats().committed_inserts &&
                       spec_async.stats().discarded_spec_misses == spec_sync.stats().discarded_spec_misses &&
                       spec_async.stats().staged_spec_misses == 0U,
                   "R=8 batched multi-ordinal read_speculative attributes token_index identically to sync");
        }

        // 3) R = 4 strided layout (vr.engram_host) + masked pad row (row 1 = pad).
        //    Must stay batched (2 RowReader calls total: Stage 1 + Stage 2, not 2*active_rows serialized calls)
        //    and preserve exact token_index attribution across the pad gap!
        {
            constexpr std::uint32_t kR = 4U;
            const std::size_t row_stride = std::size_t{kOrds} * heads_bytes;
            RowReader mask_sync(tables, ro);
            RowReader mask_async(tables, ro);
            std::vector<std::uint8_t> sync_buf(std::size_t{kR} * row_stride, 0x55);
            std::vector<std::uint8_t> async_buf(std::size_t{kR} * row_stride, 0x55);
            const std::vector<std::uint8_t> active{1U, 0U, 1U, 1U};
            StepPrefetch::StepPlan plan;
            plan.reader = &mask_async;
            plan.rows = kR;
            plan.heads = kHeads;
            plan.raw_row_bytes = rb;
            plan.speculative = true;
            plan.has_inactive_row = true;
            plan.row_active = active;
            for (std::uint32_t o = 0; o < kOrds; ++o)
                plan.ordinals.push_back({o, async_buf.data() + std::size_t{o} * heads_bytes, row_stride});
            for (std::uint32_t r = 0; r < kR; ++r) {
                if (!active[r]) continue;
                for (std::uint32_t o = 0; o < kOrds; ++o) {
                    const auto rr = make_reqs_for(o, 30U + r);
                    mask_sync.read_speculative(
                        rr, std::span<std::uint8_t>(sync_buf.data() + std::size_t{r} * row_stride + std::size_t{o} * heads_bytes, heads_bytes),
                        kHeads, r);
                    auto& dst_req = (o == 0U) ? plan.stage1_requests : plan.stage2_requests;
                    dst_req.insert(dst_req.end(), rr.begin(), rr.end());
                }
            }
            const auto batches_before = mask_async.stats().batches;
            auto scope = prefetch.start(std::move(plan), publish);
            scope.finish();
            expect(mask_async.stats().batches - batches_before == 2U,
                   "masked pad-row StepPrefetch stays batched (2 RowReader calls total, not 2*R serialized)");
            expect(sync_buf == async_buf, "R=4 strided + masked pad row async payloads are 100% bit-identical to sync");
            // Verify pad row 1 remained untouched sentinel 0x55.
            bool pad_untouched = true;
            for (std::size_t b = 0; b < row_stride; ++b)
                pad_untouched = pad_untouched && (async_buf[row_stride + b] == 0x55U);
            expect(pad_untouched, "masked pad row staging bytes are untouched");
            mask_sync.commit_speculative(3U);
            mask_async.commit_speculative(3U);
            expect(mask_async.stats().committed_inserts == mask_sync.stats().committed_inserts &&
                       mask_async.stats().cache_entries == mask_sync.stats().cache_entries &&
                       mask_async.stats().discarded_spec_misses <= mask_sync.stats().discarded_spec_misses &&
                       mask_async.stats().staged_spec_misses == 0U,
                   "masked pad-row batched StepPrefetch attributes speculative token_index identically to sync");
        }

        // 4) Bonus-anchor early prefetch: hit (R=4, row_begin=1) & miss (zero cache pollution).
        if (!use_i8) {
            RowReader bonus_sync(tables, ro);
            RowReader bonus_async(tables, ro);
            constexpr std::uint32_t kR = 4U;
            std::vector<std::uint8_t> sync_buf(std::size_t{kOrds} * kR * heads_bytes, 0x00);
            std::vector<std::uint8_t> async_buf(std::size_t{kOrds} * kR * heads_bytes, 0x00);
            std::vector<StepPrefetch::OrdinalTarget> ords;
            for (std::uint32_t o = 0; o < kOrds; ++o)
                ords.push_back({o, async_buf.data() + std::size_t{o} * kR * heads_bytes, heads_bytes});

            StepPrefetch::BonusKey key{};
            key.position = 42U;
            key.ngram_len = 3U;
            key.tail = {101U, 202U, 303U};
            key.ord_begin = 0U;
            key.ord_count = kOrds;
            std::vector<RowRequest> bonus_reqs;
            for (std::uint32_t o = 0; o < kOrds; ++o) {
                const auto r0 = make_reqs_for(o, 50U);
                bonus_reqs.insert(bonus_reqs.end(), r0.begin(), r0.end());
            }
            prefetch.start_bonus(bonus_async, key, kHeads, rb, bonus_reqs);
            expect(prefetch.bonus_pending(), "bonus prefetch marked pending");

            // Mismatch key test first on a separate bonus: verify discard and zero cache inserts.
            StepPrefetch::BonusKey wrong_key = key;
            wrong_key.tail[2] = 999U;
            const auto stats_before_miss = bonus_async.stats();
            expect(!prefetch.consume_bonus(wrong_key, ords, heads_bytes, &bonus_async),
                   "mismatched bonus key returns false");
            expect(bonus_async.stats().staged_spec_misses == 0U &&
                       bonus_async.stats().committed_inserts == stats_before_miss.committed_inserts,
                   "mismatched bonus prefetch discards staged misses without polluting PayloadCache");

            // Carbon 3ea06a51 P3: consume_bonus() and cancel_bonus() must verify (reader == nullptr || reader == bonus_reader_)
            // so a different reader cannot match or discard the wrong bonus_reader_.
            {
                RowReader other_reader(tables, ro);
                std::vector<std::uint8_t> other_tmp(heads_bytes, 0U);
                other_reader.read_speculative(make_reqs_for(0U, 21U), other_tmp, kHeads, 0U);
                const auto other_staged_before = other_reader.stats().staged_spec_misses;
                expect(other_staged_before > 0U, "other_reader has independent staged speculative misses");

                expect(prefetch.start_bonus(bonus_async, key, kHeads, rb, bonus_reqs),
                       "start_bonus on bonus_async succeeds for reader-isolation test");
                expect(!prefetch.consume_bonus(key, ords, heads_bytes, &other_reader),
                       "consume_bonus with a different reader returns false");
                expect(prefetch.bonus_pending(),
                       "consume_bonus with a different reader leaves bonus_reader_ pending");
                expect(other_reader.stats().staged_spec_misses == other_staged_before,
                       "consume_bonus with a different reader does not discard other_reader");

                prefetch.cancel_bonus(&other_reader);
                expect(prefetch.bonus_pending(),
                       "cancel_bonus with a different reader does not cancel bonus_reader_");
                expect(other_reader.stats().staged_spec_misses == other_staged_before,
                       "cancel_bonus with a different reader does not discard other_reader");

                // Now matching reader still consumes cleanly.
                expect(prefetch.consume_bonus(key, ords, heads_bytes, &bonus_async),
                       "consume_bonus with matching bonus_reader_ still succeeds after wrong-reader calls");
                expect(other_reader.stats().staged_spec_misses == other_staged_before,
                       "matching consume_bonus leaves other_reader untouched");
                other_reader.discard_speculative();
                bonus_async.discard_speculative();
            }

            // Now real matching bonus prefetch + R=4 verify window with row_begin=1.
            prefetch.start_bonus(bonus_async, key, kHeads, rb, bonus_reqs);
            expect(prefetch.consume_bonus(key, ords, heads_bytes, &bonus_async), "matching bonus key hits");

            StepPrefetch::StepPlan plan;
            plan.reader = &bonus_async;
            plan.rows = kR;
            plan.heads = kHeads;
            plan.raw_row_bytes = rb;
            plan.speculative = true;
            plan.row_begin = 1U;
            plan.ordinals = ords;
            for (std::uint32_t o = 0; o < kOrds; ++o) {
                std::vector<RowRequest> ord_reqs;
                for (std::uint32_t r = 0; r < kR; ++r) {
                    const auto rr = make_reqs_for(o, 50U + r);
                    ord_reqs.insert(ord_reqs.end(), rr.begin(), rr.end());
                }
                bonus_sync.read_speculative(
                    ord_reqs,
                    std::span<std::uint8_t>(sync_buf.data() + std::size_t{o} * kR * heads_bytes, std::size_t{kR} * heads_bytes),
                    kHeads, 0U);
            }
            for (std::uint32_t r = 1U; r < kR; ++r) {
                const auto r0 = make_reqs_for(0U, 50U + r);
                plan.stage1_requests.insert(plan.stage1_requests.end(), r0.begin(), r0.end());
                for (std::uint32_t o = 1U; o < kOrds; ++o) {
                    const auto ro_req = make_reqs_for(o, 50U + r);
                    plan.stage2_requests.insert(plan.stage2_requests.end(), ro_req.begin(), ro_req.end());
                }
            }
            auto scope = prefetch.start(std::move(plan), publish);
            scope.finish();
            expect(sync_buf == async_buf, "bonus row-0 + async tail rows 1..3 are 100% bit-identical to sync");
            bonus_sync.commit_speculative(2U);
            bonus_async.commit_speculative(2U);
            expect(bonus_async.stats().committed_inserts == bonus_sync.stats().committed_inserts &&
                       bonus_async.stats().staged_spec_misses == 0U,
                   "bonus row-0 + async tail commit_speculative admits exact same rows as sync");
        }

        // 5) Exception safety: out-of-range row in Stage 1 AND Stage 2 must zero unwritten slices,
        //    ALWAYS publish final watermark (no GPU deadlock!), and rethrow on finish().
        if (!use_i8) {
            for (const bool fail_stage1 : {true, false}) {
                std::vector<std::uint8_t> buf(std::size_t{kOrds} * heads_bytes, 0xEE);
                StepPrefetch::StepPlan plan;
                plan.reader = &async_reader;
                plan.rows = 1U;
                plan.heads = kHeads;
                plan.raw_row_bytes = rb;
                for (std::uint32_t o = 0; o < kOrds; ++o) {
                    plan.ordinals.push_back({o, buf.data() + std::size_t{o} * heads_bytes, heads_bytes});
                    auto rr = make_reqs_for(o, 7U);
                    if (fail_stage1 && o == 0U) rr[3].row = kRowsPerShard + 99U;
                    if (!fail_stage1 && o == 2U) rr[5].row = kRowsPerShard + 99U;
                    auto& dst_req = (o == 0U) ? plan.stage1_requests : plan.stage2_requests;
                    dst_req.insert(dst_req.end(), rr.begin(), rr.end());
                }
                auto scope = prefetch.start(std::move(plan), publish);
                const auto final_seq = scope.wait_seq(3U);
                bool threw = false;
                try {
                    scope.finish();
                } catch (const std::out_of_range&) {
                    threw = true;
                }
                expect(threw, fail_stage1 ? "stage1 reader error rethrows on finish()" : "stage2 reader error rethrows on finish()");
                expect(watermark.load(std::memory_order_acquire) == final_seq,
                       "final watermark ALWAYS published on error so stream wait never deadlocks");
                const std::size_t zero_from = fail_stage1 ? 0U : heads_bytes;
                bool unwritten_zeroed = true;
                for (std::size_t b = zero_from; b < buf.size(); ++b)
                    unwritten_zeroed = unwritten_zeroed && (buf[b] == 0U);
                expect(unwritten_zeroed, "unwritten pinned slices are zeroed on reader error");
            }

            // 6) Cancel / exception unwind safety: throwing before finish() joins worker first,
            //    publishes final watermark, runs on_unwind, and leaves worker reusable.
            {
                std::vector<std::uint8_t> buf(std::size_t{kOrds} * heads_bytes, 0xCC);
                StepPrefetch::StepPlan plan;
                plan.reader = &async_reader;
                plan.rows = 1U;
                plan.heads = kHeads;
                plan.raw_row_bytes = rb;
                for (std::uint32_t o = 0; o < kOrds; ++o) {
                    plan.ordinals.push_back({o, buf.data() + std::size_t{o} * heads_bytes, heads_bytes});
                    const auto rr = make_reqs_for(o, 9U);
                    auto& dst_req = (o == 0U) ? plan.stage1_requests : plan.stage2_requests;
                    dst_req.insert(dst_req.end(), rr.begin(), rr.end());
                }
                std::uint64_t seq_at_unwind = 0U;
                std::uint64_t expected_final = 0U;
                bool unwind_ran = false;
                try {
                    auto scope = prefetch.start(std::move(plan), publish, [&] {
                        unwind_ran = true;
                        seq_at_unwind = watermark.load(std::memory_order_acquire);
                    });
                    expected_final = scope.wait_seq(3U);
                    throw std::runtime_error("simulated mid-layer exception");
                } catch (const std::runtime_error&) {}
                expect(unwind_ran && seq_at_unwind == expected_final,
                       "Scope unwind joins worker & publishes final watermark BEFORE on_unwind stream sync");
            }

            // 7) Clean teardown before RowReader / pinned host buffers are freed,
            //    plus stored bonus_reader_ discards staged speculative misses on stop() & start(),
            //    and start_bonus() refuses cleanly while a verify job is active (Opus #1).
            {
                auto local_reader = std::make_unique<RowReader>(tables, ro);
                auto local_buf = std::make_unique<std::vector<std::uint8_t>>(std::size_t{kOrds} * heads_bytes, 0U);
                StepPrefetch local_prefetch;
                StepPrefetch::BonusKey key{};
                key.position = 5U;
                key.ngram_len = 1U;
                key.tail = {77U};
                key.ord_begin = 0U;
                key.ord_count = kOrds;
                std::vector<RowRequest> breq;
                for (std::uint32_t o = 0; o < kOrds; ++o) {
                    const auto rr = make_reqs_for(o, 3U);
                    breq.insert(breq.end(), rr.begin(), rr.end());
                }
                expect(local_prefetch.start_bonus(*local_reader, key, kHeads, rb, breq),
                       "start_bonus succeeds when idle");
                expect(local_prefetch.worker_started(), "worker thread started lazily");
                // Wait for bonus read to finish staging misses, then stop() MUST discard them via bonus_reader_.
                for (int i = 0; i < 5000 && local_reader->stats().staged_spec_misses == 0U; ++i) {
                    std::this_thread::sleep_for(std::chrono::milliseconds(1));
                }
                expect(local_reader->stats().staged_spec_misses > 0U,
                       "bonus prefetch stages speculative misses before stop()");
                local_prefetch.stop();
                expect(!local_prefetch.worker_started() && !local_prefetch.bonus_pending(),
                       "stop() joins worker and clears pending bonus before buffers/reader are freed");
                expect(local_reader->stats().staged_spec_misses == 0U,
                       "stop() discards unverified bonus staged_misses_ via stored bonus_reader_");

                // Start bonus again, let it stage misses, then call start() without consume_bonus():
                // start() MUST discard the stale bonus staged_misses_ before running the new step.
                expect(local_prefetch.start_bonus(*local_reader, key, kHeads, rb, breq),
                       "start_bonus succeeds after restart");
                for (int i = 0; i < 5000 && local_reader->stats().staged_spec_misses == 0U; ++i) {
                    std::this_thread::sleep_for(std::chrono::milliseconds(1));
                }
                expect(local_reader->stats().staged_spec_misses > 0U,
                       "bonus prefetch stages speculative misses before start()");
                {
                    StepPrefetch::StepPlan plan;
                    plan.reader = local_reader.get();
                    plan.rows = 1U;
                    plan.heads = kHeads;
                    plan.raw_row_bytes = rb;
                    plan.speculative = true;
                    for (std::uint32_t o = 0; o < kOrds; ++o) {
                        plan.ordinals.push_back({o, local_buf->data() + std::size_t{o} * heads_bytes, heads_bytes});
                        const auto rr = make_reqs_for(o, 11U);
                        auto& dst_req = (o == 0U) ? plan.stage1_requests : plan.stage2_requests;
                        dst_req.insert(dst_req.end(), rr.begin(), rr.end());
                    }
                    const auto discarded_before = local_reader->stats().discarded_spec_misses;
                    auto scope = local_prefetch.start(std::move(plan), publish);
                    expect(local_reader->stats().discarded_spec_misses > discarded_before,
                           "start() discards unconsumed bonus staged_misses_ via stored bonus_reader_");
                    // Opus #1: start_bonus() MUST refuse cleanly while a verify job is active
                    // so it never cancels/orphans Stage 2 or hangs the stream watermark!
                    StepPrefetch::BonusKey key2 = key;
                    key2.position = 99U;
                    expect(!local_prefetch.start_bonus(*local_reader, key2, kHeads, rb, breq),
                           "start_bonus() refuses cleanly while a step/verify job is active");
                    expect(!local_prefetch.bonus_pending(),
                           "refused start_bonus() leaves bonus_pending false");
                    const auto expected_seq2 = scope.wait_seq(kOrds - 1U);
                    scope.finish();
                    expect(watermark.load(std::memory_order_acquire) == expected_seq2,
                           "active verify Stage 2 completes & publishes watermark after refused start_bonus()");
                    local_reader->discard_speculative();
                }
                local_prefetch.stop();
                local_buf.reset();
                local_reader.reset();
            }
        }
        prefetch.stop();
    }

    for (const auto& p : paths) std::filesystem::remove(p);
}

void test_step_prefetch_tp2_parity_shard() {
    using namespace strix::engram;
    // This test asserts strict uncached speculative-miss discard semantics (pre-K1 behavior).
    ScopedEnv spec_rejected_guard("STRIX_ENGRAM_CACHE_SPEC_REJECTED");
    set_test_env("STRIX_ENGRAM_CACHE_SPEC_REJECTED", "0");
    constexpr std::uint32_t kOrds = 4U;
    constexpr std::uint32_t kRowsPerTable = 64U;
    constexpr std::uint32_t kHeads = 4U;
    constexpr std::size_t rb = 192U;
    constexpr std::size_t kSlotBytes = std::size_t{kHeads} * rb;
    constexpr std::uint32_t kR = 4U;

    std::vector<std::filesystem::path> paths;
    std::vector<Table> tables;
    for (std::uint32_t o = 0; o < kOrds; ++o) {
        std::vector<std::uint8_t> data(std::size_t{kRowsPerTable} * rb);
        for (std::uint32_t r = 0; r < kRowsPerTable; ++r)
            for (std::size_t j = 0; j < rb; ++j)
                data[std::size_t{r} * rb + j] = static_cast<std::uint8_t>((o * 53U + r * 11U + j * 3U) & 0xFFU);
        const std::string name = "strix_engram_tp2_shard_t" + std::to_string(o) + ".bin";
        paths.push_back(write_file(name.c_str(), data));
        tables.push_back({0U, kRowsPerTable, paths.back()});
    }

    auto make_reqs_for = [&](std::uint32_t ord, std::uint32_t token_idx) {
        std::vector<RowRequest> out;
        out.reserve(kHeads);
        for (std::uint32_t h = 0; h < kHeads; ++h)
            out.push_back({ord, (std::uint64_t{token_idx} * 7U + ord * 5U + h * 3U) % kRowsPerTable});
        return out;
    };

    {
        ReaderOptions ro;
        ro.row_bytes = static_cast<std::uint32_t>(rb);
        ro.threads = 2U;
        ro.direct_io = false;
        ro.ring_io = false;
        ro.payload_cache_bytes = 1ULL << 20U;
        RowReader ref_reader(tables, ro);
        RowReader r0_reader(tables, ro);
        RowReader r1_reader(tables, ro);
        StepPrefetch p0, p1;

        // Reference unsharded read of all 4 ordinals across kR rows.
        std::array<std::vector<std::uint8_t>, kOrds> ref_ord;
        for (std::uint32_t o = 0; o < kOrds; ++o) {
            ref_ord[o].resize(std::size_t{kR} * kSlotBytes);
            std::vector<RowRequest> reqs;
            for (std::uint32_t r = 0; r < kR; ++r) {
                const auto rr = make_reqs_for(o, r + 1U);
                reqs.insert(reqs.end(), rr.begin(), rr.end());
            }
            ref_reader.read(reqs, ref_ord[o]);
        }

        // BonusKey ord_step isolation: sharded bonus key (ord_step=2) must NOT match unsharded key (ord_step=1).
        {
            StepPrefetch::BonusKey sharded_key{};
            sharded_key.position = 10U;
            sharded_key.ngram_len = 2U;
            sharded_key.tail[0] = 7U;
            sharded_key.tail[1] = 8U;
            sharded_key.ord_begin = 0U;
            sharded_key.ord_count = 2U;
            sharded_key.ord_step = 2U;
            std::vector<RowRequest> breq;
            for (std::uint32_t ord : {0U, 2U}) {
                const auto rr = make_reqs_for(ord, 1U);
                breq.insert(breq.end(), rr.begin(), rr.end());
            }
            p0.start_bonus(r0_reader, sharded_key, kHeads, rb, std::move(breq));
            StepPrefetch::BonusKey unsharded_key = sharded_key;
            unsharded_key.ord_step = 1U;
            std::vector<std::uint8_t> dummy(2U * kSlotBytes);
            std::array<StepPrefetch::OrdinalTarget, 2> targets{
                StepPrefetch::OrdinalTarget{0U, dummy.data(), kSlotBytes},
                StepPrefetch::OrdinalTarget{1U, dummy.data() + kSlotBytes, kSlotBytes}};
            expect(!p0.consume_bonus(unsharded_key, targets, kSlotBytes, &r0_reader),
                   "sharded BonusKey (ord_step=2) must not match unsharded BonusKey (ord_step=1)");
        }

        // Parity-sharded async prefetch: Rank 0 reads {0, 2}, Rank 1 reads {1, 3} -> 0.5x reads/node.
        std::array<std::vector<std::uint8_t>, kOrds> r0_buf, r1_buf;
        for (std::uint32_t o = 0; o < kOrds; ++o) {
            r0_buf[o].assign(std::size_t{kR} * kSlotBytes, 0U);
            r1_buf[o].assign(std::size_t{kR} * kSlotBytes, 0U);
        }
        auto run_rank = [&](RowReader& reader, StepPrefetch& pref, std::uint32_t rank,
                            std::array<std::vector<std::uint8_t>, kOrds>& bufs) {
            StepPrefetch::StepPlan plan;
            plan.reader = &reader;
            plan.rows = kR;
            plan.heads = kHeads;
            plan.raw_row_bytes = rb;
            plan.speculative = true;
            const std::uint32_t o0 = rank, o1 = rank + 2U;
            plan.ordinals.push_back({o0, bufs[o0].data(), kSlotBytes});
            plan.ordinals.push_back({o1, bufs[o1].data(), kSlotBytes});
            for (std::uint32_t r = 0; r < kR; ++r) {
                const auto r_s1 = make_reqs_for(o0, r + 1U);
                plan.stage1_requests.insert(plan.stage1_requests.end(), r_s1.begin(), r_s1.end());
                const auto r_s2 = make_reqs_for(o1, r + 1U);
                plan.stage2_requests.insert(plan.stage2_requests.end(), r_s2.begin(), r_s2.end());
            }
            auto scope = pref.start(std::move(plan), {});
            scope.finish();
        };
        const auto s0_before = r0_reader.stats().payload_misses;
        const auto s1_before = r1_reader.stats().payload_misses;
        run_rank(r0_reader, p0, 0U, r0_buf);
        run_rank(r1_reader, p1, 1U, r1_buf);
        const auto s0_misses = r0_reader.stats().payload_misses - s0_before;
        const auto s1_misses = r1_reader.stats().payload_misses - s1_before;
        expect(s0_misses == kR * kHeads * 2U && s1_misses == kR * kHeads * 2U,
               "each TP2 rank reads exactly 2 of 4 ordinals (0.5x per-node I/O)");
        // Simulated L0/L10 exchange: Rank 0 <-> Rank 1 for {0,1} and {2,3}.
        r0_buf[1] = r1_buf[1];
        r0_buf[3] = r1_buf[3];
        r1_buf[0] = r0_buf[0];
        r1_buf[2] = r0_buf[2];
        for (std::uint32_t o = 0; o < kOrds; ++o) {
            expect(r0_buf[o] == ref_ord[o] && r1_buf[o] == ref_ord[o],
                   "sharded StepPrefetch + exchange matches unsharded RowReader bitwise");
        }
        p0.stop();
        p1.stop();
    }

    for (const auto& p : paths) std::filesystem::remove(p);
}

#if defined(_WIN32)
void test_win_iocp_direct_row_fetch() {
    using strix::core::DirectRowFetcher;
    using strix::core::RowFetch;
    using strix::core::RowFetchStats;

    // Two non-4K-multiple files (~2.4 MiB each, 600 full 4 KiB pages + 777-byte partial EOF page).
    constexpr std::size_t kPages = 600U;
    constexpr std::size_t kTailBytes = 777U;
    constexpr std::size_t kFileBytes = kPages * DirectRowFetcher::page + kTailBytes;
    std::array<std::vector<std::uint8_t>, 2> blobs;
    std::array<std::filesystem::path, 2> paths;
    Lcg g{20261225ULL};
    for (std::size_t f = 0U; f < 2U; ++f) {
        blobs[f].resize(kFileBytes);
        for (auto& b : blobs[f]) b = static_cast<std::uint8_t>(g.next());
        const std::string name = "strix_win_iocp_fetch_" + std::to_string(f) + ".bin";
        paths[f] = write_file(name.c_str(), blobs[f]);
    }

    auto open_win_fd = [](const std::filesystem::path& p, bool overlapped, bool no_buffering) -> int {
        const DWORD flags = FILE_ATTRIBUTE_NORMAL | FILE_FLAG_RANDOM_ACCESS |
                            (overlapped ? FILE_FLAG_OVERLAPPED : 0U) |
                            (no_buffering ? FILE_FLAG_NO_BUFFERING : 0U);
        const HANDLE h = ::CreateFileW(p.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, flags, nullptr);
        if (h == INVALID_HANDLE_VALUE) return -1;
        const int fd = ::_open_osfhandle(reinterpret_cast<intptr_t>(h), _O_RDONLY | _O_BINARY);
        if (fd < 0) ::CloseHandle(h);
        return fd;
    };

    const int fd0 = open_win_fd(paths[0], true, true);
    const int fd1 = open_win_fd(paths[1], true, true);
    const int fd0_single = open_win_fd(paths[0], true, true);
    const int sync_direct_fd = open_win_fd(paths[0], false, true);
    const int sync_buf_fd = open_win_fd(paths[0], false, false);
    expect(fd0 >= 0 && fd1 >= 0 && fd0_single >= 0 && sync_direct_fd >= 0 && sync_buf_fd >= 0,
           "Win IOCP test files opened");

    {
        // 1. Non-overlapped handle rejection on single-FD make() and prepare_fd().
        expect(DirectRowFetcher::make(sync_direct_fd, 64U) == nullptr,
               "Win IOCP single-FD make rejects non-overlapped FILE_FLAG_NO_BUFFERING handle");
        expect(DirectRowFetcher::make(sync_buf_fd, 64U) == nullptr,
               "Win IOCP single-FD make rejects non-overlapped buffered handle");

        // 2. Multi-FD IOCP fetcher: LBA coalescing, cross-FD isolation, and EOF partial page.
        auto multi = DirectRowFetcher::make(256U);
        expect(multi != nullptr && multi->usable() && multi->capacity() == 256U, "Win IOCP multi-FD QD=256 setup");
        expect(multi->prepare_fd(fd0) && multi->prepare_fd(fd1), "Win IOCP prepare_fd succeeds for overlapped handles");
        expect(multi->prepare_fd(fd0), "Win IOCP prepare_fd is idempotent on already-bound fd");
        expect(!multi->prepare_fd(sync_direct_fd) && !multi->prepare_fd(sync_buf_fd),
               "Win IOCP prepare_fd rejects non-overlapped handles");

        constexpr std::uint32_t kRowBytes = 264U;
        const std::uint64_t eof_row_off = kFileBytes - kRowBytes;
        // Deliberately unsorted across fd0 and fd1:
        // - fd0 page 1+2 (4096..12288): 4 rows coalesced into ONE 8 KiB read (1 read, 3 shared)
        // - fd1 page 1 (4096..8192): identical offset on fd1 -> separate 4 KiB read (no cross-FD merge)
        // - fd0 EOF partial page: 1 read covering [eof_row_off, kFileBytes)
        const std::array<RowFetch, 6> coal_rows{{
            {8192U + 128U, kRowBytes, fd0},
            {4096U + 10U, kRowBytes, fd1},
            {eof_row_off, kRowBytes, fd0},
            {4096U + 3900U, kRowBytes, fd0},  // crosses 4 KiB boundary into page 2
            {4096U + 500U, kRowBytes, fd0},
            {4096U + 10U, kRowBytes, fd0},
        }};
        std::array<bool, 6> coal_seen{};
        bool coal_parity = true;
        RowFetchStats coal_stats{};
        multi->fetch(coal_rows, [&](std::uint32_t i, const std::uint8_t* p) {
            expect(i < coal_rows.size() && !coal_seen[i], "Win IOCP coalesced row index unique");
            coal_seen[i] = true;
            const auto& blob = (coal_rows[i].fd == fd0) ? blobs[0] : blobs[1];
            coal_parity = coal_parity && (std::memcmp(p, blob.data() + coal_rows[i].offset, coal_rows[i].bytes) == 0);
        }, &coal_stats);
        for (bool ok : coal_seen) expect(ok, "Win IOCP coalesced row delivered");
        expect(coal_parity, "Win IOCP coalesced + cross-FD + EOF partial page exact byte parity");
        expect(coal_stats.reads == 3U && coal_stats.shared == 3U && coal_stats.rows == 6U &&
                   coal_stats.read_bytes == 16384U,
               "Win IOCP LBA coalescing stats (1x8KiB + 2x4KiB = 3 reads, 3 shared)");

        // 3. QD > 16 (512 disjoint pages across both FDs, scrambled offsets) on QD=256 and QD=64 recycling.
        constexpr std::size_t kWideCount = 512U;
        std::vector<RowFetch> wide_rows;
        wide_rows.reserve(kWideCount);
        for (std::size_t i = 0U; i < kWideCount; ++i) {
            // Bijective permutation of page indices so every page is distinct & out-of-order before LBA sort.
            const std::size_t page_idx = (i * 197U + 53U) % kPages;
            const int rfd = (i % 2U == 0U) ? fd0 : fd1;
            const std::uint64_t off = std::uint64_t{page_idx} * DirectRowFetcher::page + ((i * 31U) % 3000U);
            wide_rows.push_back(RowFetch{off, 192U, rfd});
        }
        std::vector<std::uint8_t> wide_seen(kWideCount, 0U);
        bool wide_parity = true;
        RowFetchStats wide_stats{};
        multi->fetch(wide_rows, [&](std::uint32_t i, const std::uint8_t* p) {
            if (i < kWideCount) {
                ++wide_seen[i];
                const auto& blob = (wide_rows[i].fd == fd0) ? blobs[0] : blobs[1];
                wide_parity = wide_parity && (std::memcmp(p, blob.data() + wide_rows[i].offset, wide_rows[i].bytes) == 0);
            }
        }, &wide_stats);
        bool all_once = true;
        for (auto c : wide_seen) all_once = all_once && (c == 1U);
        expect(all_once && wide_parity && wide_stats.rows == kWideCount && wide_stats.reads > 16U,
               "Win IOCP QD=256 wide 512-row fetch exact byte parity and unique delivery");

        // Already-bound handle cannot bind to a second IOCP -> make() must return nullptr cleanly.
        expect(DirectRowFetcher::make(fd0, 64U) == nullptr,
               "Win IOCP single-FD make returns nullptr when handle is already bound to another IOCP");

        // Single-FD QD=64 slot recycling (> 64 disjoint reads across 300 pages, non-contiguous offsets).
        auto single64 = DirectRowFetcher::make(fd0_single, 64U);
        expect(single64 != nullptr && single64->usable() && single64->capacity() == 64U,
               "Win IOCP single-FD QD=64 setup");
        std::vector<RowFetch> recycle_rows;
        recycle_rows.reserve(300U);
        for (std::size_t i = 0U; i < 300U; ++i) {
            const std::size_t p_idx = (i * 29U + 7U) % 300U;
            // Stride by 2 pages so adjacent pages never touch -> strictly 300 distinct 4 KiB reads!
            recycle_rows.push_back(RowFetch{std::uint64_t{p_idx} * 2U * DirectRowFetcher::page + 64U, 192U, -1});
        }
        std::vector<std::uint8_t> rec_seen(300U, 0U);
        bool rec_parity = true;
        RowFetchStats rec_stats{};
        single64->fetch(recycle_rows, [&](std::uint32_t i, const std::uint8_t* p) {
            if (i < 300U) {
                ++rec_seen[i];
                rec_parity = rec_parity &&
                             (std::memcmp(p, blobs[0].data() + recycle_rows[i].offset, recycle_rows[i].bytes) == 0);
            }
        }, &rec_stats);
        bool rec_once = true;
        for (auto c : rec_seen) rec_once = rec_once && (c == 1U);
        expect(rec_once && rec_parity && rec_stats.reads == 300U && rec_stats.shared == 0U &&
                   rec_stats.read_bytes == 300ULL * DirectRowFetcher::page,
               "Win IOCP QD=64 recycling 300 disjoint pages exact parity & read count");

        // 4. fetch_staged: ascending stage callbacks (including empty stages) + callback/sink exception draining.
        const std::array<std::size_t, 5> stage_ends{0U, 128U, 128U, 320U, kWideCount};
        std::vector<std::uint8_t> staged_delivered(kWideCount, 0U);
        std::vector<std::size_t> stage_order;
        bool staged_parity = true;
        bool stage_complete_before_cb = true;
        multi->fetch_staged(
            wide_rows, stage_ends,
            [&](std::uint32_t i, const std::uint8_t* p) {
                staged_delivered[i] = 1U;
                const auto& blob = (wide_rows[i].fd == fd0) ? blobs[0] : blobs[1];
                staged_parity = staged_parity && (std::memcmp(p, blob.data() + wide_rows[i].offset, wide_rows[i].bytes) == 0);
            },
            [&](std::size_t s) {
                const std::size_t lo = s ? stage_ends[s - 1U] : 0U;
                for (std::size_t k = lo; k < stage_ends[s]; ++k)
                    stage_complete_before_cb = stage_complete_before_cb && (staged_delivered[k] == 1U);
                stage_order.push_back(s);
            });
        expect(staged_parity && stage_complete_before_cb &&
                   stage_order == std::vector<std::size_t>({0U, 1U, 2U, 3U, 4U}),
               "Win IOCP fetch_staged delivers all stage rows before ascending stage_done callbacks");

        // Sink exception while >100 reads are in flight drains cleanly and leaves fetcher reusable.
        unsigned calls_before_throw = 0U;
        bool sink_caught = false;
        try {
            multi->fetch(wide_rows, [&](std::uint32_t, const std::uint8_t*) {
                ++calls_before_throw;
                if (calls_before_throw == 5U) throw 4242;
            });
        } catch (int v) {
            sink_caught = (v == 4242);
        }
        expect(sink_caught && calls_before_throw == 5U && multi->usable(),
               "Win IOCP sink exception drains in-flight reads, suppresses further delivery, stays usable");

        // Stage callback exception stops later stages, drains cleanly, and leaves fetcher reusable.
        stage_order.clear();
        bool stage_caught = false;
        try {
            multi->fetch_staged(
                wide_rows, stage_ends, [](std::uint32_t, const std::uint8_t*) {},
                [&](std::size_t s) {
                    stage_order.push_back(s);
                    if (s == 1U) throw 9191;
                });
        } catch (int v) {
            stage_caught = (v == 9191);
        }
        expect(stage_caught && stage_order == std::vector<std::size_t>({0U, 1U}) && multi->usable(),
               "Win IOCP stage callback exception drains cleanly and stays usable");

        // 5. Safe synchronous fallback when a multi-FD caller passes a non-overlapped fd,
        //    followed by continued IOCP reuse on overlapped fd0.
        const std::array<RowFetch, 3> fallback_rows{{
            {4096U + 16U, 192U, sync_direct_fd},
            {12288U + 32U, 192U, sync_buf_fd},
            {20480U + 64U, 192U, fd0},
        }};
        std::array<bool, 3> fb_seen{};
        bool fb_parity = true;
        multi->fetch(fallback_rows, [&](std::uint32_t i, const std::uint8_t* p) {
            fb_seen[i] = true;
            fb_parity = fb_parity &&
                        (std::memcmp(p, blobs[0].data() + fallback_rows[i].offset, fallback_rows[i].bytes) == 0);
        });
        expect(fb_seen[0] && fb_seen[1] && fb_seen[2] && fb_parity && multi->usable(),
               "Win IOCP multi-FD safely falls back for non-overlapped handles alongside IOCP handles");
    }
    // Fetchers destroyed above; close CRT fds now (clean IOCP + handle teardown).
    if (fd0 >= 0) ::_close(fd0);
    if (fd1 >= 0) ::_close(fd1);
    if (fd0_single >= 0) ::_close(fd0_single);
    if (sync_direct_fd >= 0) ::_close(sync_direct_fd);
    if (sync_buf_fd >= 0) ::_close(sync_buf_fd);

    // 6. End-to-end RowReader on Windows with direct_io + ring_io (QD=256) vs plain buffered RowReader.
    {
        const std::vector<strix::engram::Table> tables{
            {128U, (kFileBytes - 128U) / 192U, paths[0]},
            {64U, (kFileBytes - 64U) / 192U, paths[1]},
        };
        strix::engram::ReaderOptions ring_opt;
        ring_opt.row_bytes = 192U;
        ring_opt.threads = 16U;
        ring_opt.direct_io = true;
        ring_opt.ring_io = true;
        ring_opt.ring_depth = 256U;
        strix::engram::RowReader ring_reader(tables, ring_opt);
        expect(ring_reader.direct_io() && ring_reader.ring_io() && ring_reader.worker_threads() == 0U,
               "Win RowReader activates IOCP QD=256 ring with zero idle fallback workers");

        strix::engram::ReaderOptions plain_opt = ring_opt;
        plain_opt.direct_io = false;
        plain_opt.ring_io = false;
        strix::engram::RowReader plain_reader(tables, plain_opt);

        std::vector<strix::engram::RowRequest> reqs;
        reqs.reserve(400U);
        for (std::size_t i = 0U; i < 398U; ++i) {
            const std::uint32_t t = static_cast<std::uint32_t>(i % 2U);
            const std::uint64_t r = (i * 53U + 17U) % tables[t].rows;
            reqs.push_back({t, r});
        }
        // Include final row of each table (exercising partial EOF page in RowReader).
        reqs.push_back({0U, tables[0].rows - 1U});
        reqs.push_back({1U, tables[1].rows - 1U});

        std::vector<std::uint8_t> ring_out(reqs.size() * 192U, 0xCC);
        std::vector<std::uint8_t> plain_out(reqs.size() * 192U, 0xAA);
        ring_reader.read(reqs, ring_out);
        plain_reader.read(reqs, plain_out);
        expect(ring_out == plain_out && ring_reader.worker_threads() == 0U,
               "Win RowReader IOCP QD=256 matches plain buffered RowReader bit-for-bit");

        // 7. Cached Windows IOCP RowReader (fetch_staged miss path: raw BF16 & i8_bf16, normal & speculative).
        for (const bool use_i8 : {false, true}) {
            strix::engram::ReaderOptions cached_ring = ring_opt;
            cached_ring.payload_cache_bytes = 4ULL << 20U;
            cached_ring.cache_i8_bf16 = use_i8;
            strix::engram::ReaderOptions cached_plain = cached_ring;
            cached_plain.direct_io = false;
            cached_plain.ring_io = false;
            strix::engram::RowReader cr(tables, cached_ring);
            strix::engram::RowReader cp(tables, cached_plain);
            const std::size_t out_rb = cr.row_bytes();
            std::vector<std::uint8_t> cr_out(reqs.size() * out_rb, 0x11);
            std::vector<std::uint8_t> cp_out(reqs.size() * out_rb, 0x22);
            cr.read(reqs, cr_out);
            cp.read(reqs, cp_out);
            expect(cr_out == cp_out && cr.stats().committed_inserts == cp.stats().committed_inserts &&
                       cr.stats().cache_entries == cp.stats().cache_entries,
                   "Win IOCP fetch_staged cached miss path matches plain RowReader bit-for-bit");
            // Second read hits 100% from PayloadCache.
            std::vector<std::uint8_t> cr_hit(reqs.size() * out_rb, 0x33);
            const auto misses_before = cr.stats().payload_misses;
            cr.read(reqs, cr_hit);
            expect(cr_hit == cr_out && cr.stats().payload_misses == misses_before,
                   "Win IOCP fetch_staged populates PayloadCache for subsequent 100% cache hits");

            // Speculative fetch_staged with indexed token_indices (non-contiguous lanes {0, 2, 3, 5}).
            strix::engram::RowReader csr(tables, cached_ring);
            strix::engram::RowReader csp(tables, cached_plain);
            const std::vector<strix::engram::RowRequest> spec_reqs(reqs.begin(), reqs.begin() + 16U);
            const std::array<std::uint32_t, 4> tok_idx{0U, 2U, 3U, 5U};
            std::vector<std::uint8_t> csr_out(spec_reqs.size() * out_rb, 0x44);
            std::vector<std::uint8_t> csp_out(spec_reqs.size() * out_rb, 0x55);
            csr.read_speculative(spec_reqs, csr_out, 4U, tok_idx);
            csp.read_speculative(spec_reqs, csp_out, 4U, tok_idx);
            expect(csr_out == csp_out && csr.stats().staged_spec_misses == csp.stats().staged_spec_misses,
                   "Win IOCP fetch_staged speculative indexed read matches plain RowReader");
            csr.commit_speculative(3U);
            csp.commit_speculative(3U);
            expect(csr.stats().committed_inserts == csp.stats().committed_inserts &&
                       csr.stats().discarded_spec_misses == csp.stats().discarded_spec_misses &&
                       csr.stats().staged_spec_misses == 0U,
                   "Win IOCP fetch_staged speculative commit matches plain RowReader");
        }
    }

    // Successful removal on Windows verifies zero leaked file handles remain open.
    std::error_code ec0, ec1;
    const bool rm0 = std::filesystem::remove(paths[0], ec0);
    const bool rm1 = std::filesystem::remove(paths[1], ec1);
    expect(rm0 && rm1 && !ec0 && !ec1, "Win IOCP clean handle teardown allows temp file deletion");
}
#endif

void test_async_prefetcher_runtime_wiring() {
    using namespace strix::engram;
    constexpr std::uint32_t kShards = 4U;
    constexpr std::uint32_t kRows = 64U;
    constexpr std::uint32_t kRowBytes = 192U;
    constexpr std::uint32_t kHeads = 8U;
    constexpr std::size_t kLayerBytes = std::size_t{kHeads} * kRowBytes;

    std::array<std::filesystem::path, kShards> paths;
    std::vector<Table> tables;
    Lcg g{4242};
    for (std::uint32_t s = 0U; s < kShards; ++s) {
        std::vector<std::uint8_t> blob(4096U + std::size_t{kRows} * kRowBytes, 0U);
        for (auto& b : blob) b = static_cast<std::uint8_t>(g.next());
        const std::string name = "strix_engram_async_wire_" + std::to_string(s) + ".bin";
        paths[s] = write_file(name.c_str(), blob);
        tables.push_back({128U, kRows, paths[s]});
    }

    auto make_reqs = [&](std::uint32_t table, std::uint32_t seed) {
        std::vector<RowRequest> out;
        out.reserve(kHeads);
        for (std::uint32_t h = 0U; h < kHeads; ++h) {
            out.push_back({table, (std::uint64_t{seed} * 13U + h * 7U + table * 5U) % kRows});
        }
        return out;
    };

    // 1. RowReader built-in AsyncPrefetcher: lazy start, multi-layer FIFO lookahead, per-layer wait,
    //    speculative commit gating, cache-warming lookahead, IdleGuard unwind, and error propagation.
    {
        ReaderOptions ro;
        ro.row_bytes = kRowBytes;
        ro.threads = 2U;
        ro.direct_io = false;
        ro.ring_io = false;
        ro.payload_cache_bytes = 1ULL << 20U;
        RowReader sync_reader(tables, ro);
        RowReader async_reader(tables, ro);

        expect(async_reader.async_prefetch_active(), "RowReader async prefetcher enabled by default");
        expect(!async_reader.prefetch_stats().started, "RowReader async prefetcher thread starts lazily");

        const std::array<std::uint32_t, kShards> layers{1U, 11U, 21U, 31U};
        std::array<std::vector<std::uint8_t>, kShards> sync_bufs;
        std::array<std::vector<std::uint8_t>, kShards> async_bufs;
        for (std::uint32_t i = 0U; i < kShards; ++i) {
            sync_bufs[i].assign(kLayerBytes, 0xCC);
            async_bufs[i].assign(kLayerBytes, 0xCC);
            auto reqs = make_reqs(i, 3U);
            sync_reader.read(reqs, sync_bufs[i]);
            const auto ticket = async_reader.prefetch_async(
                PrefetchKey{.layer = layers[i], .pos0 = 0U, .rows = 1U, .speculative = false, .tag = i + 1U},
                std::move(reqs), async_bufs[i]);
            expect(ticket > 0ULL, "RowReader::prefetch_async returns non-zero ticket when active");
        }
        for (std::uint32_t i = 0U; i < kShards; ++i) {
            async_reader.wait_prefetch_layer(layers[i]);
            expect(async_reader.is_prefetch_layer_ready(layers[i]), "layer ready after wait_prefetch_layer");
            expect(async_bufs[i] == sync_bufs[i], "RowReader::prefetch_async bytes match synchronous read");
        }
        const auto pst = async_reader.prefetch_stats();
        expect(pst.started && pst.submitted == kShards && pst.completed == kShards && pst.failed == 0ULL,
               "RowReader prefetch_stats tracks submitted and completed lookahead layers");

        // Speculative prefetch + commit_speculative parity on fresh readers.
        {
            RowReader spec_sync(tables, ro);
            RowReader spec_async(tables, ro);
            std::vector<RowRequest> reqs_tok0 = make_reqs(0U, 21U);
            std::vector<RowRequest> reqs_tok1 = make_reqs(0U, 22U);
            std::vector<RowRequest> reqs_both = reqs_tok0;
            reqs_both.insert(reqs_both.end(), reqs_tok1.begin(), reqs_tok1.end());
            std::vector<std::uint8_t> s_out(2U * kLayerBytes, 0U);
            std::vector<std::uint8_t> a_out(2U * kLayerBytes, 0U);
            spec_sync.read_speculative(reqs_both, s_out, kHeads, 0U);
            (void)spec_async.prefetch_async(
                PrefetchKey{.layer = 1U, .pos0 = 0U, .rows = 2U, .speculative = true, .tag = 77U},
                reqs_both, a_out, kHeads, 0U);
            spec_async.wait_prefetch_layer(1U);
            expect(a_out == s_out, "speculative RowReader::prefetch_async matches read_speculative");
            spec_sync.commit_speculative(1U);
            spec_async.commit_speculative(1U);
            expect(spec_async.stats().committed_inserts == spec_sync.stats().committed_inserts &&
                       spec_async.stats().discarded_spec_misses == spec_sync.stats().discarded_spec_misses,
                   "speculative prefetch_async preserves commit_speculative cache gating");
        }

        // Background cache-warming lookahead (try_prefetch_cache) warms PayloadCache for subsequent read().
        {
            RowReader warm_reader(tables, ro);
            const auto reqs = make_reqs(2U, 41U);
            const auto ticket = warm_reader.try_prefetch_cache(
                PrefetchKey{.layer = 21U, .pos0 = 41U, .rows = 1U, .speculative = false, .tag = 9U}, reqs);
            expect(ticket.has_value() && *ticket > 0ULL, "try_prefetch_cache enqueues background cache warm");
            warm_reader.wait_prefetch_layer(21U);
            const auto before = warm_reader.stats();
            std::vector<std::uint8_t> out(kLayerBytes, 0U);
            warm_reader.read(reqs, out);
            const auto after = warm_reader.stats();
            expect(after.payload_misses == before.payload_misses &&
                       after.payload_hits >= before.payload_hits + reqs.size() - after.batch_duplicates,
                   "try_prefetch_cache warms PayloadCache so subsequent read() hits RAM with zero misses");
            expect(throws([&] {
                (void)warm_reader.try_prefetch_cache(
                    PrefetchKey{.layer = 21U, .pos0 = 41U, .rows = 1U, .speculative = true}, reqs);
            }), "try_prefetch_cache rejects speculative keys");
        }

        // IdleGuard cancellation on unwind + error propagation + recovery.
        {
            bool caught = false;
            try {
                std::vector<std::uint8_t> tmp(kLayerBytes, 0U);
                auto guard = async_reader.prefetch_idle_guard(/*cancel_pending=*/true);
                (void)async_reader.prefetch_async(
                    PrefetchKey{.layer = 11U, .pos0 = 5U, .rows = 1U, .speculative = true},
                    make_reqs(1U, 5U), tmp);
                throw std::runtime_error("simulated rollback");
            } catch (const std::runtime_error&) {
                caught = true;
            }
            expect(caught && async_reader.is_prefetch_layer_ready(11U),
                   "prefetch_idle_guard drains/cancels on rollback unwind before local buffer dies");

            // Bad row error propagates cleanly to wait_prefetch_layer and reader remains reusable.
            std::vector<RowRequest> bad = make_reqs(0U, 1U);
            bad[2].row = kRows + 10U;
            std::vector<std::uint8_t> err_buf(kLayerBytes, 0U);
            (void)async_reader.prefetch_async(
                PrefetchKey{.layer = 1U, .pos0 = 9U, .rows = 1U, .speculative = false}, bad, err_buf);
            bool threw_oob = false;
            try {
                async_reader.wait_prefetch_layer(1U);
            } catch (const std::out_of_range&) {
                threw_oob = true;
            }
            expect(threw_oob && async_reader.prefetch_stats().failed == 1ULL,
                   "RowReader::wait_prefetch_layer rethrows out-of-range reader error");

            std::vector<std::uint8_t> ok_buf(kLayerBytes, 0U);
            std::vector<std::uint8_t> ok_ref(kLayerBytes, 0U);
            const auto ok_reqs = make_reqs(0U, 12U);
            sync_reader.read(ok_reqs, ok_ref);
            (void)async_reader.prefetch_async(
                PrefetchKey{.layer = 1U, .pos0 = 12U, .rows = 1U, .speculative = false}, ok_reqs, ok_buf);
            async_reader.wait_prefetch_idle();
            expect(ok_buf == ok_ref, "RowReader AsyncPrefetcher remains healthy after error");
        }

        // Disabled mode via ReaderOptions::async_prefetch = false falls back synchronously with 0 worker threads.
        {
            ReaderOptions ro_off = ro;
            ro_off.async_prefetch = false;
            RowReader off_reader(tables, ro_off);
            expect(!off_reader.async_prefetch_active(), "async_prefetch=false disables RowReader AsyncPrefetcher");
            std::vector<std::uint8_t> out(kLayerBytes, 0U);
            std::vector<std::uint8_t> ref(kLayerBytes, 0U);
            const auto reqs = make_reqs(3U, 8U);
            sync_reader.read(reqs, ref);
            const auto ticket = off_reader.prefetch_async(
                PrefetchKey{.layer = 31U, .pos0 = 8U, .rows = 1U}, reqs, out);
            expect(ticket == 0ULL && out == ref && !off_reader.prefetch_stats().started,
                   "disabled RowReader::prefetch_async runs synchronously inline without spawning a thread");
            expect(!off_reader.try_prefetch_cache(PrefetchKey{.layer = 31U}, reqs).has_value(),
                   "disabled RowReader::try_prefetch_cache is a no-op");
        }

        // STRIX_ENGRAM_ASYNC_PREFETCH env toggle via strix::envcfg (0 disables, 1 enables, invalid throws).
        {
            ScopedEnv guard_env("STRIX_ENGRAM_ASYNC_PREFETCH");
            set_test_env("STRIX_ENGRAM_ASYNC_PREFETCH", "0");
            expect(!async_prefetch_enabled(), "STRIX_ENGRAM_ASYNC_PREFETCH=0 disables async_prefetch_enabled()");
            RowReader env_off_reader(tables, ro);
            expect(!env_off_reader.async_prefetch_active(),
                   "STRIX_ENGRAM_ASYNC_PREFETCH=0 disables RowReader built-in AsyncPrefetcher");
            set_test_env("STRIX_ENGRAM_ASYNC_PREFETCH", "1");
            expect(async_prefetch_enabled(), "STRIX_ENGRAM_ASYNC_PREFETCH=1 enables async_prefetch_enabled()");
            set_test_env("STRIX_ENGRAM_ASYNC_PREFETCH", "maybe");
            expect(throws([&] { (void)async_prefetch_enabled(); }),
                   "STRIX_ENGRAM_ASYNC_PREFETCH rejects invalid boolean values via strix::envcfg");
        }
    }

    // 2. StepPrefetch & ReadAhead AsyncPrefetcher telemetry + per-ordinal wait verification.
    {
        ReaderOptions ro;
        ro.row_bytes = kRowBytes;
        ro.threads = 2U;
        ro.direct_io = false;
        ro.ring_io = false;
        RowReader reader(tables, ro);

        // ReadAhead lazy start, real .layer key propagation, slab reuse & custom pinned allocator,
        // and cancel(true) on destruction.
        {
            ReadAhead ahead(reader);
            expect(!ahead.prefetcher_stats().started, "ReadAhead AsyncPrefetcher starts worker lazily");
            const auto t0 = ahead.submit(make_reqs(0U, 2U), 1U);
            const auto b0 = ahead.wait(t0);
            expect(b0.size() == kLayerBytes, "ReadAhead explicit layer 1 returns expected size");
            ahead.release(t0);
            const auto t1 = ahead.submit(make_reqs(1U, 3U), 11U);
            const auto b1 = ahead.wait(t1);
            expect(b1.size() == kLayerBytes, "ReadAhead explicit layer 11 returns expected size");
            ahead.release(t1);
            const auto t2 = ahead.submit(make_reqs(2U, 4U), 21U);
            const auto b2 = ahead.wait(t2);
            expect(b2.size() == kLayerBytes && ahead.is_layer_ready(21U) && ahead.is_layer_ready(11U),
                   "ReadAhead supports explicit .layer keys");
            ahead.release(t2);
            const auto st = ahead.prefetcher_stats();
            const auto rst = ahead.stats();
            expect(st.started && st.submitted == 3ULL && st.completed == 3ULL,
                   "ReadAhead delegates FIFO block reads to shared AsyncPrefetcher");
            expect(rst.slab_allocs == 1ULL && rst.slab_reuses == 2ULL,
                   "ReadAhead reuses pre-allocated slab across sequential equal-sized layers without realloc");
            // Verify custom pinned SlabAllocator hook: exact alloc/reuse/free balance & zero leaks.
            std::size_t custom_allocs = 0U, custom_frees = 0U;
            std::vector<std::uint8_t> sync0(kLayerBytes, 0U);
            reader.read(make_reqs(0U, 2U), sync0);
            {
                ReadAhead::SlabAllocator pinned_alloc;
                pinned_alloc.allocate = [&](std::size_t n) -> void* {
                    ++custom_allocs;
                    return ::operator new(n);
                };
                pinned_alloc.deallocate = [&](void* p, std::size_t) {
                    ++custom_frees;
                    ::operator delete(p);
                };
                ReadAhead pinned_ahead(reader, std::move(pinned_alloc));
                const std::uint32_t layers_arr[] = {1U, 11U, 21U, 31U};
                for (int round = 0; round < 2; ++round) {
                    WindowReadAhead win(pinned_ahead, layers_arr, 0U, 40U, /*stagger=*/true);
                    for (std::size_t ord = 0U; ord < 4U; ++ord) {
                        win.submit_next([&](std::size_t o) { return make_reqs(static_cast<std::uint32_t>(o), 2U); });
                        const auto got = win.wait(ord);
                        if (ord == 0U) expect(std::ranges::equal(got, sync0), "Pinned ReadAhead bytes match sync");
                    }
                }
                const auto pst = pinned_ahead.stats();
                expect(pst.slab_allocs == 4ULL && pst.slab_reuses == 4ULL && pst.slab_pinned == 4ULL,
                       "WindowReadAhead reuses pinned slabs across windows with zero extra allocations");
            }
            expect(custom_allocs == 4U && custom_frees == 4U,
                   "ReadAhead custom pinned allocator frees every slab cleanly on destruction");
        }

        // StepPrefetch per-ordinal wait + AsyncPrefetcher stats (2 FIFO stages per multi-ordinal step).
        {
            StepPrefetch sp;
            std::vector<std::uint8_t> buf(std::size_t{kShards} * kLayerBytes, 0U);
            StepPrefetch::StepPlan plan;
            plan.reader = &reader;
            plan.rows = 1U;
            plan.heads = kHeads;
            plan.raw_row_bytes = kRowBytes;
            for (std::uint32_t o = 0U; o < kShards; ++o) {
                plan.ordinals.push_back({o, buf.data() + std::size_t{o} * kLayerBytes, kLayerBytes});
                const auto r = make_reqs(o, 15U);
                auto& dst = (o == 0U) ? plan.stage1_requests : plan.stage2_requests;
                dst.insert(dst.end(), r.begin(), r.end());
            }
            std::atomic<std::uint64_t> wm{0U};
            auto scope = sp.start(std::move(plan), [&](std::uint64_t s) { wm.store(s, std::memory_order_release); });
            expect(scope.wait_for_ordinal(0U) == AsyncPrefetcher::WaitStatus::completed,
                   "StepPrefetch::Scope::wait_for_ordinal(0) returns WaitStatus::completed");
            expect(scope.is_ordinal_ready(0U), "StepPrefetch::Scope::wait_for_ordinal(0) completes Stage 1");
            expect(scope.wait_for_ordinal(3U) == AsyncPrefetcher::WaitStatus::completed,
                   "StepPrefetch::Scope::wait_for_ordinal(3) returns WaitStatus::completed");
            expect(scope.is_ordinal_ready(3U), "StepPrefetch::Scope::wait_for_ordinal(3) completes Stage 2");
            scope.finish();
            const auto st = sp.prefetcher_stats();
            expect(st.started && st.submitted == 2ULL && st.completed == 2ULL && st.failed == 0ULL,
                   "StepPrefetch executes Stage 1 & Stage 2 on shared AsyncPrefetcher");
        }
    }

    for (const auto& p : paths) std::filesystem::remove(p);
}

void test_read_ahead_ready_signal_and_wait_stats() {
    using namespace strix::engram;
    constexpr std::uint32_t kRowBytes = 192U;
    constexpr std::uint64_t kRows0 = 512U;
    constexpr std::uint64_t kRows1 = 512U;
    std::vector<std::uint8_t> bytes(4096U + (kRows0 + kRows1) * kRowBytes + 33U);
    Lcg g{20261226ULL};
    for (auto& b : bytes) b = static_cast<std::uint8_t>(g.next());
    const auto path = write_file("strix_engram_ready_signal.bin", bytes);
    const std::vector<Table> tables{{128U, kRows0}, {128U + kRows0 * kRowBytes, kRows1}};

    {
    ReaderOptions ro;
    ro.row_bytes = kRowBytes;
    ro.threads = 2U;
    ro.direct_io = false;
    ro.ring_io = false;
    RowReader reader(path, tables, ro);

    auto make_reqs = [&](std::uint32_t table, std::size_t count, std::uint64_t seed) {
        std::vector<RowRequest> out;
        out.reserve(count);
        for (std::size_t i = 0U; i < count; ++i) {
            out.push_back({table, (seed * 17U + i * 13U) % (table == 0U ? kRows0 : kRows1)});
        }
        return out;
    };

    // 1. ReadySignal strict FIFO firing order (including empty block in middle), zero-copy buffer(ticket),
    //    shared monotonic host_flag, and ReadAhead-level default SlabReadyCallback.
    {
        std::size_t custom_allocs = 0U, custom_frees = 0U;
        ReadAhead::SlabAllocator alloc;
        alloc.allocate = [&](std::size_t n) -> void* {
            ++custom_allocs;
            void* p = ::operator new(n);
            std::memset(p, 0xA5, n);  // poison newly allocated slabs to verify zeroing on error later
            return p;
        };
        alloc.deallocate = [&](void* p, std::size_t) {
            ++custom_frees;
            ::operator delete(p);
        };

        std::mutex cb_mu;
        std::vector<std::uint64_t> default_order;
        std::vector<std::uint64_t> per_block_order;
        std::vector<std::uint64_t> observed_flags;
        std::uint64_t host_flag = 0ULL;

        std::vector<std::vector<RowRequest>> blocks(5U);
        blocks[0] = make_reqs(0U, 24U, 1U);
        blocks[1] = make_reqs(1U, 16U, 2U);
        blocks[2] = {};  // empty block between non-empty blocks must still fire in strict FIFO order
        blocks[3] = make_reqs(0U, 32U, 3U);
        blocks[4] = make_reqs(1U, 20U, 4U);

        std::vector<std::vector<std::uint8_t>> refs(blocks.size());
        for (std::size_t i = 0U; i < blocks.size(); ++i) {
            refs[i].resize(blocks[i].size() * kRowBytes);
            if (!blocks[i].empty()) reader.read(blocks[i], refs[i]);
        }

        {
            ReadAhead ahead(reader, std::move(alloc), [&](const SlabReadyInfo& info) {
                std::lock_guard<std::mutex> lk(cb_mu);
                default_order.push_back(info.ticket);
            });

            std::vector<std::uint64_t> tickets;
            std::vector<const std::uint8_t*> pre_ptrs;
            bool cb_bytes_match = true;
            for (std::size_t i = 0U; i < blocks.size(); ++i) {
                const std::uint32_t layer = static_cast<std::uint32_t>(1U + i * 10U);
                ReadySignal sig;
                sig.flag = &host_flag;
                sig.value = 0ULL;  // auto monotonic ticket + 1
                sig.on_ready = [&, i](const SlabReadyInfo& info) {
                    const std::uint64_t fl =
                        std::atomic_ref<std::uint64_t>(host_flag).load(std::memory_order_acquire);
                    bool match = info.ok && !info.error && (info.signal_value == info.ticket + 1ULL) &&
                                 (info.bytes.size() == refs[i].size()) &&
                                 (refs[i].empty() || std::memcmp(info.bytes.data(), refs[i].data(), refs[i].size()) == 0);
                    std::lock_guard<std::mutex> lk(cb_mu);
                    per_block_order.push_back(info.ticket);
                    observed_flags.push_back(fl);
                    cb_bytes_match = cb_bytes_match && match;
                };
                const auto t = ahead.submit(blocks[i], layer, std::move(sig));
                tickets.push_back(t);
                const auto buf = ahead.buffer(t);  // non-blocking zero-copy slab view
                expect(buf.size() == refs[i].size(), "ReadAhead::buffer returns pre-allocated slab size before wait()");
                expect(ahead.ready_value(t) == t + 1ULL, "ReadAhead::ready_value defaults to monotonic ticket + 1");
                pre_ptrs.push_back(buf.data());
            }

            // Wait in reverse order; verify buffer(ticket) pointer identity & exact bytes.
            for (std::size_t idx = blocks.size(); idx-- > 0U;) {
                const auto got = ahead.wait(tickets[idx]);
                expect(got.data() == pre_ptrs[idx] && got.size() == refs[idx].size() &&
                           (refs[idx].empty() || std::memcmp(got.data(), refs[idx].data(), refs[idx].size()) == 0),
                       "ReadAhead zero-copy buffer(ticket) matches wait(ticket) pointer and bytes");
                ahead.release(tickets[idx]);
            }

            const std::vector<std::uint64_t> expected_order{0ULL, 1ULL, 2ULL, 3ULL, 4ULL};
            const std::vector<std::uint64_t> expected_flags{1ULL, 2ULL, 3ULL, 4ULL, 5ULL};
            expect(per_block_order == expected_order, "ReadySignal per-block callbacks fire in strict submission order");
            expect(default_order == expected_order, "ReadAhead default SlabReadyCallback fires in strict submission order");
            expect(observed_flags == expected_flags, "ReadySignal::flag advances monotonically in submission order");
            expect(cb_bytes_match, "ReadySignal callback sees completed slab bytes before wait()");
            expect(std::atomic_ref<std::uint64_t>(host_flag).load(std::memory_order_acquire) == 5ULL,
                   "ReadySignal::flag reaches final watermark");
            const auto st = ahead.stats();
            expect(st.blocks == 4ULL && st.ready_signals == 5ULL && st.wait_calls == 5ULL,
                   "ReadAheadStats tracks non-empty blocks, ready_signals (incl. empty), and wait_calls");

            // WindowReadAhead non-blocking buffer/ticket/ready_value + ReadySignal + window_stats.
            std::uint64_t win_flag = 0ULL;
            const std::uint32_t layers[] = {1U, 11U, 21U};
            {
                WindowReadAhead win(ahead, layers, 0U, 30U, /*stagger=*/false);
                std::uint64_t seq = 100ULL;
                while (win.pending()) {
                    win.submit_next(
                        [&](std::size_t ord) { return blocks[ord == 2U ? 3U : ord]; },
                        ReadySignal::host_flag(&win_flag, seq));
                    seq += 10ULL;
                }
                const auto b0 = win.buffer(0U);
                const auto b1 = win.buffer(1U);
                const auto b2 = win.buffer(2U);
                expect(win.ready_value(0U) == 100ULL && win.ready_value(1U) == 110ULL && win.ready_value(2U) == 120ULL,
                       "WindowReadAhead exposes explicit ReadySignal values before wait");
                expect(win.wait(0U).data() == b0.data() && win.wait(1U).data() == b1.data() &&
                           win.wait(2U).data() == b2.data(),
                       "WindowReadAhead non-blocking buffer() matches wait() slab pointers");
                expect(std::atomic_ref<std::uint64_t>(win_flag).load(std::memory_order_acquire) == 120ULL,
                       "WindowReadAhead ReadySignal::flag reaches final explicit value");
                const auto ws = win.window_stats();
                expect(ws.blocks == 3ULL && ws.ready_signals == 3ULL && ws.wait_calls == 3ULL &&
                           win.wait_seconds() >= 0.0,
                       "WindowReadAhead::window_stats and wait_seconds report window-scoped delta");
            }
        }
        expect(custom_allocs > 0U && custom_allocs == custom_frees,
               "ReadAhead custom allocator frees every slab cleanly on teardown");
    }

    // 2. Exception safety: NO stuck waiting flag on read failure, throwing callback, or teardown cancellation.
    {
        std::size_t err_allocs = 0U, err_frees = 0U;
        ReadAhead::SlabAllocator poison_alloc;
        poison_alloc.allocate = [&](std::size_t n) -> void* {
            ++err_allocs;
            void* p = ::operator new(n);
            std::memset(p, 0xCC, n);
            return p;
        };
        poison_alloc.deallocate = [&](void* p, std::size_t) {
            ++err_frees;
            ::operator delete(p);
        };

        std::uint64_t fail_flag = 0ULL;
        struct Record {
            std::uint64_t ticket = 0ULL;
            bool ok = false;
            bool has_error = false;
            bool all_zero = false;
            std::uint64_t flag_seen = 0ULL;
        };
        std::mutex rec_mu;
        std::vector<Record> records;

        {
            ReadAhead ahead(reader, std::move(poison_alloc));
            auto good0 = make_reqs(0U, 12U, 7U);
            auto bad1 = make_reqs(1U, 12U, 8U);
            bad1[5].row = kRows1 + 99U;  // triggers std::out_of_range inside RowReader::read
            auto good2 = make_reqs(0U, 12U, 9U);

            std::vector<std::uint8_t> ref0(good0.size() * kRowBytes), ref2(good2.size() * kRowBytes);
            reader.read(good0, ref0);
            reader.read(good2, ref2);

            auto make_sig = [&]() {
                ReadySignal s;
                s.flag = &fail_flag;
                s.on_ready = [&](const SlabReadyInfo& info) {
                    bool z = true;
                    for (std::uint8_t byte : info.bytes) {
                        if (byte != 0U) {
                            z = false;
                            break;
                        }
                    }
                    const std::uint64_t seen =
                        std::atomic_ref<std::uint64_t>(fail_flag).load(std::memory_order_acquire);
                    std::lock_guard<std::mutex> lk(rec_mu);
                    records.push_back(Record{info.ticket, info.ok, static_cast<bool>(info.error), z, seen});
                };
                return s;
            };

            const auto t0 = ahead.submit(good0, 1U, make_sig());
            const auto t1 = ahead.submit(bad1, 11U, make_sig());
            const auto t2 = ahead.submit(good2, 21U, make_sig());
            const auto bad_buf = ahead.buffer(t1);  // pre-acquired slab pointer (simulating GPU DMA target)

            const auto out0 = ahead.wait(t0);
            expect(std::ranges::equal(out0, ref0), "block before failing block reads exact bytes");
            const auto before_fail_wait = ahead.stats();
            expect(throws([&] { (void)ahead.wait(t1); }), "wait() rethrows read failure even with ReadySignal");
            expect(ahead.stats().wait_calls == before_fail_wait.wait_calls + 1ULL,
                   "wait() accounts wait_calls even when rethrowing read failure");
            const auto out2 = ahead.wait(t2);
            expect(std::ranges::equal(out2, ref2), "block after failing block still reads exact bytes");

            expect(std::atomic_ref<std::uint64_t>(fail_flag).load(std::memory_order_acquire) == 3ULL,
                   "ReadySignal::flag advances past failing block (never stuck)");
            expect(records.size() == 3U && records[0].ticket == 0ULL && records[0].ok && !records[0].has_error &&
                       records[1].ticket == 1ULL && !records[1].ok && records[1].has_error && records[1].all_zero &&
                       records[1].flag_seen == 2ULL && records[2].ticket == 2ULL && records[2].ok &&
                       records[2].flag_seen == 3ULL,
                   "failing block zeroes pre-allocated slab and still publishes ReadySignal in FIFO order");
            bool bad_buf_zeroed = !bad_buf.empty();
            for (std::uint8_t byte : bad_buf) bad_buf_zeroed = bad_buf_zeroed && (byte == 0U);
            expect(bad_buf_zeroed, "pre-acquired slab remains valid and zeroed until release(ticket)");
            ahead.release(t0);
            ahead.release(t1);
            ahead.release(t2);

            // Throwing ReadySignal callback must not crash worker or stall subsequent blocks.
            std::uint64_t cb_throw_flag = 0ULL;
            ReadySignal throwing_sig;
            throwing_sig.flag = &cb_throw_flag;
            throwing_sig.value = 10ULL;
            throwing_sig.on_ready = [](const SlabReadyInfo&) { throw std::runtime_error("callback boom"); };
            const auto tt0 = ahead.submit(good0, 1U, std::move(throwing_sig));
            const auto tt1 = ahead.submit(good2, 11U, ReadySignal::host_flag(&cb_throw_flag, 20ULL));
            expect(std::ranges::equal(ahead.wait(tt0), ref0) && std::ranges::equal(ahead.wait(tt1), ref2),
                   "throwing SlabReadyCallback is swallowed cleanly and subsequent blocks succeed");
            expect(std::atomic_ref<std::uint64_t>(cb_throw_flag).load(std::memory_order_acquire) == 20ULL,
                   "flag advances cleanly across throwing SlabReadyCallback");
            ahead.release(tt0);
            ahead.release(tt1);

            // Teardown cancellation safety: queued unstarted blocks must still publish ReadySignal on ~ReadAhead().
            std::uint64_t cancel_flag = 0ULL;
            std::mutex gate_mu;
            std::condition_variable gate_cv;
            bool entered_block0 = false;
            bool release_block0 = false;
            {
                ReadAhead cancel_ahead(reader);
                ReadySignal blocker;
                blocker.flag = &cancel_flag;
                blocker.value = 1ULL;
                blocker.on_ready = [&](const SlabReadyInfo&) {
                    std::unique_lock<std::mutex> lk(gate_mu);
                    entered_block0 = true;
                    gate_cv.notify_all();
                    gate_cv.wait_for(lk, std::chrono::milliseconds(500), [&] { return release_block0; });
                };
                (void)cancel_ahead.submit(good0, 1U, std::move(blocker));
                (void)cancel_ahead.submit(good2, 11U, ReadySignal::host_flag(&cancel_flag, 2ULL));
                (void)cancel_ahead.submit(good0, 21U, ReadySignal::host_flag(&cancel_flag, 3ULL));
                {
                    std::unique_lock<std::mutex> lk(gate_mu);
                    gate_cv.wait_for(lk, std::chrono::milliseconds(500), [&] { return entered_block0; });
                    release_block0 = true;
                    gate_cv.notify_all();
                }
                // Destroy cancel_ahead immediately without wait(): queued blocks 1/2 may be cancelled by ~ReadAhead.
            }
            expect(std::atomic_ref<std::uint64_t>(cancel_flag).load(std::memory_order_acquire) == 3ULL,
                   "~ReadAhead() publishes ReadySignal for cancelled queued blocks (zero stuck flags)");
        }
        expect(err_allocs > 0U && err_allocs == err_frees,
               "ReadAhead custom allocator has zero leaks across read errors and cancellations");
    }

    // 3. ReadAheadStats::wait_seconds accounting (hidden vs exposed cold wait) and reporting helpers.
    {
        ReadAhead ahead(reader);
        const auto reqs = make_reqs(0U, 24U, 31U);

        // 3a. Hidden read: wait on a subsequent FIFO ticket t2 so t1 is guaranteed done BEFORE wait(t1).
        {
            const auto t1 = ahead.submit(reqs, 1U);
            const auto t2 = ahead.submit(reqs, 11U);
            (void)ahead.wait(t2);
            const auto before = ahead.stats();
            (void)ahead.wait(t1);
            const auto delta = ahead.stats_since(before);
            expect(delta.wait_calls == 1ULL && delta.wait_blocked == 0ULL &&
                       ahead.stats().hidden_seconds() >= 0.0,
                   "ReadAheadStats records non-blocking wait_calls=1, wait_blocked=0 when read is already hidden");
            ahead.release(t1);
            ahead.release(t2);
        }

        // 3b. Exposed cold wait: hold the single FIFO worker for ~25 ms on block A so wait(B) blocks deterministically.
        {
            const auto before = ahead.stats();
            const auto t_hold = ahead.submit(reqs, 1U, ReadySignal::callback([](const SlabReadyInfo&) {
                std::this_thread::sleep_for(std::chrono::milliseconds(25));
            }));
            const auto t_wait = ahead.submit(reqs, 11U);
            (void)ahead.wait(t_wait);
            const auto delta = ahead.stats_since(before);
            expect(delta.wait_seconds >= 0.015 && delta.wait_ms() >= 15.0 && delta.wait_blocked >= 1ULL &&
                       delta.wait_calls == 1ULL && ahead.wait_seconds() >= delta.wait_seconds,
                   "ReadAheadStats::wait_seconds accurately exposes blocked cold wait time");
            const std::string report = delta.format_report();
            expect(report.find("engram_read_ahead") != std::string::npos &&
                       report.find("wait_ms=") != std::string::npos &&
                       report.find("read_ms=") != std::string::npos &&
                       report.find("wait_blocked=1") != std::string::npos &&
                       !ahead.format_wait_report().empty(),
                   "ReadAheadStats::format_report exposes cold wait_ms and overlap counters");
            ahead.release(t_hold);
            ahead.release(t_wait);
        }
    }
    }

    std::filesystem::remove(path);
}

void test_adaptive_direct_io_policy() {
    using namespace strix::engram;

    // 1. Pure policy classifier matrix (should_use_buffered_read).
    {
        AdaptiveDirectPolicy fixed_pol{};
        expect(fixed_pol.mode == DirectIoMode::fixed, "AdaptiveDirectPolicy defaults to DirectIoMode::fixed");
        expect(!should_use_buffered_read(fixed_pol, {8192U, 512U, 192U}),
               "DirectIoMode::fixed never switches to buffered read (preserves exact existing behavior)");

        AdaptiveDirectPolicy adapt{};
        adapt.mode = DirectIoMode::adaptive;
        adapt.min_unique_misses = 256U;
        adapt.min_misses_per_page = 1.25;
        adapt.cold_sweep_misses = 4096U;

        expect(!should_use_buffered_read(adapt, {16U, 16U, 192U}),
               "adaptive policy keeps small sparse decode batch on O_DIRECT");
        expect(!should_use_buffered_read(adapt, {512U, 512U, 192U}),
               "adaptive policy keeps medium sparse batch (1.0 miss/page < 1.25) on O_DIRECT");
        expect(should_use_buffered_read(adapt, {512U, 300U, 192U}),
               "adaptive policy switches dense batch (1.71 misses/page >= 1.25) to buffered read");
        expect(should_use_buffered_read(adapt, {512U, 24U, 192U}),
               "adaptive policy switches sequential dense sweep (21.3 misses/page) to buffered read");
        expect(should_use_buffered_read(adapt, {4096U, 4096U, 192U}),
               "adaptive policy switches large cold sweep of sub-page rows (21.3x O_DIRECT amp) to buffered read");
        expect(!should_use_buffered_read(adapt, {4096U, 4096U, 4096U}),
               "adaptive policy keeps full-page rows (1.0x amp, 1.0 miss/page) on O_DIRECT");
    }

    // 2. End-to-end RowReader adaptive O_DIRECT vs buffered-read routing + exact byte parity.
    {
        constexpr std::uint32_t kRowBytes = 192U;  // 4096 / 192 = 21.33 rows per 4 KiB page
        constexpr std::size_t kPages = 64U;
        std::vector<std::uint8_t> bytes(kPages * 4096U + 77U);
        Lcg g{90210ULL};
        for (auto& b : bytes) b = static_cast<std::uint8_t>(g.next());
        const auto path = write_file("strix_engram_adaptive_direct.bin", bytes);
        const std::uint64_t total_rows = (bytes.size() - 128U) / kRowBytes;
        const std::vector<Table> tables{{128U, total_rows}};

        // Sparse batch: 16 rows separated by >= 2 pages each (16 distinct pages, < min_unique_misses).
        std::vector<RowRequest> sparse_reqs;
        for (std::uint64_t p = 0U; p < 16U; ++p) {
            const std::uint64_t r = (p * 2U * 4096U) / kRowBytes;
            sparse_reqs.push_back({0U, r});
        }
        // Dense cold sweep: 256 contiguous rows (~12 distinct 4 KiB pages -> ~21.3 misses/page).
        std::vector<RowRequest> dense_reqs;
        dense_reqs.reserve(256U);
        for (std::uint64_t r = 100U; r < 356U; ++r) {
            dense_reqs.push_back({0U, r});
        }

        // Reference plain reader.
        ReaderOptions ref_opt;
        ref_opt.row_bytes = kRowBytes;
        ref_opt.threads = 2U;
        ref_opt.direct_io = false;
        ref_opt.ring_io = false;
        std::vector<std::uint8_t> sparse_ref(sparse_reqs.size() * kRowBytes);
        std::vector<std::uint8_t> dense_ref(dense_reqs.size() * kRowBytes);
        {
            RowReader ref_reader(path, tables, ref_opt);
            ref_reader.read(sparse_reqs, sparse_ref);
            ref_reader.read(dense_reqs, dense_ref);
        }

        // 2a. Default fixed policy: dense sweep stays on O_DIRECT (exact existing behavior).
        {
            ReaderOptions fixed_opt;
            fixed_opt.row_bytes = kRowBytes;
            fixed_opt.threads = 2U;
            fixed_opt.direct_io = true;
            fixed_opt.ring_io = true;
            RowReader fixed_reader(path, tables, fixed_opt);
            std::vector<std::uint8_t> out(dense_reqs.size() * kRowBytes);
            fixed_reader.read(dense_reqs, out);
            expect(out == dense_ref, "fixed policy dense sweep matches reference bytes");
            const auto st = fixed_reader.stats();
            expect(st.adaptive_buffered_batches == 0ULL,
                   "default DirectIoMode::fixed never dynamically switches to buffered reads");
        }

        // 2b. Adaptive policy: sparse -> O_DIRECT, dense cold sweep -> buffered (no 21.3x amp), sparse -> O_DIRECT.
        {
            ReaderOptions adapt_opt;
            adapt_opt.row_bytes = kRowBytes;
            adapt_opt.threads = 2U;
            adapt_opt.direct_io = true;
            adapt_opt.ring_io = true;
            adapt_opt.adaptive_direct.mode = DirectIoMode::adaptive;
            adapt_opt.adaptive_direct.min_unique_misses = 64U;
            adapt_opt.adaptive_direct.min_misses_per_page = 1.25;
            adapt_opt.adaptive_direct.cold_sweep_misses = 4096U;
            RowReader adapt_reader(path, tables, adapt_opt);

            std::vector<std::uint8_t> sparse_out(sparse_reqs.size() * kRowBytes);
            adapt_reader.read(sparse_reqs, sparse_out);
            expect(sparse_out == sparse_ref, "adaptive reader sparse batch matches reference bytes");
            const auto st1 = adapt_reader.stats();
            if (adapt_reader.direct_io()) {
                expect(st1.adaptive_direct_batches == 1ULL && st1.adaptive_buffered_batches == 0ULL,
                       "adaptive reader keeps sparse batch on O_DIRECT");
            }

            std::vector<std::uint8_t> dense_out(dense_reqs.size() * kRowBytes);
            const std::uint64_t bytes_before_dense = st1.page_bytes;
            adapt_reader.read(dense_reqs, dense_out);
            expect(dense_out == dense_ref, "adaptive reader dense cold sweep matches reference bytes");
            const auto st2 = adapt_reader.stats();
            if (adapt_reader.direct_io()) {
                expect(st2.adaptive_buffered_batches == 1ULL && st2.adaptive_direct_batches == 1ULL,
                       "adaptive reader switches dense cold sweep to buffered read");
                expect(st2.page_bytes - bytes_before_dense == dense_reqs.size() * kRowBytes,
                       "adaptive buffered cold sweep reads exact row bytes without O_DIRECT page amplification");
            }

            // Follow-up sparse batch switches back to O_DIRECT.
            std::fill(sparse_out.begin(), sparse_out.end(), 0U);
            adapt_reader.read(sparse_reqs, sparse_out);
            expect(sparse_out == sparse_ref, "adaptive reader follow-up sparse batch matches reference bytes");
            const auto st3 = adapt_reader.stats();
            if (adapt_reader.direct_io()) {
                expect(st3.adaptive_direct_batches == 2ULL && st3.adaptive_buffered_batches == 1ULL,
                       "adaptive reader returns to O_DIRECT for subsequent sparse batch");
            }

            // Cached + i8_bf16 + speculative parity on adaptive buffered path.
            ReaderOptions cached_adapt = adapt_opt;
            cached_adapt.payload_cache_bytes = 2ULL << 20U;
            cached_adapt.cache_i8_bf16 = true;
            ReaderOptions cached_ref = ref_opt;
            cached_ref.payload_cache_bytes = 2ULL << 20U;
            cached_ref.cache_i8_bf16 = true;
            RowReader cr_adapt(path, tables, cached_adapt);
            RowReader cr_ref(path, tables, cached_ref);
            const std::size_t out_rb = cr_adapt.row_bytes();
            std::vector<std::uint8_t> ca_out(dense_reqs.size() * out_rb);
            std::vector<std::uint8_t> cf_out(dense_reqs.size() * out_rb);
            cr_adapt.read_speculative(dense_reqs, ca_out, 8U, 0U);
            cr_ref.read_speculative(dense_reqs, cf_out, 8U, 0U);
            expect(ca_out == cf_out, "adaptive buffered read_speculative + cache_i8_bf16 matches plain reference");
            cr_adapt.commit_speculative(16U);
            cr_ref.commit_speculative(16U);
            expect(cr_adapt.stats().committed_inserts == cr_ref.stats().committed_inserts &&
                       (!cr_adapt.direct_io() || cr_adapt.stats().adaptive_buffered_batches == 1ULL),
                   "adaptive buffered speculative commit parity and telemetry");
        }

        // Clean file removal on Windows verifies lazy buffered_fd handles were closed with zero leaks.
        std::error_code ec;
        const bool removed = std::filesystem::remove(path, ec);
        expect(removed && !ec, "adaptive RowReader closes lazy buffered_fd cleanly on teardown");
    }

    // 3. Env config helper (default_adaptive_direct_policy via strix::envcfg, zero raw getenv).
    {
        ScopedEnv g0("STRIX_ENGRAM_ADAPTIVE_DIRECT");
        ScopedEnv g1("STRIX_ENGRAM_ADAPTIVE_MIN_MISSES");
        ScopedEnv g2("STRIX_ENGRAM_ADAPTIVE_MIN_DENSITY");
        ScopedEnv g3("STRIX_ENGRAM_ADAPTIVE_COLD_SWEEP_MISSES");
        set_test_env("STRIX_ENGRAM_ADAPTIVE_DIRECT", nullptr);
        set_test_env("STRIX_ENGRAM_ADAPTIVE_MIN_MISSES", nullptr);
        set_test_env("STRIX_ENGRAM_ADAPTIVE_MIN_DENSITY", nullptr);
        set_test_env("STRIX_ENGRAM_ADAPTIVE_COLD_SWEEP_MISSES", nullptr);
        const auto def_pol = default_adaptive_direct_policy();
        expect(def_pol.mode == DirectIoMode::fixed && def_pol.min_unique_misses == 256U,
               "default_adaptive_direct_policy defaults to DirectIoMode::fixed when unset");

        set_test_env("STRIX_ENGRAM_ADAPTIVE_DIRECT", "1");
        set_test_env("STRIX_ENGRAM_ADAPTIVE_MIN_MISSES", "128");
        set_test_env("STRIX_ENGRAM_ADAPTIVE_MIN_DENSITY", "1.5");
        set_test_env("STRIX_ENGRAM_ADAPTIVE_COLD_SWEEP_MISSES", "2048");
        const auto env_pol = default_adaptive_direct_policy();
        expect(env_pol.mode == DirectIoMode::adaptive && env_pol.min_unique_misses == 128U &&
                   env_pol.min_misses_per_page == 1.5 && env_pol.cold_sweep_misses == 2048U,
               "default_adaptive_direct_policy parses env overrides cleanly via strix::envcfg");

        set_test_env("STRIX_ENGRAM_ADAPTIVE_DIRECT", "bogus");
        expect(throws([&] { (void)default_adaptive_direct_policy(); }),
               "STRIX_ENGRAM_ADAPTIVE_DIRECT rejects invalid boolean values");
    }
}

void test_speculative_cache_rejected_opt_in() {
    using strix::engram::ReaderOptions;
    using strix::engram::RowReader;
    using strix::engram::RowRequest;
    using strix::engram::Table;
    using strix::engram::cache_spec_rejected_enabled;

    ScopedEnv guard("STRIX_ENGRAM_CACHE_SPEC_REJECTED");
    set_test_env("STRIX_ENGRAM_CACHE_SPEC_REJECTED", nullptr);
    expect(cache_spec_rejected_enabled(), "STRIX_ENGRAM_CACHE_SPEC_REJECTED defaults to ON");
    set_test_env("STRIX_ENGRAM_CACHE_SPEC_REJECTED", "bogus");
    expect(throws([&] { (void)cache_spec_rejected_enabled(); }),
           "STRIX_ENGRAM_CACHE_SPEC_REJECTED rejects invalid boolean values");

    const auto path = std::filesystem::temp_directory_path() / "strix_engram_keep_spec_test.bin";
    constexpr std::size_t kRows = 64U;
    constexpr std::size_t kRowBytes = 96U;
    std::vector<std::uint8_t> bytes(kRows * kRowBytes);
    for (std::size_t i = 0; i < bytes.size(); ++i) bytes[i] = static_cast<std::uint8_t>((i * 29U + 11U) & 0xFFU);
    {
        std::ofstream f(path, std::ios::binary | std::ios::trunc);
        f.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
    }

    // 1. Headroom available: rejected drafts cached as cold (hits=0, referenced=0) without changing committed_inserts.
    {
        set_test_env("STRIX_ENGRAM_CACHE_SPEC_REJECTED", "1");
        ReaderOptions opts{};
        opts.row_bytes = static_cast<std::uint32_t>(kRowBytes);
        opts.threads = 2U;
        opts.direct_io = false;
        opts.ring_io = false;
        opts.payload_cache_bytes = 4096U;  // ample headroom for 20+ rows of 96 B
        opts.async_prefetch = false;
        RowReader reader(path, {Table{0U, kRows, {}}}, opts);

        // Hot committed row.
        std::vector<RowRequest> hot{{0U, 0U}, {0U, 1U}};
        std::vector<std::uint8_t> out(hot.size() * kRowBytes);
        reader.read(hot, out);
        reader.read(hot, out);  // promote hits/referenced

        // Reject all via commit_speculative(0).
        std::vector<RowRequest> draft{{0U, 10U}, {0U, 11U}, {0U, 12U}, {0U, 13U}};
        std::vector<std::uint8_t> dout(draft.size() * kRowBytes);
        reader.read_speculative(draft, dout, 1U, 0U);
        const auto before_c = reader.stats();
        reader.commit_speculative(0U);
        const auto after_c = reader.stats();
        expect(after_c.committed_inserts == before_c.committed_inserts &&
                   after_c.spec_rejected_inserts == before_c.spec_rejected_inserts + 4U &&
                   after_c.discarded_spec_misses == before_c.discarded_spec_misses + 4U &&
                   after_c.cache_evictions == 0U,
               "keep-spec commit_speculative(0) preserves committed_inserts and counts spec_rejected_inserts");
        reader.read(draft, dout);
        expect(reader.stats().payload_hits == after_c.payload_hits + 4U,
               "keep-spec commit_speculative(0) rows hit cache on next read");
        for (std::size_t i = 0; i < draft.size(); ++i) {
            expect(std::memcmp(dout.data() + i * kRowBytes, bytes.data() + draft[i].row * kRowBytes, kRowBytes) == 0,
                   "keep-spec cached rejected row bytes match file exactly");
        }

        // Mask reject path.
        std::vector<RowRequest> multi{{0U, 20U}, {0U, 21U}, {0U, 22U}, {0U, 23U}};
        reader.read_speculative(multi, dout, 1U, 0U);
        const std::array<std::uint8_t, 4> mask{0U, 1U, 0U, 0U};
        const auto before_m = reader.stats();
        reader.commit_speculative_mask(mask);
        const auto after_m = reader.stats();
        expect(after_m.committed_inserts == before_m.committed_inserts + 1U &&
                   after_m.discarded_spec_misses == before_m.discarded_spec_misses + 3U,
               "keep-spec commit_speculative_mask counts committed/discarded cleanly");
        reader.read(multi, dout);
        expect(reader.stats().payload_hits == after_m.payload_hits + 4U,
               "keep-spec commit_speculative_mask keeps rejected rows warm");

        // discard_speculative path.
        std::vector<RowRequest> disc{{0U, 30U}, {0U, 31U}};
        std::vector<std::uint8_t> disc_out(disc.size() * kRowBytes);
        reader.read_speculative(disc, disc_out, 1U, 0U);
        const auto before_d = reader.stats();
        reader.discard_speculative();
        const auto after_d = reader.stats();
        expect(after_d.committed_inserts == before_d.committed_inserts &&
                   after_d.discarded_spec_misses == before_d.discarded_spec_misses + 2U,
               "keep-spec discard_speculative keeps committed/discarded accounting");
        reader.read(disc, disc_out);
        expect(reader.stats().payload_hits == after_d.payload_hits + 2U,
               "keep-spec discard_speculative rows hit cache on next read");
    }

    // 2. Eviction priority: commit A,B -> reject up to 90% cap -> commit past cap evicts rejected, NOT A/B.
    {
        set_test_env("STRIX_ENGRAM_CACHE_SPEC_REJECTED", "1");
        ReaderOptions opts{};
        opts.row_bytes = static_cast<std::uint32_t>(kRowBytes);
        opts.threads = 2U;
        opts.direct_io = false;
        opts.ring_io = false;
        opts.payload_cache_bytes = 1280U;  // ~10 entries
        opts.async_prefetch = false;
        RowReader reader(path, {Table{0U, kRows, {}}}, opts);
        const std::uint64_t cap = reader.stats().cache_capacity;
        const std::uint64_t limit90 = (cap * 9ULL + 9ULL) / 10ULL;  // first count failing used*10 < cap*9
        expect(cap >= 6U && limit90 >= 4U, "eviction-priority cache has usable capacity");

        // Commit A, B (2 slots; promote hits/referenced).
        std::vector<RowRequest> ab{{0U, 0U}, {0U, 1U}};
        std::vector<std::uint8_t> about(ab.size() * kRowBytes);
        reader.read(ab, about);
        reader.read(ab, about);

        // Reject (limit90 - 2) rows (fills right up to 90% ceiling).
        const std::uint64_t rej_count = limit90 - 2ULL;
        std::vector<RowRequest> rej;
        for (std::uint64_t i = 0U; i < rej_count; ++i) rej.push_back({0U, 20U + i});
        std::vector<std::uint8_t> rout(rej.size() * kRowBytes);
        reader.read_speculative(rej, rout, 1U, 0U);
        reader.commit_speculative(0U);
        expect(reader.stats().spec_rejected_inserts == rej_count && reader.stats().cache_entries == limit90 &&
                   reader.stats().cache_evictions == 0U,
               "keep-spec fills up to 90% boundary without evicting");

        // Commit enough new rows to exceed capacity and force eviction.
        const std::uint64_t extra = (cap - limit90) + 1ULL;
        std::vector<RowRequest> more;
        for (std::uint64_t i = 0U; i < extra; ++i) more.push_back({0U, 40U + i});
        std::vector<std::uint8_t> mout(more.size() * kRowBytes);
        reader.read(more, mout);
        expect(reader.stats().cache_evictions >= 1U, "keep-spec overflow triggered eviction");

        // A and B must still be cache hits because spec_only entries were evicted first.
        const auto before_ab = reader.stats();
        reader.read(ab, about);
        expect(reader.stats().payload_hits == before_ab.payload_hits + 2U &&
                   reader.stats().payload_misses == before_ab.payload_misses,
               "committed rows A,B survive eviction ahead of spec_only entries");
    }

    // 3. 90% boundary: starting at >= 90% occupancy, rejected drafts must NOT insert or evict.
    {
        set_test_env("STRIX_ENGRAM_CACHE_SPEC_REJECTED", "1");
        ReaderOptions opts{};
        opts.row_bytes = static_cast<std::uint32_t>(kRowBytes);
        opts.threads = 2U;
        opts.direct_io = false;
        opts.ring_io = false;
        opts.payload_cache_bytes = 1280U;
        opts.async_prefetch = false;
        RowReader reader(path, {Table{0U, kRows, {}}}, opts);
        const std::uint64_t cap = reader.stats().cache_capacity;
        const std::uint64_t limit90 = (cap * 9ULL + 9ULL) / 10ULL;

        std::vector<RowRequest> fill;
        for (std::uint64_t r = 0U; r < limit90; ++r) fill.push_back({0U, r});
        std::vector<std::uint8_t> fout(fill.size() * kRowBytes);
        reader.read(fill, fout);

        std::vector<RowRequest> rej{{0U, 50U}, {0U, 51U}};
        std::vector<std::uint8_t> rout(rej.size() * kRowBytes);
        reader.read_speculative(rej, rout, 1U, 0U);
        const auto before_r = reader.stats();
        reader.commit_speculative(0U);
        const auto after_r = reader.stats();
        expect(after_r.spec_rejected_inserts == before_r.spec_rejected_inserts &&
                   after_r.cache_entries == limit90 && after_r.cache_evictions == 0U,
               "keep-spec inserts 0 entries and triggers 0 evictions at >= 90% occupancy");
        reader.read(rej, rout);
        expect(reader.stats().payload_misses == after_r.payload_misses + 2U,
               "rows rejected at >= 90% occupancy miss on next read");
    }

    // 4. Snapshot exclusion: reject -> re-draft (speculative hit) -> reject keeps score == 0 and snapshot-excluded.
    {
        set_test_env("STRIX_ENGRAM_CACHE_SPEC_REJECTED", "1");
        const auto snap_path = std::filesystem::temp_directory_path() / "strix_engram_keep_spec_snap.bin";
        std::error_code sec;
        std::filesystem::remove(snap_path, sec);
        ReaderOptions opts{};
        opts.row_bytes = static_cast<std::uint32_t>(kRowBytes);
        opts.threads = 2U;
        opts.direct_io = false;
        opts.ring_io = false;
        opts.payload_cache_bytes = 4096U;
        opts.async_prefetch = false;
        RowReader reader(path, {Table{0U, kRows, {}}}, opts);

        // One committed hot row.
        std::vector<RowRequest> hot{{0U, 2U}};
        std::vector<std::uint8_t> one(kRowBytes);
        reader.read(hot, one);
        reader.read(hot, one);

        // Draft row 35, reject, re-draft (must hit cache without promoting!), reject again.
        std::vector<RowRequest> spec_row{{0U, 35U}};
        reader.read_speculative(spec_row, one, 1U, 0U);
        reader.commit_speculative(0U);
        const auto after_first = reader.stats();
        reader.read_speculative(spec_row, one, 1U, 0U);
        expect(reader.stats().payload_hits == after_first.payload_hits + 1U,
               "re-drafted rejected row hits cache");
        reader.commit_speculative(0U);

        const auto saved = reader.save_snapshot(snap_path, 1ULL << 20U);
        expect(saved.ok && saved.saved_entries == 1U,
               "snapshot saves only the committed hot row and excludes re-drafted spec_only row");
        std::filesystem::remove(snap_path, sec);
    }

    std::error_code ec;
    std::filesystem::remove(path, ec);
}

} // namespace

int main() {
    test_ds41_rebind();
    test_ds41_payload_cache_budget_diagnostic();
    test_ds41_lazy_engram_reader();
#if defined(STRIX_ENGRAM_HY4)
    test_hy4();
#endif
    test_decode();
    test_reader_96();
    test_read_ahead();
    test_uring_idle_workers_and_step_worker();
    test_multi_shard_row_reader();
    test_clock_cold_insert_referenced_false();
    test_speculative_commit_gating();
    test_speculative_cache_rejected_opt_in();
    test_dynamic_payload_cache_sizing();
    test_cache_i8_bf16_codec_and_reader();
    test_hot_snapshot_comprehensive();
    test_step_prefetch_async_exactness_and_safety();
    test_step_prefetch_tp2_parity_shard();
    test_async_prefetcher_runtime_wiring();
    test_read_ahead_ready_signal_and_wait_stats();
    test_adaptive_direct_io_policy();
#if defined(_WIN32)
    test_win_iocp_direct_row_fetch();
#endif
    if (failures == 0) std::printf("engram core tests: PASS\n");
    return failures == 0 ? 0 : 1;
}
