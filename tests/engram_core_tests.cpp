// Shared Engram component (strix/engram/*): host tests.
// - DS41 re-bind: hash ids and gathered rows of the shared code equal golden digests captured from the DS41-private
//   implementation before it was removed (same synthetic contract, tokens, file and requests), plus the cache sizing.
// - MODEL_B: hash ids from the pack's 12 multipliers and 64 moduli equal vectors computed on the host CPU by the reference
//   formula (modeling_hy_v4_flash hash_ngrams: lookup, int64 products, XOR fold, % head vocab size); padding at the
//   document start; ids at or past the reference table size read the pad; e4m3 decode of all 256 codes; 96-byte rows.
// - Read-ahead: blocks read on the worker equal RowReader::read of the same requests byte for byte (direct and plain),
//   in any wait order; a failed block rethrows on wait and does not stop the blocks after it; release frees.
#include "strix/ds41_engram.hpp"
#include "strix/ds41_formats.hpp"
#include "strix/engram/hasher.hpp"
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

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <exception>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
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

void test_step_prefetch_async_exactness_and_safety() {
    using namespace strix::engram;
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
        {
            constexpr std::uint32_t kR = 4U;
            const std::size_t row_stride = std::size_t{kOrds} * heads_bytes;
            std::vector<std::uint8_t> sync_buf(std::size_t{kR} * row_stride, 0x55);
            std::vector<std::uint8_t> async_buf(std::size_t{kR} * row_stride, 0x55);
            const std::vector<std::uint8_t> active{1U, 0U, 1U, 1U};
            StepPrefetch::StepPlan plan;
            plan.reader = &async_reader;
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
                    sync_reader.read_speculative(
                        rr, std::span<std::uint8_t>(sync_buf.data() + std::size_t{r} * row_stride + std::size_t{o} * heads_bytes, heads_bytes),
                        kHeads, r);
                    auto& dst_req = (o == 0U) ? plan.stage1_requests : plan.stage2_requests;
                    dst_req.insert(dst_req.end(), rr.begin(), rr.end());
                }
            }
            auto scope = prefetch.start(std::move(plan), publish);
            scope.finish();
            expect(sync_buf == async_buf, "R=4 strided + masked pad row async payloads are 100% bit-identical to sync");
            // Verify pad row 1 remained untouched sentinel 0x55.
            bool pad_untouched = true;
            for (std::size_t b = 0; b < row_stride; ++b)
                pad_untouched = pad_untouched && (async_buf[row_stride + b] == 0x55U);
            expect(pad_untouched, "masked pad row staging bytes are untouched");
            sync_reader.commit_speculative(3U);
            async_reader.commit_speculative(3U);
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

            // 7) Clean teardown before RowReader / pinned host buffers are freed.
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
                local_prefetch.start_bonus(*local_reader, key, kHeads, rb, std::move(breq));
                expect(local_prefetch.worker_started(), "worker thread started lazily");
                local_prefetch.stop();
                expect(!local_prefetch.worker_started() && !local_prefetch.bonus_pending(),
                       "stop() joins worker and clears pending bonus before buffers/reader are freed");
                local_buf.reset();
                local_reader.reset();
            }
        }
        prefetch.stop();
    }

    for (const auto& p : paths) std::filesystem::remove(p);
}

} // namespace

int main() {
    test_ds41_rebind();
    test_ds41_payload_cache_budget_diagnostic();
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
    test_dynamic_payload_cache_sizing();
    test_cache_i8_bf16_codec_and_reader();
    test_step_prefetch_async_exactness_and_safety();
    if (failures == 0) std::printf("engram core tests: PASS\n");
    return failures == 0 ? 0 : 1;
}
