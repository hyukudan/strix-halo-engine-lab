#include "strix/ds41_file_reader.hpp"
#include "strix/levers.hpp"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>
#ifdef STRIX_MFILE_CONTRACT_STUB
extern "C" std::uint64_t strix_mfile_stub_opens();
extern "C" std::uint64_t strix_mfile_stub_preads();
extern "C" std::uint64_t strix_mfile_stub_preadvs();
#endif
#ifdef STRIX_HAVE_TIERSTREAM_MFILE
#include "json.hpp"
#include "sha256.hpp"
#include "xxh64.hpp"
#ifndef STRIX_MFILE_CONTRACT_STUB
#include "mfile.hpp"
#endif
#endif

namespace fs = std::filesystem;
using strix::ds41::FileReader;
using strix::ds41::WeightReadOptions;

namespace {
void check(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}
struct Temp {
    fs::path path = fs::current_path() / ("reader-test-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    Temp() { fs::create_directories(path / "stripe"); }
    ~Temp() { std::error_code ec; fs::remove_all(path, ec); }
};
struct CacheEnvironment {
#ifdef _WIN32
    const char* name = "LOCALAPPDATA";
#else
    const char* name = "XDG_CACHE_HOME";
#endif
    bool present = std::getenv(name) != nullptr;
    std::string saved = present ? std::getenv(name) : "";
    void set(const char* value) {
#ifdef _WIN32
        _putenv_s(name, value ? value : "");
#else
        if (value) setenv(name, value, 1); else unsetenv(name);
#endif
    }
    explicit CacheEnvironment(const fs::path& path) {
        fs::create_directories(path);
        set(path.string().c_str());
    }
    ~CacheEnvironment() { set(present ? saved.c_str() : nullptr); }
};
void write(const fs::path& p, const void* bytes, std::size_t n) {
    std::ofstream out(p, std::ios::binary);
    out.write(static_cast<const char*>(bytes), static_cast<std::streamsize>(n));
    check(bool(out), "write fixture");
}
#ifdef STRIX_HAVE_TIERSTREAM_MFILE
std::string hex16(std::uint64_t x) {
    char buf[17];
    std::snprintf(buf, sizeof(buf), "%016llx", static_cast<unsigned long long>(x));
    return buf;
}
std::string stripe(const Temp& temp, const std::vector<std::uint8_t>& data) {
    constexpr std::size_t chunk = 1U << 20;
    const auto digest = ts::sha256_hex(data.data(), data.size());
    ts::Json m = ts::Json::object(), primary = ts::Json::object(), placed = ts::Json::object();
    primary["basename"] = ts::Json::string("model.bin");
    primary["size"] = ts::Json::number(std::uint64_t(data.size()));
    primary["sha256"] = ts::Json::string(digest);
    m["schema"] = ts::Json::string("tierstream/stripe-v1");
    m["chunk_bytes"] = ts::Json::number(std::uint64_t(chunk));
    m["primary"] = primary;
    m["runs"] = ts::Json::array();
    m["hashes"] = ts::Json::array();
    std::ofstream out(temp.path / "stripe" / "weights.data", std::ios::binary);
    std::uint64_t slot = 0;
    std::vector<std::uint8_t> page(chunk);
    for (std::size_t c = 1; c * chunk < data.size(); c += 2) {
        const auto n = std::min(chunk, data.size() - c * chunk);
        std::fill(page.begin(), page.end(), 0);
        std::memcpy(page.data(), data.data() + c * chunk, n);
        out.write(reinterpret_cast<const char*>(page.data()), chunk);
        ts::Json run = ts::Json::array();
        run.push(ts::Json::number(std::uint64_t(c)));
        run.push(ts::Json::number(std::uint64_t(1)));
        run.push(ts::Json::number(slot++));
        m["runs"].push(run);
        m["hashes"].push(ts::Json::string(hex16(ts::xxh64(page.data(), n))));
    }
    check(bool(out), "write stripe");
    out.close();
    placed["name"] = ts::Json::string("weights.data");
    placed["size"] = ts::Json::number(slot * chunk);
    m["data"] = placed;
    const auto text = ts::json_write(m);
    m["digest"] = ts::Json::string(hex16(ts::xxh64(text.data(), text.size())));
    const auto manifest = ts::json_write(m);
    write(temp.path / "stripe" / "model.bin.stripe.json", manifest.data(), manifest.size());
    return digest;
}
#endif

// The staged reader refuses an invalid request as a whole before any read is issued: no stage callback runs, the
// output is untouched and the reader's counters do not move (record size, slice-size overflow, records past the end
// of the file, including an offset whose off + record wraps).
void staged_validation(FileReader& reader, const std::vector<std::uint8_t>& data) {
    const std::uint64_t size = data.size();
    std::vector<std::uint8_t> out(4U * FileReader::alignment, 0xA5);
    const auto untouched = [&] { return std::all_of(out.begin(), out.end(), [](std::uint8_t v) { return v == 0xA5; }); };
    const auto refused = [&](std::span<const std::uint64_t> offsets, std::size_t record, bool argument, const char* what) {
        const auto before = reader.stats();
        const std::size_t ends[2] = {offsets.size() ? offsets.size() - 1U : 0U, offsets.size()};
        bool called = false, threw = false, right_type = false;
        try {
            reader.read_records_queued_staged(offsets, record, out.data(), ends, [&](std::size_t) { called = true; });
        } catch (const std::invalid_argument&) {
            threw = true;
            right_type = argument;
        } catch (const std::out_of_range&) {
            threw = true;
            right_type = !argument;
        }
        check(threw && right_type, what);
        check(!called && untouched(), "refused request issued nothing");
        const auto after = reader.stats();
        check(after.reads == before.reads && after.bytes == before.bytes, "refused request moved no counters");
    };
    const std::uint64_t ok0 = 4000, ok1 = size - 264;
    {
        const std::uint64_t offs[2] = {ok0, ok1};
        refused(offs, 0, true, "record size 0 refused");
        refused(offs, FileReader::alignment + 1U, true, "record larger than a page refused");
        refused(offs, 2U * FileReader::alignment, true, "record of two pages refused");
    }
    {   // valid records first: the old reader had issued them before meeting the bad one
        const std::uint64_t at_end[3] = {ok0, ok1, size};
        refused(at_end, 264, false, "record at EOF refused");
        const std::uint64_t past[3] = {ok0, ok1, size - 263};
        refused(past, 264, false, "record crossing EOF refused");
        const std::uint64_t beyond[3] = {ok0, ok1, size + 4096};
        refused(beyond, 264, false, "record beyond EOF refused");
        const std::uint64_t wrap[3] = {ok0, ok1, std::numeric_limits<std::uint64_t>::max() - 100U};
        refused(wrap, 264, false, "wrapping offset refused");
    }
    {   // a count whose bounce slices overflow size_t: refused from the count alone (the span is never dereferenced)
        const std::uint64_t one = ok0;
        const std::size_t huge = std::numeric_limits<std::size_t>::max() / (2U * FileReader::alignment) + 1U;
        refused(std::span<const std::uint64_t>(&one, huge), 264, true, "slice-size overflow refused");
    }
    // the edges stay admitted: a full-page record ending at EOF and a last 264-byte record
    std::vector<std::uint8_t> page(FileReader::alignment);
    const std::uint64_t last_page[1] = {size - FileReader::alignment};
    const std::size_t one_end[1] = {1};
    reader.read_records_queued_staged(last_page, FileReader::alignment, page.data(), one_end, nullptr);
    check(std::memcmp(page.data(), data.data() + last_page[0], page.size()) == 0, "page record at EOF");
    const std::uint64_t last_rec[1] = {ok1};
    reader.read_records_queued_staged(last_rec, 264, page.data(), one_end, nullptr);
    check(std::memcmp(page.data(), data.data() + ok1, 264) == 0, "last record at EOF");
}

void exercise(FileReader& single, FileReader& reader, const std::vector<std::uint8_t>& data) {
    std::mt19937_64 rng(42);
    std::vector<std::uint8_t> a((1U << 20) + 8192), b(a.size());
    for (unsigned i = 0; i < 32; ++i) {
        const auto bytes = std::size_t(rng() % (1U << 20) + 1);
        const auto off = rng() % (data.size() - bytes + 1);
        const auto pad = std::size_t(rng() % 4096);
        single.read_range(off, bytes, a.data() + pad);
        reader.read_range(off, bytes, b.data() + pad);
        check(std::memcmp(a.data() + pad, b.data() + pad, bytes) == 0, "range equality");
        check(std::memcmp(data.data() + off, b.data() + pad, bytes) == 0, "range oracle");
    }
    // An aligned, complete staging range must reach the session as one call.
#ifdef _WIN32
    auto* aligned = static_cast<std::uint8_t*>(_aligned_malloc(64U << 20, FileReader::alignment));
#else
    auto* aligned = static_cast<std::uint8_t*>(std::aligned_alloc(FileReader::alignment, 64U << 20));
#endif
    check(aligned != nullptr, "aligned allocation");
#ifdef STRIX_MFILE_CONTRACT_STUB
    const auto range_calls = strix_mfile_stub_preads();
#endif
    reader.read_range(0, 64U << 20, aligned);
#ifdef STRIX_MFILE_CONTRACT_STUB
    if (reader.multi()) check(strix_mfile_stub_preads() == range_calls + 1, "one staging range call");
#endif
    const bool equal = std::memcmp(aligned, data.data(), 64U << 20) == 0;
    reader.read_range(123, (1U << 20) + 50, aligned + 123);
    check(std::memcmp(aligned + 123, data.data() + 123, (1U << 20) + 50) == 0, "head/middle/tail equality");
    reader.read_range(data.size() - 123, 123, aligned + 1);
    check(std::memcmp(aligned + 1, data.data() + data.size() - 123, 123) == 0, "EOF bounce equality");
#ifdef _WIN32
    _aligned_free(aligned);
#else
    std::free(aligned);
#endif
    check(equal, "staging range equality");
    const std::vector<std::uint64_t> offsets = {0, 4000, 4090, (1U << 20) - 100, (1U << 20) + 4000,
                                               (3U << 20) + 4090, 4090, data.size() - 264};
    a.resize(offsets.size() * 264); b.resize(a.size());
    for (std::size_t cache : {0U, 8U * 4096}) {
        single.set_page_cache(cache); reader.set_page_cache(cache);
        for (unsigned pass = 0; pass < 2; ++pass) {
            single.read_records(offsets, 264, a.data(), 1);
            reader.read_records(offsets, 264, b.data(), 1);
            check(a == b, "records equality");
        }
        if (cache) check(reader.stats().page_hits > 0, "page cache hit");
    }
    single.read_records_queued(offsets, 264, a.data());
#ifdef STRIX_MFILE_CONTRACT_STUB
    const auto queued_calls = strix_mfile_stub_preadvs();
#endif
    reader.read_records_queued(offsets, 264, b.data());
#ifdef STRIX_MFILE_CONTRACT_STUB
    if (reader.multi()) check(strix_mfile_stub_preadvs() == queued_calls + 1, "one queued batch call");
#endif
    check(a == b, "queued equality");
    for (unsigned pass = 0; pass < 3; ++pass) {
        const std::size_t count = pass == 1 ? offsets.size() / 2 : offsets.size();
        reader.read_records_queued(std::span(offsets).first(count), 264, b.data());
        check(std::memcmp(a.data(), b.data(), count * 264) == 0, "queued scratch reuse equality");
    }
    for (std::size_t i = 0; i < offsets.size(); ++i)
        check(std::memcmp(b.data() + i * 264, data.data() + offsets[i], 264) == 0, "record oracle");
    // staged: every stage's records in `out` when its callback runs, in stage order (empty stages included)
    const std::vector<std::size_t> ends = {0, 3, 3, offsets.size()};
    for (FileReader* r : {&single, &reader}) {
        std::fill(b.begin(), b.end(), std::uint8_t{0});
        std::vector<std::size_t> seen;
        r->read_records_queued_staged(offsets, 264, b.data(), ends, [&](std::size_t s) {
            for (std::size_t i = s ? ends[s - 1U] : 0U; i < ends[s]; ++i)
                check(std::memcmp(b.data() + i * 264, data.data() + offsets[i], 264) == 0, "staged record in at its stage");
            seen.push_back(s);
        });
        check(seen == std::vector<std::size_t>({0, 1, 2, 3}), "staged callbacks in order");
        check(a == b, "staged equality");
    }
    // n <= 1024 page dedup & pooled-event / ring reuse: same page, duplicate, right-upgrade (p0 -> p0+p1),
    // left-upgrade (p1 -> p0+p1), and cross-stage shared pages across repeated calls.
    {
        const std::vector<std::uint64_t> dedup_offs = {
            8192 + 100,    // page 2 (1-page)
            8192 + 600,    // page 2 (same page dedup)
            8192 + 4000,   // page 2->3 (upgrades page 2 to 8K)
            12288 + 500,   // page 3 (covered by upgraded 8K)
            24576 + 200,   // page 6 (1-page)
            20480 + 4000,  // page 5->6 (left-upgrades page 6 to [5,7))
            20480 + 100,   // page 5 (covered by left-upgraded 8K)
            8192 + 100,    // stage 1 duplicate of stage 0 record
            24576 + 700,   // stage 1 same page as stage 0 record
            data.size() - 264,  // EOF partial page
        };
        const std::vector<std::size_t> dedup_ends = {5, dedup_offs.size()};
        std::vector<std::uint8_t> out_dedup(dedup_offs.size() * 264);
        const auto before_reads = single.stats().reads;
        for (unsigned iter = 0; iter < 8U; ++iter) {
            std::vector<std::size_t> stages;
            single.read_records_queued_staged(dedup_offs, 264, out_dedup.data(), dedup_ends, [&](std::size_t s) {
                for (std::size_t i = s ? dedup_ends[s - 1U] : 0U; i < dedup_ends[s]; ++i)
                    check(std::memcmp(out_dedup.data() + i * 264, data.data() + dedup_offs[i], 264) == 0,
                          "dedup staged record oracle");
                stages.push_back(s);
            });
            check(stages == std::vector<std::size_t>({0, 1}), "dedup staged callbacks");
        }
        // Each iteration has 10 records on only 3 distinct 4K/8K spans -> exact 3 reads/iter on Win32 & Linux io_uring!
        const auto delta_reads = single.stats().reads - before_reads;
#ifdef _WIN32
        check(delta_reads == 8U * 3U, "Win32 small-batch 4K page dedup exact read count");
#else
        if (single.uring_io()) check(delta_reads == 8U * 3U, "Linux io_uring small-batch 4K page dedup exact read count");
#endif
        // Callback exception stops later stages, drains outstanding I/O, and keeps reader healthy.
        bool cb_threw = false;
        std::vector<std::size_t> cb_seen;
        try {
            single.read_records_queued_staged(dedup_offs, 264, out_dedup.data(), dedup_ends, [&](std::size_t s) {
                cb_seen.push_back(s);
                if (s == 0U) throw std::runtime_error("stop after stage 0");
            });
        } catch (const std::runtime_error&) { cb_threw = true; }
        check(cb_threw && cb_seen == std::vector<std::size_t>({0}), "staged callback exception stops later stages");
        single.read_records_queued(dedup_offs, 264, out_dedup.data());
        for (std::size_t i = 0; i < dedup_offs.size(); ++i)
            check(std::memcmp(out_dedup.data() + i * 264, data.data() + dedup_offs[i], 264) == 0, "recovery after callback throw");
    }
    // Wide rolling window (> 1024 unique pages, > 4096 total records across multiple stages):
    // exercises dynamic page-table growth, ring-slot wrap-around, cross-stage 4 KiB/8 KiB dedup + upgrades,
    // empty stages, EOF partial page, and mid-flight callback cancellation + recovery.
    {
        std::vector<std::uint64_t> wide_offs;
        wide_offs.reserve(6000);
        // Stage 1: 1400 unique 4 KiB pages (spaced by 3 pages so no accidental adjacency) + page-crossing records
        for (std::uint64_t p = 0; p < 1400U; ++p) {
            wide_offs.push_back(p * 3U * 4096U + ((p * 37U) % 3500U));
            if ((p % 7U) == 0U) wide_offs.push_back(p * 3U * 4096U + 4000U);  // right-upgrade to 8 KiB
        }
        const std::size_t end1 = wide_offs.size();
        // Stage 2: 1200 more unique pages + cross-stage repeats + left-upgrade of stage-1 page + EOF partial page
        for (std::uint64_t p = 0; p < 1200U; ++p) {
            wide_offs.push_back((1500U + p) * 3U * 4096U + ((p * 53U) % 3500U));
        }
        for (std::uint64_t p = 0; p < 400U; ++p) {
            wide_offs.push_back(p * 3U * 4096U + 128U);  // shares page with stage 1
        }
        // Left-upgrade of stage 1's page p=1 (page 3 -> pages 2..3)
        wide_offs.push_back(2U * 4096U + 4000U);
        wide_offs.push_back(data.size() - 264U);  // EOF partial page
        const std::size_t end2 = wide_offs.size();
        // Stage 4: pure duplicates of stage 1 & 2 pages (0 new reads on Win32 cross-stage dedup!)
        for (std::uint64_t p = 0; p < 500U; ++p) {
            wide_offs.push_back(wide_offs[p]);
        }
        const std::vector<std::size_t> wide_ends = {0U, end1, end2, end2, wide_offs.size(), wide_offs.size()};
        std::vector<std::uint8_t> wide_out(wide_offs.size() * 264U, 0xCC);
        for (unsigned iter = 0; iter < 2U; ++iter) {
            std::fill(wide_out.begin(), wide_out.end(), std::uint8_t{0xCC});
            const auto reads0 = single.stats().reads;
            std::vector<std::size_t> stages;
            single.read_records_queued_staged(wide_offs, 264U, wide_out.data(), wide_ends, [&](std::size_t s) {
                const std::size_t lo = s ? wide_ends[s - 1U] : 0U;
                for (std::size_t i = lo; i < wide_ends[s]; ++i)
                    check(std::memcmp(wide_out.data() + i * 264U, data.data() + wide_offs[i], 264U) == 0,
                          "wide rolling staged oracle");
                stages.push_back(s);
            });
            check(stages == std::vector<std::size_t>({0U, 1U, 2U, 3U, 4U, 5U}), "wide rolling stage order");
#ifdef _WIN32
            // 1400 (stage 1) + 1200 (stage 2) + 1 (EOF) = 2601 unique 4K/8K reads (stage 4 + cross-stage repeats = 0!)
            check(single.stats().reads - reads0 == 2601U, "Win32 wide rolling exact cross-stage dedup read count");
#endif
        }
        // Callback throw mid-flight on wide rolling window: stops later stages, cancels/drains, keeps reader healthy.
        bool wide_threw = false;
        std::vector<std::size_t> wide_seen;
        try {
            single.read_records_queued_staged(wide_offs, 264U, wide_out.data(), wide_ends, [&](std::size_t s) {
                wide_seen.push_back(s);
                if (s == 1U) throw std::runtime_error("stop wide after stage 1");
            });
        } catch (const std::runtime_error&) { wide_threw = true; }
        check(wide_threw && wide_seen == std::vector<std::size_t>({0U, 1U}), "wide callback throw stops later stages");
        std::fill(wide_out.begin(), wide_out.end(), std::uint8_t{0x55});
        single.read_records_queued_staged(wide_offs, 264U, wide_out.data(), wide_ends, nullptr);
        for (std::size_t i = 0; i < wide_offs.size(); ++i)
            check(std::memcmp(wide_out.data() + i * 264U, data.data() + wide_offs[i], 264U) == 0,
                  "wide recovery after callback throw");
    }
    bool threw = false;
    try {
        const std::size_t bad[2] = {4, 2};
        reader.read_records_queued_staged(offsets, 264, b.data(), bad, nullptr);
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    check(threw, "staged ends validated");
    staged_validation(single, data);
    staged_validation(reader, data);
}
}  // namespace

int main() try {
    Temp temp;
    CacheEnvironment cache(temp.path / "cache");
    std::vector<std::uint8_t> data((64U << 20) + 123);
    for (std::size_t i = 0; i < data.size(); ++i) data[i] = static_cast<std::uint8_t>((i * 73 + i / 4096) ^ (i >> 17));
    const auto path = temp.path / "model.bin";
    write(path, data.data(), data.size());
    WeightReadOptions options;
    {
        const char* old_dirs = ::strix::levers::raw("STRIX_WEIGHT_DIRS");
        const char* old_verify = ::strix::levers::raw("STRIX_WEIGHT_VERIFY");
        const std::string saved_dirs = old_dirs ? old_dirs : "", saved_verify = old_verify ? old_verify : "";
        const auto env = [](const char* name, const char* value) {
#ifdef _WIN32
            _putenv_s(name, value ? value : "");
#else
            if (value) setenv(name, value, 1); else unsetenv(name);
#endif
        };
        env("STRIX_WEIGHT_DIRS", (temp.path / "stripe").string().c_str()); env("STRIX_WEIGHT_VERIFY", "always");
        options.environment(false, false, path);
        check(options.weight_dirs == (temp.path / "stripe").string() && options.weight_verify == "always", "environment defaults");
        options.weight_dirs.clear(); options.weight_verify = "cached";
        options.environment(true, true, path);
        check(options.weight_dirs.empty() && options.weight_verify == "cached", "flags override environment");
        env("STRIX_WEIGHT_DIRS", nullptr); env("STRIX_WEIGHT_VERIFY", "invalid");
        options.environment(false, false, path);
        check(options.weight_dirs.empty() && options.weight_verify == "cached", "stray verify ignored without dirs");
        options.weight_dirs = temp.path.string();
        options.environment(true, false, path);
        check(options.weight_verify == "cached", "stray verify ignored with primary-only dirs");
        options.weight_dirs = (path / "inaccessible").string();
        check(!options.has_secondary(path), "inaccessible secondary ignored");
        options.environment(true, false, path);
        options.weight_dirs = (temp.path / "stripe").string();
        bool refused = false;
        try { options.environment(true, false, path); } catch (const std::invalid_argument&) { refused = true; }
        check(refused, "bad verify refused with secondary");
        options.weight_verify = "cached";
        env("STRIX_WEIGHT_DIRS", old_dirs ? saved_dirs.c_str() : nullptr);
        env("STRIX_WEIGHT_VERIFY", old_verify ? saved_verify.c_str() : nullptr);
    }
    options.weight_dirs = "";
    options.environment(true, true, path);
    check(options.weight_dirs.empty() && options.weight_verify == "cached", "explicit empty options");
    {
        const auto native_dir = temp.path / "native_shards";
        const auto secondary_dir = temp.path / "secondary_drive";
        std::filesystem::create_directories(native_dir);
        std::filesystem::create_directories(secondary_dir);
        const auto gguf_trunk = secondary_dir / "trunk.gguf";
        const auto native_shard = native_dir / "shard0.bin";
        WeightReadOptions native_opts;
        native_opts.weight_dirs = secondary_dir.string();
        check(!native_opts.has_secondary(gguf_trunk), "trunk in secondary dir has no secondary");
        check(native_opts.has_secondary_utf8(native_shard.string()), "native shard sees secondary dir");
    }
    for (const auto* invalid : {"0", "-1", "33", "100000", "4294967296", "999999999999999999999999", "1x"}) {
        bool refused = false;
        try { options.set_drive_readers(invalid); } catch (const std::exception&) { refused = true; }
        check(refused, "invalid drive reader count");
    }
    options.set_drive_readers("32");
    check(options.drive_readers == 32, "maximum drive readers");
    options.set_drive_readers("0004");
    options.weight_dirs.clear();
#ifdef STRIX_HAVE_TIERSTREAM_MFILE
    (void)stripe(temp, data);  // the primary is hashed by tierstream when this manifest is found
#endif
    for (bool direct : {false, true}) {
#ifdef STRIX_MFILE_CONTRACT_STUB
        const auto opens = strix_mfile_stub_opens();
#elif defined(STRIX_HAVE_TIERSTREAM_MFILE)
        const auto sessions = ts::MFile::test_sessions_created();
#endif
        FileReader single(path, direct, 2);
        check(!single.multi(), "default creates no session");
        check(single.multi_stats_json() == "null", "no multi counters on default path");
        options.weight_dirs = temp.path.string() + ";" + (temp.path / ".").string();
        FileReader primary_only(path, direct, 2, options);
        check(!primary_only.multi(), "primary-only list creates no session");
        WeightReadOptions inaccessible;
        inaccessible.weight_dirs = (path / "inaccessible").string();
        FileReader ignored(path, direct, 2, inaccessible);
        check(!ignored.multi(), "inaccessible directories create no session");
#ifdef STRIX_MFILE_CONTRACT_STUB
        check(strix_mfile_stub_opens() == opens, "no session open without secondary");
#elif defined(STRIX_HAVE_TIERSTREAM_MFILE)
        check(ts::MFile::test_sessions_created() == sessions, "no session constructed without secondary");
#endif
        exercise(single, primary_only, data);
        options.weight_dirs = (temp.path / "stripe").string();
        options.weight_verify = "always";
#ifdef STRIX_HAVE_TIERSTREAM_MFILE
        FileReader multi(path, direct, 2, options);
        check(multi.multi(), "stripe admitted");
        exercise(single, multi, data);
        const auto c = multi.multi_counters();
        check(c.locations == 2 && c.bytes[0] && c.bytes[1], "both locations served");
        check(c.verify_mode == SS_MFILE_VERIFY_ALWAYS && c.fallback_bytes == 0 && c.verify_fail == 0, "verification counters");
#else
        bool refused = false;
        try { FileReader multi(path, direct, 2, options); }
        catch (const std::invalid_argument&) { refused = true; }
        check(refused, "unsupported secondary refused");
#endif
    }
    std::cout << "FileReader CPU checks passed\n";
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
