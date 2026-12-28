// Host checks of the DeepSeek V4.1 CUDA decode's Engram reader thread (src/cuda/models/ds41/ds41_engram_io.hpp):
// a failed job is never lost when its records are used. The driver's protocol is replayed on a real file: a head
// step prefetches row 0 of the next token (one record batch per Engram layer), then the next window either reuses
// that row (matching token, rows 1..R-1 follow in a new job) or drops it (another token, the whole window is read).
// One layer of the prefetch reads past the end of the file. Matrix: failing layer first / intermediate / final,
// per-layer and staged (issue_all) jobs, row cache off / on, buffered / unbuffered reader, blocking / spin waits.
#include "../src/cuda/models/ds41/ds41_engram_io.hpp"

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace fs = std::filesystem;
using strix::ds41::FileReader;
using strix::ds41::cuda::EngramIoThread;

namespace {
constexpr std::size_t kRecord = 264, kLayers = 3, kCols = 2, kRows = 4;
constexpr std::uint8_t kStale = 0xFF;

void check(bool ok, const std::string& message) {
    if (!ok) throw std::runtime_error(message);
}

struct Temp {
    fs::path path = fs::current_path() / ("engram-io-test-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    Temp() { fs::create_directories(path); }
    ~Temp() {
        std::error_code ec;
        fs::remove_all(path, ec);
    }
};

struct Case {
    std::size_t fail_layer;
    bool staged, cache, direct, spin;
    [[nodiscard]] std::string name() const {
        return "fail layer " + std::to_string(fail_layer) + (staged ? " staged" : " per-layer") + (cache ? " cache" : " no-cache") +
               (direct ? " direct" : " buffered") + (spin ? " spin" : " block");
    }
};

// D.engram as the driver lays it out: layer li's rows [0, kRows) of kCols records each
struct Buffers {
    std::vector<std::uint8_t> bytes = std::vector<std::uint8_t>(kLayers * kRows * kCols * kRecord, kStale);
    std::uint8_t* row(std::size_t li, std::size_t r) { return bytes.data() + (li * kRows + r) * kCols * kRecord; }
};

// the record offset of (token, row r, layer li, column k): distinct records spread over the file
std::uint64_t record_offset(std::uint64_t token, std::size_t r, std::size_t li, std::size_t k, std::uint64_t file_size) {
    const std::uint64_t slots = file_size / kRecord;
    return ((token * 131U + r * 17U + li * 7U + k * 3U) % slots) * kRecord;
}

// one job: rows [r0, r1) of every layer into their rows of `buf`; `bad_layer` (< kLayers) reads beyond the end
void submit(EngramIoThread& io, Buffers& buf, std::uint64_t token, std::size_t r0, std::size_t r1, std::uint64_t file_size,
            std::size_t bad_layer = kLayers) {
    std::vector<std::vector<std::uint64_t>> offs(kLayers);
    std::vector<std::uint8_t*> outs(kLayers);
    for (std::size_t li = 0; li < kLayers; ++li) {
        outs[li] = buf.row(li, r0);
        for (std::size_t r = r0; r < r1; ++r)
            for (std::size_t k = 0; k < kCols; ++k)
                offs[li].push_back(li == bad_layer && r == r0 && k == kCols - 1U ? file_size + 4096U
                                                                                   : record_offset(token, r, li, k, file_size));
    }
    io.submit(std::move(offs), std::move(outs));
}

// every layer's rows [r0, r1) hold the records of `token`
bool rows_match(Buffers& buf, const std::vector<std::uint8_t>& data, std::uint64_t token, std::size_t r0, std::size_t r1) {
    for (std::size_t li = 0; li < kLayers; ++li)
        for (std::size_t r = r0; r < r1; ++r)
            for (std::size_t k = 0; k < kCols; ++k)
                if (std::memcmp(buf.row(li, r) + k * kRecord, data.data() + record_offset(token, r, li, k, data.size()), kRecord) != 0)
                    return false;
    return true;
}

template <class F>
bool throws(F&& f) {
    try {
        f();
    } catch (const std::exception&) {
        return true;
    }
    return false;
}

// a good job consumed as the step consumes it: every layer waited for in order, then the checked completion
void consume(EngramIoThread& io, bool spin) {
    for (std::uint32_t li = 0; li < kLayers; ++li) io.wait_layer(li, spin);
    io.wait_idle_checked();
}

void run(const Case& c, const fs::path& path, const std::vector<std::uint8_t>& data) {
    const std::string n = c.name();
    const std::uint64_t size = data.size();
    FileReader reader(path, c.direct, 2);
    std::uint64_t gate[kLayers + 1]{};
    EngramIoThread io(reader, c.cache ? 64U : 0U, c.staged, gate);
    constexpr std::uint64_t kWarm = 5, kPredicted = 11, kOther = 12;
    constexpr std::size_t R = 3;  // the verify window's rows
    {   // a good job first (fills the cache when on): the failure below is not the thread's first job
        Buffers buf;
        submit(io, buf, kWarm, 0, R, size);
        consume(io, c.spin);
        check(rows_match(buf, data, kWarm, 0, R), n + ": warm-up rows");
    }
    {   // matching multi-row verify after a failed prefetch: the reuse of row 0 must fail, never read stale bytes
        Buffers buf;
        submit(io, buf, kPredicted, 0, 1, size, c.fail_layer);  // the head step's prefetch of row 0
        check(throws([&] { io.wait_idle_checked(); }), n + ": failed prefetch reported where row 0 is reused");
        check(gate[1 + c.fail_layer] == UINT64_MAX, n + ": failed layer aborts the gate");
        check(throws([&] { io.wait_idle_checked(); }), n + ": the error stays until the next submit");
        // the old drain hid it: the plain drain is for discarded jobs only and stays non-throwing
        io.wait_idle();
        // after the failure the thread serves the retried window (no prefetch: every row read again)
        submit(io, buf, kPredicted, 0, R, size);
        consume(io, c.spin);
        check(rows_match(buf, data, kPredicted, 0, R), n + ": retried window rows");
    }
    {   // the R == 1 step that consumes the failed prefetch layer by layer fails, at the latest at its checked end
        Buffers buf;
        submit(io, buf, kPredicted, 0, 1, size, c.fail_layer);
        bool failed = false;
        for (std::uint32_t li = 0; li < kLayers && !failed; ++li) failed = throws([&] { io.wait_layer(li, c.spin); });
        check(failed, n + ": a layer wait of the failed prefetch reports it");
        check(throws([&] { io.wait_idle_checked(); }), n + ": checked end of the failed prefetch");
        submit(io, buf, kPredicted, 0, 1, size);
        consume(io, c.spin);
        check(rows_match(buf, data, kPredicted, 0, 1), n + ": next single row");
    }
    {   // mismatching token after a failed prefetch: the prefetch is dropped (plain drain) and the window reads every row
        Buffers buf;
        submit(io, buf, kPredicted, 0, 1, size, c.fail_layer);
        io.wait_idle();  // discarded job: its error is not the window's
        submit(io, buf, kOther, 0, R, size);
        consume(io, c.spin);
        check(rows_match(buf, data, kOther, 0, R), n + ": mismatch window rows");
    }
    {   // a good prefetch reused by a matching window: row 0 kept, rows 1..R-1 from the next job
        Buffers buf;
        submit(io, buf, kPredicted, 0, 1, size);
        io.wait_idle_checked();
        const auto previous = gate[0];
        submit(io, buf, kPredicted, 1, R, size);
        // Model the first gated verify window. No host wait_layer call
        // should be needed to release any layer of the new generation.
        check(gate[0] == previous + 1U, n + ": tail job advances the gate");
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
        for (std::size_t i = 1; i <= kLayers; ++i) {
            std::atomic_ref<std::uint64_t> ready(gate[i]);
            while (ready.load(std::memory_order_acquire) != gate[0]) {
                if (std::chrono::steady_clock::now() >= deadline)
                    throw std::runtime_error(n + ": timed out awaiting device gate " + std::to_string(i));
                std::this_thread::yield();
            }
        }
        check(rows_match(buf, data, kPredicted, 0, R), n + ": rows visible before host completion");
        io.wait_idle_checked();
        for (std::size_t i = 1; i <= kLayers; ++i)
            check(gate[i] == gate[0] && gate[0] > 1, n + ": all layers published the latest job");
        check(rows_match(buf, data, kPredicted, 0, R), n + ": reused row 0 and rows 1..R-1");
    }
}
}  // namespace

int main() try {
    Temp temp;
    std::vector<std::uint8_t> data((1U << 20) + 123);
    for (std::size_t i = 0; i < data.size(); ++i) data[i] = static_cast<std::uint8_t>((i * 73 + i / 4096) ^ (i >> 11));
    const auto path = temp.path / "engram.bin";
    {
        std::ofstream out(path, std::ios::binary);
        out.write(reinterpret_cast<const char*>(data.data()), static_cast<std::streamsize>(data.size()));
        check(static_cast<bool>(out), "write the test file");
    }
    {
        FileReader reader(path, false, 2);
        std::uint64_t gate[3]{};
        EngramIoThread io(reader, 8, false, gate);
        std::uint8_t first[kRecord]{}, late[kRecord]{};
        for (int pass = 0; pass < 2; ++pass) {
            io.submit_lookahead({4000}, first, {16384}, late);
            io.wait_layer(0, false);
            check(std::memcmp(first, data.data() + 4000, kRecord) == 0, "L1 lookahead");
            io.wait_layer(1, false);
            io.wait_idle_checked();
            check(std::memcmp(late, data.data() + 16384, kRecord) == 0, "L14 lookahead");
            check(gate[1] == gate[0] && gate[2] == gate[0], "paired lookahead generation");
        }
    }
    for (bool direct : {false, true}) {
        FileReader reader(path, direct, 2);
        std::vector<std::uint64_t> offsets;
        for (unsigned i = 0; i < 8192; ++i) offsets.push_back(4000 + (i % 1103) * 317);
        const std::size_t ends[] = {0, 4096, 4096, offsets.size()};
        std::vector<std::uint8_t> out(offsets.size() * kRecord);
        std::size_t next = 0;
        reader.read_records_queued_staged(offsets, kRecord, out.data(), ends, [&](std::size_t stage) {
            check(stage == next++, "wide stage order");
            for (auto i = stage ? ends[stage - 1] : 0U; i < ends[stage]; ++i)
                check(std::memcmp(out.data() + i * kRecord, data.data() + offsets[i], kRecord) == 0, "wide staged record");
        });
        check(next == 4, "wide empty stages");
    }
    std::size_t cases = 0;
    for (std::size_t fail_layer = 0; fail_layer < kLayers; ++fail_layer)
        for (bool staged : {false, true})
            for (bool cache : {false, true})
                for (bool direct : {false, true})
                    for (bool spin : {false, true}) {
                        run(Case{fail_layer, staged, cache, direct, spin}, path, data);
                        ++cases;
                    }
    {
        // Flat open-addressed CLOCK RowCache: cold insert ref=0, speculative commit-gating, and backshift-delete churn.
        FileReader reader(path, false, 2);
        EngramIoThread io(reader, 2U, false);
        std::uint8_t out[kRecord]{};
        auto read_one = [&](std::uint64_t off) {
            io.submit({{off}}, {out});
            io.wait_idle_checked();
            check(std::memcmp(out, data.data() + off, kRecord) == 0, "flat cache record bytes");
        };
        const std::uint64_t a = 0U, b = kRecord, c = 2U * kRecord, d = 3U * kRecord;
        read_one(a);
        read_one(b);
        read_one(a);
        read_one(b);  // a, b hot
        read_one(c);  // evicts a, inserts cold c (ref=0)
        read_one(b);  // b hot again
        read_one(d);  // must evict cold c, keeping hot b
        const auto s0 = io.cache_stats();
        read_one(b);
        const auto s1 = io.cache_stats();
        check(s1.hits == s0.hits + 1U && s1.misses == s0.misses, "EngramIoThread flat cache: hot b survived cold c");
        read_one(c);
        const auto s2 = io.cache_stats();
        check(s2.misses == s1.misses + 1U, "EngramIoThread flat cache: cold c evicted");

        // Speculative commit-gating: rejected drafts do not evict hot entries.
        EngramIoThread spec_io(reader, 4U, true);
        std::vector<std::uint8_t> buf0(4U * kRecord), buf1(4U * kRecord);
        const std::vector<std::uint64_t> hot0{0U, kRecord}, hot1{2U * kRecord, 3U * kRecord};
        spec_io.submit({hot0, hot1}, {buf0.data(), buf1.data()});
        spec_io.wait_idle_checked();
        spec_io.submit({hot0, hot1}, {buf0.data(), buf1.data()});
        spec_io.wait_idle_checked();
        const auto st_warm = spec_io.cache_stats();
        check(st_warm.entries == 4U && st_warm.evictions == 0U && st_warm.hits == 4U, "spec_io warm state");

        const std::vector<std::uint64_t> draft0{10U * kRecord, 11U * kRecord, 12U * kRecord, 13U * kRecord};
        const std::vector<std::uint64_t> draft1{20U * kRecord, 21U * kRecord, 22U * kRecord, 23U * kRecord};
        spec_io.submit_speculative({draft0, draft1}, {buf0.data(), buf1.data()}, /*token_stride=*/1U, 0U);
        spec_io.wait_idle_checked();
        check(spec_io.cache_stats().staged_spec_misses == 8U && spec_io.cache_stats().evictions == 0U,
              "spec_io staged misses without evicting hot entries");
        spec_io.commit_speculative(0U);
        check(spec_io.cache_stats().discarded_spec_misses == 8U && spec_io.cache_stats().evictions == 0U,
              "spec_io rejected drafts discarded");
        const auto st_before_hot = spec_io.cache_stats();
        spec_io.submit({hot0, hot1}, {buf0.data(), buf1.data()});
        spec_io.wait_idle_checked();
        check(spec_io.cache_stats().hits == st_before_hot.hits + 4U, "spec_io hot entries survived draft rejection");

        // Partial accept (kept = 1 -> accepts offset[0] of each layer = 2 rows, discards 6).
        spec_io.submit_speculative({draft0, draft1}, {buf0.data(), buf1.data()}, 1U, 0U);
        spec_io.wait_idle_checked();
        const auto st_pre_part = spec_io.cache_stats();
        spec_io.commit_speculative(1U);
        const auto st_post_part = spec_io.cache_stats();
        check(st_post_part.committed_inserts == st_pre_part.committed_inserts + 2U &&
                  st_post_part.discarded_spec_misses == st_pre_part.discarded_spec_misses + 6U,
              "spec_io partial commit admitted 2 and discarded 6");

        // Churn stress test: 2000 inserts into 16-slot flat open-addressed cache (exercises backshift delete).
        EngramIoThread churn_io(reader, 16U, false);
        std::vector<std::uint64_t> batch(32U);
        std::vector<std::uint8_t> bout(32U * kRecord);
        for (std::uint64_t step = 0; step < 64U; ++step) {
            for (std::size_t i = 0; i < 32U; ++i)
                batch[i] = ((step * 19U + i * 7U) % 512U) * kRecord;
            churn_io.submit({batch}, {bout.data()});
            churn_io.wait_idle_checked();
            for (std::size_t i = 0; i < 32U; ++i)
                check(std::memcmp(bout.data() + i * kRecord, data.data() + batch[i], kRecord) == 0,
                      "flat cache churn byte identity");
        }
        check(churn_io.cache_stats().evictions > 100U && churn_io.cache_stats().entries == 16U,
              "flat cache churn exercised evictions");
    }
    {
        // Persistent hot-set snapshot (STRXEHS1): EngramIoThread round-trip, dirty=0 no-op, corruption fallback,
        // and bidirectional cross-reader portability with strix::engram::RowReader (DS41 264 B e8m0_per32).
        const std::vector<strix::engram::Table> ds_tables{
            strix::engram::Table{4096U, 600U},
            strix::engram::Table{4096U + 600U * kRecord, 700U},
        };
        const auto snap_io = temp.path / "ds41_io_roundtrip.ehs";
        const auto snap_cross = temp.path / "ds41_cross_reader.ehs";

        std::vector<std::uint64_t> offs_l1, offs_l14;
        for (std::uint64_t i = 0U; i < 12U; ++i) {
            offs_l1.push_back(ds_tables[0].file_offset + (i * 11U) * kRecord);
            offs_l14.push_back(ds_tables[1].file_offset + (i * 13U) * kRecord);
        }
        const std::size_t kHotCount = offs_l1.size() + offs_l14.size();
        std::vector<std::uint8_t> out_l1(offs_l1.size() * kRecord), out_l14(offs_l14.size() * kRecord);

        // 1. EngramIoThread warm-up & auto-save on destructor.
        {
            FileReader reader(path, false, 2);
            strix::engram::SnapshotOptions sopts{.load_path = {}, .save_path = snap_io, .max_bytes = 4ULL << 20U};
            EngramIoThread io(reader, 128U, true, {}, ds_tables, sopts);
            // Submit twice so rows get hits >= 1 (score >= 1).
            io.submit({offs_l1, offs_l14}, {out_l1.data(), out_l14.data()});
            io.wait_idle_checked();
            io.submit({offs_l1, offs_l14}, {out_l1.data(), out_l14.data()});
            io.wait_idle_checked();
            // Add a 0-hit cold miss that must NOT be persisted.
            std::uint8_t cold_buf[kRecord]{};
            io.submit({{ds_tables[0].file_offset + 599U * kRecord}}, {cold_buf});
            io.wait_idle_checked();
        }
        check(fs::exists(snap_io), "EngramIoThread persisted snapshot on destructor");

        // 2. Fresh EngramIoThread auto-load -> 100% cache hits (0 misses) + dirty=0 no-op rewrite check.
        const auto old_time = fs::last_write_time(snap_io) - std::chrono::seconds(120);
        fs::last_write_time(snap_io, old_time);
        const auto mtime_before = fs::last_write_time(snap_io);
        {
            FileReader reader(path, false, 2);
            strix::engram::SnapshotOptions sopts{.load_path = snap_io, .save_path = snap_io, .max_bytes = 4ULL << 20U};
            EngramIoThread io(reader, 128U, true, {}, ds_tables, sopts);
            check(io.cache_stats().snapshot_loaded_entries == kHotCount && io.cache_stats().entries == kHotCount,
                  "EngramIoThread preloaded exact hot count (excluding 0-hit cold miss)");
            std::vector<std::uint8_t> got_l1(offs_l1.size() * kRecord, 0U);
            std::vector<std::uint8_t> got_l14(offs_l14.size() * kRecord, 0U);
            io.submit({offs_l1, offs_l14}, {got_l1.data(), got_l14.data()});
            io.wait_idle_checked();
            const auto st = io.cache_stats();
            check(st.hits == kHotCount && st.misses == 0U && got_l1 == out_l1 && got_l14 == out_l14,
                  "EngramIoThread snapshot reload served 100% cache hits with exact bytes");
        }
        check(fs::last_write_time(snap_io) == mtime_before,
              "EngramIoThread destructor skipped rewrite when dirty=0");

        // 3. Cross-reader portability: EngramIoThread snapshot -> strix::engram::RowReader!
        {
            strix::engram::ReaderOptions ro;
            ro.row_bytes = static_cast<std::uint32_t>(kRecord);
            ro.threads = 2U;
            ro.direct_io = false;
            ro.payload_cache_bytes = 256ULL << 10U;
            ro.disk_row_scale = strix::engram::RowScale::e8m0_per32;
            ro.snapshot = strix::engram::SnapshotOptions{.load_path = snap_io, .save_path = {},
                                                         .max_bytes = 4ULL << 20U};
            strix::engram::RowReader rr(path, ds_tables, ro);
            check(rr.stats().snapshot_loaded_entries == kHotCount,
                  "RowReader loaded snapshot written by CUDA EngramIoThread");
            std::vector<strix::engram::RowRequest> reqs;
            for (std::uint64_t i = 0U; i < 12U; ++i) {
                reqs.push_back({0U, i * 11U});
                reqs.push_back({1U, i * 13U});
            }
            std::vector<std::uint8_t> got(reqs.size() * kRecord, 0U);
            rr.read(reqs, got);
            const auto st = rr.stats();
            check(st.page_reads == 0U && st.payload_hits == kHotCount && st.payload_misses == 0U,
                  "RowReader served 100% hits from EngramIoThread snapshot");
            for (std::size_t i = 0U; i < 12U; ++i) {
                check(std::memcmp(got.data() + (2U * i) * kRecord, out_l1.data() + i * kRecord, kRecord) == 0 &&
                          std::memcmp(got.data() + (2U * i + 1U) * kRecord, out_l14.data() + i * kRecord, kRecord) == 0,
                      "RowReader bytes from EngramIoThread snapshot match bit-for-bit");
            }
        }

        // 4. Reverse cross-reader portability: strix::engram::RowReader snapshot -> EngramIoThread!
        {
            strix::engram::ReaderOptions ro;
            ro.row_bytes = static_cast<std::uint32_t>(kRecord);
            ro.threads = 2U;
            ro.direct_io = false;
            ro.payload_cache_bytes = 256ULL << 10U;
            ro.disk_row_scale = strix::engram::RowScale::e8m0_per32;
            ro.snapshot = strix::engram::SnapshotOptions{.load_path = {}, .save_path = snap_cross,
                                                         .max_bytes = 4ULL << 20U};
            strix::engram::RowReader rr(path, ds_tables, ro);
            std::vector<strix::engram::RowRequest> reqs;
            for (std::uint64_t i = 0U; i < 12U; ++i) {
                reqs.push_back({0U, i * 11U});
                reqs.push_back({1U, i * 13U});
            }
            std::vector<std::uint8_t> tmp_out(reqs.size() * kRecord);
            rr.read(reqs, tmp_out);
            rr.read(reqs, tmp_out);
        }
        {
            FileReader reader(path, false, 2);
            strix::engram::SnapshotOptions sopts{.load_path = snap_cross, .save_path = {}, .max_bytes = 4ULL << 20U};
            EngramIoThread io(reader, 128U, true, {}, ds_tables, sopts);
            check(io.cache_stats().snapshot_loaded_entries == kHotCount,
                  "EngramIoThread loaded snapshot written by RowReader");
            std::vector<std::uint8_t> got_l1(offs_l1.size() * kRecord, 0U);
            std::vector<std::uint8_t> got_l14(offs_l14.size() * kRecord, 0U);
            io.submit({offs_l1, offs_l14}, {got_l1.data(), got_l14.data()});
            io.wait_idle_checked();
            const auto st = io.cache_stats();
            check(st.hits == kHotCount && st.misses == 0U && got_l1 == out_l1 && got_l14 == out_l14,
                  "EngramIoThread served 100% hits with exact bytes from RowReader snapshot");
        }

        // 5. Corrupt snapshot graceful fallback in EngramIoThread (no throw, serves disk).
        {
            const auto bad_snap = temp.path / "ds41_corrupt.ehs";
            {
                std::ofstream out(bad_snap, std::ios::binary | std::ios::trunc);
                const char junk[96] = "STRXEHS1_CORRUPT_DATA";
                out.write(junk, sizeof(junk));
            }
            FileReader reader(path, false, 2);
            strix::engram::SnapshotOptions sopts{.load_path = bad_snap, .save_path = {}, .max_bytes = 4ULL << 20U};
            EngramIoThread io(reader, 64U, false, {}, ds_tables, sopts);
            check(io.cache_stats().snapshot_loaded_entries == 0U && io.cache_stats().entries == 0U,
                  "EngramIoThread gracefully ignored corrupt snapshot");
            std::uint8_t one[kRecord]{};
            io.submit({{offs_l1[0]}}, {one});
            io.wait_idle_checked();
            check(std::memcmp(one, out_l1.data(), kRecord) == 0,
                  "EngramIoThread serves exact disk bytes after ignoring corrupt snapshot");
        }
    }
    std::cout << "EngramIoThread checks passed (" << cases << " cases)\n";
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
