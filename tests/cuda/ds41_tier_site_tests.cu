// No model required. Two native-shape layers, distinct finite packed data,
// repeated IDs across rows, and fewer spare slots than cold demand.
#include "ds41_expert_streamer.hpp"
#include "strix/cuda/ds41_hot_residency.hpp"
#include "strix/cuda/ds41_tier_site.hpp"
#include "strix/ds41_hybrid_rot_lut.hpp"

#include <tierstream/ts.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>
#include <span>
#include <stdexcept>

namespace dc = strix::ds41::cuda;
namespace fs = std::filesystem;
namespace {
constexpr unsigned layers = 2, experts = 16, k = 6, max_rows = 6;
using Clock = std::chrono::steady_clock;

void require(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

struct Fixture {
    fs::path path = fs::temp_directory_path() / ("tier-site-" + std::to_string(Clock::now().time_since_epoch().count()) + ".gguf");
    ~Fixture() { std::error_code ec; fs::remove(path, ec); }
    void write() const {
        std::ofstream out(path, std::ios::binary);
        out.exceptions(std::ios::badbit | std::ios::failbit);
        const auto put = [&](auto value) { out.write(reinterpret_cast<const char*>(&value), sizeof(value)); };
        out.write("GGUF", 4);
        put(3U);
        put(std::uint64_t{3 * layers});
        put(std::uint64_t{0});
        dc::MoeShape shape;
        std::uint64_t offset = 0;
        for (unsigned l = 0; l < layers; ++l) {
            for (const std::string part : {"gate", "up", "down"}) {
                const auto name = "blk." + std::to_string(l) + ".ffn_" + part + "_exps.weight";
                const bool down = part == "down";
                put(std::uint64_t{name.size()});
                out << name;
                put(3U);
                put(std::uint64_t{down ? shape.inter : shape.hidden});
                put(std::uint64_t{down ? shape.hidden : shape.inter});
                put(std::uint64_t{experts});
                put(down ? 10U : 16U);
                put(offset);
                offset += experts * (down ? shape.down_expert_bytes() : shape.gate_expert_bytes());
            }
        }
        while (static_cast<std::streamoff>(out.tellp()) % 32) out.put(0);
        std::minstd_rand rng(173);
        for (unsigned l = 0; l < layers; ++l) {
            for (unsigned p = 0; p < 3; ++p) {
                std::vector<std::uint8_t> unit(p == 2 ? shape.down_expert_bytes() : shape.gate_expert_bytes());
                for (unsigned e = 0; e < experts; ++e) {
                    for (auto& byte : unit) byte = static_cast<std::uint8_t>(rng());
                    for (std::size_t i = 0; i < unit.size(); i += p == 2 ? 84 : 66) {
                        if (p == 2) {
                            unit[i + 81] = 0x18;
                            unit[i + 83] = 0x18;
                        } else unit[i + 1] = 0x10;
                    }
                    out.write(reinterpret_cast<const char*>(unit.data()), static_cast<std::streamsize>(unit.size()));
                }
            }
        }
        out.close();
    }
};

struct Output {
    std::vector<float> raw, combined;
    void compare(const Output& other) const {
        const auto same = [](const auto& a, const auto& b) {
            return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
        };
        require(same(raw, other.raw), "raw contribution mismatch");
        require(same(combined, other.combined), "combined output mismatch");
    }
};

struct Window {
    dc::Stream stream;
    dc::A8Buffer input;
    dc::DeviceBuffer<std::uint32_t> ids;
    dc::DeviceBuffer<float> weights, shared, raw, combined;
    dc::DeviceBuffer<std::uint8_t> scratch;  // the caller-owned MoE layer workspace TierSite::enqueue borrows
    std::size_t scratch_bytes;
    unsigned hidden;
    explicit Window(const dc::MoeShape& shape)
        : scratch_bytes(dc::moe_layer_workspace_bytes(max_rows, shape)), hidden(shape.hidden) {
        const unsigned width = hidden;
        scratch.resize(scratch_bytes);
        input.resize(max_rows, width);
        std::vector<std::int8_t> codes(max_rows * width);
        for (std::size_t i = 0; i < codes.size(); ++i) codes[i] = static_cast<std::int8_t>(int(i % 23) - 11);
        input.codes.upload(codes);
        input.deltas.upload(std::vector<float>(codes.size() / 32, 0.03125F));
        input.sums.zero();
        std::vector<float> w(max_rows * k);
        for (unsigned i = 0; i < w.size(); ++i) w[i] = float(i + 1) / 37;
        weights.upload(w);
        shared.upload(std::vector<float>(codes.size(), 0.125F));
        raw.resize(layers * k * codes.size());
        combined.resize(layers * codes.size());
        ids.resize(max_rows * k);
    }

    void route(unsigned rows, unsigned hits) {
        std::vector<std::uint32_t> h;
        for (unsigned r = 0; r < rows; ++r)
            for (unsigned i = 0; i < k; ++i) {
                const auto j = (i * 5 + r) % k;
                h.push_back((j < hits ? 0 : 8) + (j + r) % 8);
            }
        ids.upload(h);
    }

    void enqueue(dc::TierSite& site, unsigned rows, unsigned count = layers) {
        auto predict = [&](unsigned, unsigned, float*, std::uint32_t* pred, float*, cudaStream_t side) {
            STRIX_CUDA_CHECK(cudaMemcpyAsync(pred, ids.get(), rows * k * sizeof(unsigned), cudaMemcpyDeviceToDevice, side));
        };
        for (unsigned l = 0; l < count; ++l)
            site.enqueue(l, rows, std::span<std::uint8_t>(scratch.get(), scratch_bytes), input.view(), ids.get(), weights.get(), shared.get(), raw.get() + l * k * rows * hidden,
                         combined.get() + l * rows * hidden, {}, predict, stream.get());
    }
};

struct Graph {
    cudaGraphExec_t exec = nullptr;
    Graph(Window& w, dc::TierSite& site, unsigned rows) {
        STRIX_CUDA_CHECK(cudaStreamBeginCapture(w.stream.get(), cudaStreamCaptureModeThreadLocal));
        cudaGraph_t graph = nullptr;
        try { w.enqueue(site, rows); }
        catch (...) {
            (void)cudaStreamEndCapture(w.stream.get(), &graph);
            if (graph) (void)cudaGraphDestroy(graph);
            throw;
        }
        STRIX_CUDA_CHECK(cudaStreamEndCapture(w.stream.get(), &graph));
        const auto status = cudaGraphInstantiate(&exec, graph, 0);
        (void)cudaGraphDestroy(graph);
        STRIX_CUDA_CHECK(status);
    }
    ~Graph() { (void)cudaGraphExecDestroy(exec); }
};

Output run(Window& w, dc::TierSite& site, unsigned rows, unsigned hits, const Graph* graph, int timed = -1) {
    site.reset_cache();
    w.route(rows, hits);
    auto st = w.stream.get();
    STRIX_CUDA_CHECK(cudaMemsetAsync(w.raw.get(), 0xff, w.raw.size() * sizeof(float), st));
    w.stream.sync();
    const auto start = Clock::now();
    site.begin_token(st);
    try {
        if (graph) STRIX_CUDA_CHECK(cudaGraphLaunch(graph->exec, st));
        else w.enqueue(site, rows);
        site.finish_segments(st);
        w.stream.sync();
        site.end_token(rows);
    } catch (...) {
        site.abort_token();
        throw;
    }
    const double us = std::chrono::duration<double, std::micro>(Clock::now() - start).count();
    const auto timeline = site.collect();
    const auto& stats = site.stats();
    require(!stats.device_timeouts, "device timeout");
    if (!hits) require(stats.misses && stats.ring, "missing bank pressure");
    if (hits == k) require(!stats.misses, "expected all hits");
    if (timed >= 0) {
        double wait = 0, ready = 0;
        for (const auto& l : timeline) {
            require(l.gpu_demand_wait_us >= 0 && l.export_to_ready_us >= 0, "missing wait timeline");
            wait += l.gpu_demand_wait_us;
            ready += l.export_to_ready_us;
        }
        std::printf("sample arm=%d rows=%u misses=%u disk=%llu step_us=%.3f wait_us=%.3f export_ready_us=%.3f\n",
                    timed, rows, stats.misses, static_cast<unsigned long long>(stats.disk_reads), us, wait, ready);
    }
    Output result{w.raw.download(layers * k * rows * w.hidden), w.combined.download(layers * rows * w.hidden)};
    require(std::all_of(result.raw.begin(), result.raw.end(), [](float f) { return std::isfinite(f); }), "unwritten raw slot");
    require(std::any_of(result.raw.begin(), result.raw.end(), [](float f) { return f != 0; }), "empty output");
    return result;
}

void exercise(Window& w, const dc::GgufExpertReader& reader, dc::TierSiteOptions opts, bool bench) {
    dc::TierSite base(reader, opts);
    opts.hits_first = true;
    dc::TierSite split(reader, opts);
    for (unsigned rows = 1; rows <= max_rows; ++rows) {
        const bool predict = rows % 2 == 0 && !bench;
        for (auto* site : {&base, &split}) site->set_predict(predict ? k : 0);
        w.route(rows, 3);
        // Warm both JIT/table paths before capture.
        const auto reference = run(w, base, rows, 3, nullptr);
        reference.compare(run(w, split, rows, 3, nullptr));
        Graph a(w, base, rows), b(w, split, rows);
        for (unsigned hits : {0U, 1U, 3U, 5U, 6U}) {
            const auto off = run(w, base, rows, hits, &a);
            off.compare(run(w, split, rows, hits, &b));
            if (!hits && opts.pinned_units < experts) {
                require(split.stats().disk_reads > 0, "FILE tier was not exercised");
                if (!bench && rows == max_rows) std::printf("%s\n", split.tier3_json().c_str());
            }
        }
        if (bench && (rows == 1 || rows == max_rows)) {
            for (int repeat = 0; repeat < 4; ++repeat)
                for (int arm : {0, 1, 1, 0})
                    reference.compare(run(w, arm ? split : base, rows, 3, arm ? &b : &a, arm));
        }
    }
    std::printf("EXACT pinned=%u v1b3=%d R=1..6 eager+replay, all/mixed, raw and combined\n", opts.pinned_units, opts.moe_v1b3);
    // Simulate a failure after the first export, without a final segment.
    split.begin_token(w.stream.get());
    w.enqueue(split, 1, 1);
    split.abort_token();
    try { split.begin_token(w.stream.get()); }
    catch (const std::logic_error&) { return; }
    throw std::runtime_error("aborted site reused");
}

// End-to-end CUDA sm_120 verification of rot-lut275 / rot-lut325 / mixed rot-lut275_325 slots in TierSite
// (eager + CUDA Graph replay, hits + misses) and ExpertSweep (VRAM + pinned-RAM + file-tier), bit-exact
// against the CPU host reference strix::ds41::hybrid_rot_lut::routed_reference.
void exercise_rot_lut(const dc::GgufExpertReader& reader, dc::RoutedFormat fmt, const char* label) {
    dc::MoeShape shape = reader.shape();
    shape.format = fmt;
    shape.top_k = k;
    const std::uint64_t g_bytes = shape.gate_expert_bytes();
    const std::uint64_t d_bytes = shape.down_expert_bytes();
    if (fmt == dc::RoutedFormat::rot_lut275) {
        require(g_bytes == 4055040ULL && d_bytes == 4055040ULL && shape.expert_bytes() == 12165120ULL,
                "rot-lut275 DS41 exact expert byte count (12,165,120 B)");
    } else if (fmt == dc::RoutedFormat::rot_lut325) {
        require(g_bytes == 4792320ULL && d_bytes == 4792320ULL && shape.expert_bytes() == 14376960ULL,
                "rot-lut325 DS41 exact expert byte count (14,376,960 B)");
    } else if (fmt == dc::RoutedFormat::rot_lut225) {
        require(g_bytes == 3317760ULL && d_bytes == 3317760ULL && shape.expert_bytes() == 9953280ULL,
                "rot-lut225 DS41 exact expert byte count (9,953,280 B)");
    } else if (fmt == dc::RoutedFormat::rot_lut225_275) {
        require(g_bytes == 3317760ULL && d_bytes == 4055040ULL && shape.expert_bytes() == 10690560ULL,
                "rot-lut225+275 DS41 exact mixed expert byte count (10,690,560 B)");
    } else if (fmt == dc::RoutedFormat::rot_lut225_325) {
        require(g_bytes == 3317760ULL && d_bytes == 4792320ULL && shape.expert_bytes() == 11427840ULL,
                "rot-lut225+325 DS41 exact mixed expert byte count (11,427,840 B)");
    } else {
        require(g_bytes == 4055040ULL && d_bytes == 4792320ULL && shape.expert_bytes() == 12902400ULL,
                "rot-lut275+325 DS41 exact mixed expert byte count (12,902,400 B)");
    }

    // Build 4 distinct packed experts per part (fast synthetic fixture) and replicate across the 16 experts x 2 layers.
    const auto pack_one = [](unsigned bits, unsigned rows, unsigned cols, std::uint32_t seed) -> std::vector<std::uint8_t> {
        std::mt19937 rng(seed);
        std::normal_distribution<float> dist(0.0F, 0.08F);
        std::vector<float> w(std::size_t{rows} * cols);
        for (float& v : w) v = dist(rng);
        if (bits == 325U) {
            const auto img = strix::core::rot_lut325::pack({rows, cols, 1U}, w);
            const auto b = strix::core::rot_lut325::bytes(img);
            return {b.begin(), b.end()};
        }
        if (bits == 225U) {
            const auto img = strix::core::rot_lut225::pack({rows, cols, 1U}, w);
            const auto b = strix::core::rot_lut225::bytes(img);
            return {b.begin(), b.end()};
        }
        const auto img = strix::core::rot_lut275::pack({rows, cols, 1U}, w);
        const auto b = strix::core::rot_lut275::bytes(img);
        return {b.begin(), b.end()};
    };
    constexpr unsigned kProtos = 4U;
    std::vector<std::uint8_t> proto_g[kProtos], proto_u[kProtos], proto_d[kProtos];
    for (unsigned p = 0; p < kProtos; ++p) {
        proto_g[p] = pack_one(shape.gate_up_bits(), shape.inter, shape.hidden, 100U + p * 3U);
        proto_u[p] = pack_one(shape.gate_up_bits(), shape.inter, shape.hidden, 101U + p * 3U);
        proto_d[p] = pack_one(shape.down_bits(), shape.hidden, shape.inter, 102U + p * 3U);
    }

    const fs::path slot_path =
        fs::temp_directory_path() / ("tier-site-rotlut-" + std::string(label) + "-" +
                                     std::to_string(Clock::now().time_since_epoch().count()) + ".bin");
    struct Cleanup {
        fs::path p;
        ~Cleanup() { std::error_code ec; fs::remove(p, ec); }
    } cleanup{slot_path};

    std::vector<std::array<std::uint64_t, 3>> offsets(layers);
    std::vector<std::uint8_t> layer0_bank[3];
    for (int p = 0; p < 3; ++p) layer0_bank[p].resize(std::size_t{experts} * (p == 2 ? d_bytes : g_bytes));
    {
        std::ofstream out(slot_path, std::ios::binary);
        out.exceptions(std::ios::badbit | std::ios::failbit);
        std::uint64_t off = 0;
        auto align4k = [&] {
            while (off % 4096U != 0U) { out.put(0); ++off; }
        };
        for (unsigned l = 0; l < layers; ++l) {
            for (int part = 0; part < 3; ++part) {
                align4k();
                offsets[l][static_cast<std::size_t>(part)] = off;
                const std::uint64_t eb = part == 2 ? d_bytes : g_bytes;
                for (unsigned e = 0; e < experts; ++e) {
                    const unsigned idx = (l * 7U + e) % kProtos;
                    const auto& src = part == 0 ? proto_g[idx] : part == 1 ? proto_u[idx] : proto_d[idx];
                    out.write(reinterpret_cast<const char*>(src.data()), static_cast<std::streamsize>(src.size()));
                    if (l == 0U) std::memcpy(layer0_bank[part].data() + e * eb, src.data(), static_cast<std::size_t>(eb));
                    off += eb;
                }
            }
        }
        align4k();
        out.close();
    }

    dc::TierSiteOptions o;
    o.model = slot_path.string();
    o.layers = layers;
    o.max_rows = 4;
    o.split = 5;
    o.slots = 18;
    o.spare_slots = o.spare_target = o.host_spares = 2;
    o.device_bytes = o.host_bytes = 2ULL << 30;
    o.verify_hash = true;
    o.routed_format = fmt;
    o.rot_lut_layer_offsets = offsets;
    for (unsigned id = 0; id < 8; ++id)
        for (unsigned l = 0; l < layers; ++l) o.seed.push_back(l * experts + id);

    dc::TierSite site(reader, o);
    require(site.device_bytes() >= std::uint64_t{o.slots} * shape.expert_bytes() &&
                site.device_bytes() % shape.expert_bytes() == 0U,
            "rot-lut TierSite exact device_bytes");

    // Prepare F32 inputs, route ids, weights and shared outputs.
    const unsigned test_rows = 4U;
    std::mt19937 rng(4242U);
    std::normal_distribution<float> xdist(0.0F, 12.0F);
    std::vector<float> h_x(std::size_t{test_rows} * shape.hidden);
    for (float& v : h_x) v = xdist(rng);
    std::vector<std::uint32_t> h_ids;
    for (unsigned r = 0; r < test_rows; ++r)
        for (unsigned i = 0; i < k; ++i) h_ids.push_back((i < 3U ? 0U : 8U) + (i * 3U + r) % 8U);
    std::vector<float> h_wts(test_rows * k, 0.25F);
    std::vector<float> h_shared(std::size_t{test_rows} * shape.hidden, 0.125F);

    // CPU bit-exact reference for layer 0 (each expert in the container is a standalone 1-expert rot-lut image).
    std::vector<float> ref_raw0(std::size_t{test_rows} * k * shape.hidden);
    const std::array<std::uint32_t, 1> zero_id{0U};
    for (unsigned r = 0; r < test_rows; ++r) {
        const auto x_row = std::span<const float>(h_x).subspan(std::size_t{r} * shape.hidden, shape.hidden);
        for (unsigned slot = 0; slot < k; ++slot) {
            const unsigned e = h_ids[r * k + slot];
            const auto g_span = std::span<const std::uint8_t>(layer0_bank[0]).subspan(std::size_t{e} * g_bytes, static_cast<std::size_t>(g_bytes));
            const auto u_span = std::span<const std::uint8_t>(layer0_bank[1]).subspan(std::size_t{e} * g_bytes, static_cast<std::size_t>(g_bytes));
            const auto d_span = std::span<const std::uint8_t>(layer0_bank[2]).subspan(std::size_t{e} * d_bytes, static_cast<std::size_t>(d_bytes));
            const auto out_span = std::span<float>(ref_raw0).subspan(std::size_t{r * k + slot} * shape.hidden, shape.hidden);
            if (fmt == dc::RoutedFormat::rot_lut275) {
                strix::ds41::hybrid_rot_lut::routed_reference(
                    strix::core::rot_lut275::View::open(g_span), strix::core::rot_lut275::View::open(u_span),
                    strix::core::rot_lut275::View::open(d_span), x_row, 1U, zero_id, 1U, shape.limit, out_span);
            } else if (fmt == dc::RoutedFormat::rot_lut325) {
                strix::ds41::hybrid_rot_lut::routed_reference(
                    strix::core::rot_lut325::View::open(g_span), strix::core::rot_lut325::View::open(u_span),
                    strix::core::rot_lut325::View::open(d_span), x_row, 1U, zero_id, 1U, shape.limit, out_span);
            } else if (fmt == dc::RoutedFormat::rot_lut225) {
                strix::ds41::hybrid_rot_lut::routed_reference(
                    strix::core::rot_lut225::View::open(g_span), strix::core::rot_lut225::View::open(u_span),
                    strix::core::rot_lut225::View::open(d_span), x_row, 1U, zero_id, 1U, shape.limit, out_span);
            } else if (fmt == dc::RoutedFormat::rot_lut225_275) {
                strix::ds41::hybrid_rot_lut::routed_reference(
                    strix::core::rot_lut225::View::open(g_span), strix::core::rot_lut225::View::open(u_span),
                    strix::core::rot_lut275::View::open(d_span), x_row, 1U, zero_id, 1U, shape.limit, out_span);
            } else if (fmt == dc::RoutedFormat::rot_lut225_325) {
                strix::ds41::hybrid_rot_lut::routed_reference(
                    strix::core::rot_lut225::View::open(g_span), strix::core::rot_lut225::View::open(u_span),
                    strix::core::rot_lut325::View::open(d_span), x_row, 1U, zero_id, 1U, shape.limit, out_span);
            } else {
                strix::ds41::hybrid_rot_lut::routed_reference(
                    strix::core::rot_lut275::View::open(g_span), strix::core::rot_lut275::View::open(u_span),
                    strix::core::rot_lut325::View::open(d_span), x_row, 1U, zero_id, 1U, shape.limit, out_span);
            }
        }
    }

    dc::Stream stream;
    dc::DeviceBuffer<float> d_x(h_x.size()), d_wts(h_wts.size()), d_shared(h_shared.size());
    dc::DeviceBuffer<float> d_raw(std::size_t{layers} * test_rows * k * shape.hidden);
    dc::DeviceBuffer<float> d_y(std::size_t{layers} * test_rows * shape.hidden);
    dc::DeviceBuffer<std::uint32_t> d_ids(h_ids.size());
    dc::DeviceBuffer<std::uint8_t> d_ws(dc::moe_layer_workspace_bytes(o.max_rows, shape));
    d_x.upload(h_x);
    d_wts.upload(h_wts);
    d_shared.upload(h_shared);
    d_ids.upload(h_ids);

    // Run TierSite eager (R=1 and R=4) + CUDA Graph capture/replay (R=4).
    const auto run_tier = [&](dc::TierSite& active, unsigned rows, bool use_graph, bool prompt = false) {
        d_raw.zero();
        d_y.zero();
        cudaGraphExec_t exec = nullptr;
        if (use_graph) {
            STRIX_CUDA_CHECK(cudaStreamBeginCapture(stream.get(), cudaStreamCaptureModeThreadLocal));
            cudaGraph_t graph = nullptr;
            for (unsigned l = 0; l < layers; ++l)
                active.enqueue(l, rows, {d_ws.get(), d_ws.size()}, dc::A8Rows{}, d_ids.get(), d_wts.get(), d_shared.get(),
                             d_raw.get() + std::size_t{l} * rows * k * shape.hidden,
                             d_y.get() + std::size_t{l} * rows * shape.hidden, {}, {}, stream.get(),
                             nullptr, nullptr, nullptr, nullptr, nullptr, d_x.get());
            STRIX_CUDA_CHECK(cudaStreamEndCapture(stream.get(), &graph));
            STRIX_CUDA_CHECK(cudaGraphInstantiate(&exec, graph, 0));
            STRIX_CUDA_CHECK(cudaGraphDestroy(graph));
        }
        if (!prompt) active.begin_token(stream.get());
        if (use_graph) {
            STRIX_CUDA_CHECK(cudaGraphLaunch(exec, stream.get()));
        } else {
            for (unsigned l = 0; l < layers; ++l)
                active.enqueue(l, rows, {d_ws.get(), d_ws.size()}, dc::A8Rows{}, d_ids.get(), d_wts.get(), d_shared.get(),
                             d_raw.get() + std::size_t{l} * rows * k * shape.hidden,
                             d_y.get() + std::size_t{l} * rows * shape.hidden, {}, {}, stream.get(),
                             nullptr, nullptr, nullptr, nullptr, nullptr, d_x.get(), prompt);
        }
        if (!prompt) active.finish_segments(stream.get());
        STRIX_CUDA_CHECK(cudaStreamSynchronize(stream.get()));
        if (!prompt) active.end_token(rows);
        if (exec) STRIX_CUDA_CHECK(cudaGraphExecDestroy(exec));
        const auto got_raw = d_raw.download(std::size_t{rows} * k * shape.hidden);
        require(std::memcmp(got_raw.data(), ref_raw0.data(), got_raw.size() * sizeof(float)) == 0,
                "rot-lut TierSite raw output must match CPU routed_reference bit for bit");
    };
    run_tier(site, 1U, false);
    run_tier(site, test_rows, false);
    run_tier(site, test_rows, true);

    if (fmt == dc::RoutedFormat::rot_lut275_325 && dc::TierSite::can_disk_tier()) {
        // A checked pack in physical name order, with two distinct slot geometries.
        namespace wei = strix::weight;
        namespace hy = wei::hybrid_rot_lut;
        namespace rl = wei::rot_lut;
        const auto pack_path = slot_path.string() + ".rotlut-pack";
        Cleanup pack_cleanup{pack_path};
        std::vector<std::string> names;
        for (unsigned l = 0; l < layers; ++l)
            for (unsigned e = 0; e < experts; ++e)
                for (unsigned w = 1; w <= 3; ++w)
                    names.push_back("layers." + std::to_string(l) + ".ffn.experts." + std::to_string(e) +
                                    ".w" + std::to_string(w) + ".weight");
        std::sort(names.begin(), names.end());
        const std::vector<std::string_view> views(names.begin(), names.end());
        wei::Digest256 checkpoint{};
        checkpoint.bytes.fill(17);
        wei::LowbitPackWriter writer(checkpoint, pack_path, views, wei::PackVersion::checked);
        const auto wide = pack_one(325U, shape.inter, shape.hidden, 213U);
        for (const auto& name : names) {
            const auto part = strix::ds41::hybrid_rot_lut::parse_routed(name).value();
            const auto idx = (part.layer * 7U + part.expert) % kProtos;
            const bool down = part.matrix == 2;
            const unsigned bits = down || part.layer ? 325U : 275U;
            const auto& data = down ? proto_d[idx] : part.layer ? wide : part.matrix ? proto_u[idx] : proto_g[idx];
            writer.add(name, rl::storage_of(bits), down ? shape.hidden : shape.inter, down ? shape.inter : shape.hidden,
                       checkpoint, data, std::nullopt, {"routed-expert", std::string(rl::identity_of(bits)), {}});
        }
        if (const auto status = writer.finish(); !status) throw std::runtime_error(status.detail);
        hy::Request request;
        request.pack = pack_path;
        request.checkpoint = checkpoint;
        request.tier = hy::Tier::turbo;
        request.routed = request.routed275 = true;
        dc::TierSiteOptions pack = o;
        pack.rot_lut_layer_offsets.clear();
        pack.routed_overlay = std::make_shared<hy::Overlay>(
            hy::Overlay::probe(strix::ds41::hybrid_rot_lut::kRoutedFamily, request));
        pack.prompt_rows = test_rows;
        pack.pinned_units = 4;
        const dc::TierPackPlan plan(*pack.routed_overlay, shape, layers);
        require(plan.groups.size() == 2, "one arena per pair geometry");
        dc::TierSite mapped(shape, pack, plan);
        run_tier(mapped, 1U, false);
        run_tier(mapped, 1U, false, true);
        // Repeat the window before entering graph decode. Each arena has
        // eight usable slots, enough for the six-ID single-row union.
        run_tier(mapped, 1U, false, true);
        run_tier(mapped, test_rows, true);
        const auto timeline = mapped.collect();
        require(timeline.size() == layers && mapped.stats().disk_reads > 0, "pack file demand and layer order");
    }

    // Run ExpertSweep on layer 0 mixing TierSite VRAM hits + pinned host hits + file-tier reads.
    strix::ds41::FileReader file(slot_path.string());
    dc::detail::ExpertSweep sweep(shape, test_rows, 4U);
    dc::detail::PinnedBytes pin_g(g_bytes), pin_u(g_bytes), pin_d(d_bytes);
    std::memcpy(pin_g.get(), layer0_bank[0].data() + 9U * g_bytes, static_cast<std::size_t>(g_bytes));
    std::memcpy(pin_u.get(), layer0_bank[1].data() + 9U * g_bytes, static_cast<std::size_t>(g_bytes));
    std::memcpy(pin_d.get(), layer0_bank[2].data() + 9U * d_bytes, static_cast<std::size_t>(d_bytes));
    std::vector<float> sweep_raw(std::size_t{test_rows} * k * shape.hidden);
    site.with_prompt_experts([&](const std::vector<dc::ExpertWeights>& all_res) {
        std::vector<dc::ExpertWeights> layer0_res(all_res.begin(), all_res.begin() + experts);
        if (!layer0_res[9].gate) {
            layer0_res[9].host_gate = pin_g.get();
            layer0_res[9].host_up = pin_u.get();
            layer0_res[9].host_down = pin_d.get();
        }
        d_raw.zero();
        d_y.zero();
        dc::MoeLayerView lv;
        lv.shape = shape;
        lv.rows = test_rows;
        lv.split = o.split;
        lv.x_f32 = d_x.get();
        lv.ids = d_ids.get();
        lv.route_weights = d_wts.get();
        lv.shared = d_shared.get();
        lv.raw = d_raw.get();
        lv.y = d_y.get();
        lv.workspace = d_ws.get();
        lv.capacity = o.max_rows;
        sweep.enqueue(lv, file, offsets[0].data(), layer0_res, nullptr, stream.get());
        STRIX_CUDA_CHECK(cudaStreamSynchronize(stream.get()));
        sweep_raw = d_raw.download(std::size_t{test_rows} * k * shape.hidden);
    });
    require(std::memcmp(sweep_raw.data(), ref_raw0.data(), sweep_raw.size() * sizeof(float)) == 0,
            "rot-lut ExpertSweep (VRAM+pinned+file) raw output must match CPU routed_reference bit for bit");
    std::printf("EXACT rot-lut (%s): TierSite (R=1, R=4 eager+graph) & ExpertSweep (VRAM+pinned+file) bitwise == CPU ref\n", label);
}
// A real direct-I/O descriptor with a smaller expert count. Six persistent
// slots force the 16-expert prompt through both halves of the ring repeatedly.
void exercise_native() {
    constexpr unsigned rows = 704, H = 5120, I = 2304, plane = H*I/2;
    dc::MoeShape shape{H, I, experts, k, 10.f, dc::RoutedFormat::native_mxfp4};
    require(shape.expert_bytes() == 18800640, "native unit bytes");
    Fixture file;
    {
        std::ofstream out(file.path, std::ios::binary);
        out.exceptions(std::ios::badbit | std::ios::failbit);
        std::vector<unsigned char> unit(shape.expert_bytes());
        unit[0] = unit[plane] = unit[2*plane] = 2;  // +1 at (0,0)
        std::fill(unit.begin()+3*plane, unit.end(), 127);
        for (unsigned e = 0; e < 2*experts; ++e) {
            unit[3*plane + H*I/32] = static_cast<unsigned char>(119+e%experts);
            out.write(reinterpret_cast<const char*>(unit.data()), unit.size());
        }
    }
    const auto json = std::string(R"({"schema":"strix-stream/desc-v1","engine":"ds41","unit_align":256,"sources":[{"path":")")
        + file.path.generic_string() + R"(","align":4096}],"layers":[{"index":0,"kind":"moe","n_units":16,"top_k":6,)"
        R"("parts":[{"name":"expert","source":0,"format":"x-ds41-mxfp4-e8m0","offset":0,"stride":18800640,"bytes":18800640}]},)"
        R"({"index":1,"kind":"moe","n_units":16,"top_k":6,"parts":[{"name":"expert","source":0,)"
        R"("format":"x-ds41-mxfp4-e8m0","offset":300810240,"stride":18800640,"bytes":18800640}]}]})";
    ts_desc* parsed = nullptr;
    if (ts_desc_from_json(json.data(), json.size(), &parsed) != TS_OK) throw std::runtime_error(ts_last_error());
    std::unique_ptr<ts_desc, decltype(&ts_desc_free)> descriptor(parsed, ts_desc_free);
    dc::TierSiteOptions opts;
    opts.layers = 2;
    opts.max_rows = max_rows;
    opts.prompt_rows = rows;
    opts.slots = 8;
    opts.spare_slots = opts.spare_target = opts.host_spares = 2;
    opts.pinned_units = 2;
    opts.device_bytes = 3ULL << 30;
    opts.host_bytes = 1ULL << 30;
    opts.hits_first = true;
    std::vector<std::vector<float>> samples;
    std::vector<float> reference;
    dc::Stream stream;
    dc::DeviceBuffer<float> x, weights, shared, raw, y;
    dc::DeviceBuffer<unsigned> ids;
    dc::DeviceBuffer<std::uint8_t> workspace;
    x.upload(std::vector<float>(rows*H, 1.f));
    weights.upload(std::vector<float>(rows*k, 1.f));
    shared.upload(std::vector<float>(rows*H, 0.f));
    raw.resize(rows*k*H);
    y.resize(rows*H);
    workspace.resize(dc::moe_layer_workspace_bytes(rows, shape));
    std::vector<unsigned> route(rows*k);
    for (unsigned i = 0; i < route.size(); ++i) route[i] = (5*i)%experts;
    ids.upload(route);
    for (bool split : {false, true}) {
        opts.ooo_subset = split;
        unsigned sample = 0;
        opts.marginal_shadow = !split;
        opts.seed_heat.assign(layers * experts, 7);
        dc::TierSite site(parsed, shape, opts);
        for (unsigned n : {1U, rows, 4U, 6U}) {
            const bool prompt = n == rows;
            if (!prompt) site.begin_token(stream.get());
            for (unsigned l = 0; l < opts.layers; ++l) {
                site.enqueue(l, n, {workspace.get(), workspace.size()}, {}, ids.get(), weights.get(), shared.get(),
                             raw.get(), y.get(), {}, {}, stream.get(), nullptr, nullptr, nullptr, nullptr, nullptr, x.get(), prompt);
                stream.sync();
                const auto result = raw.download(n*k*H);
                if (prompt && !split) reference = result;
                for (const auto& data : {result, y.download(n*H)}) {
                    if (!split) samples.push_back(data);
                    else {
                        const auto& expected = samples.at(sample++);
                        require(expected.size() == data.size() &&
                                std::memcmp(data.data(), expected.data(), data.size()*sizeof(float)) == 0,
                                "native subset raw or combine changed bits");
                    }
                }
                for (unsigned i = 0; i < n*k; ++i) {
                    float ref = std::ldexp(1.f/(1.f+std::exp(-1.f)), int(route[i])-8);
                    require(std::abs(result[i*H]-ref) < ref*1.e-5f, "native routed contribution mismatch");
                }
            }
            if (!prompt) site.finish_segments(stream.get());
            stream.sync();
            if (!prompt) site.end_token(n);
            if (!prompt && !split && site.marginal_shadow() && n >= 4) {
                const auto& shadow = *site.marginal_shadow();
                require(shadow.rows == n && shadow.cold[3] == 0, "repeated IDs charged twice");
            }
        }
        if (!split) {
            auto counts = site.residency_heat();
            std::vector<std::uint64_t> expected(layers * experts, 7);
            for (unsigned l = 0; l < layers; ++l)
                for (auto n : {1U, 4U, 6U})
                    for (unsigned i = 0; i < n * k; ++i) ++expected[l * experts + route[i]];
            require(counts == expected, "decode heat by physical ID");
        }
    }
    opts.seed_heat.clear();
    opts.marginal_shadow = false;
    opts.ooo_subset = false;
    opts.layer_span = strix::exec::SpanPolicy::native_file();
    opts.slots = 14;
    opts.spare_slots = opts.spare_target = 8;
    opts.disk_prefetch = true;
    opts.disk_queue = 4;
    opts.disk_landings = 8;
    dc::TierSite span(parsed, shape, opts);
    opts.disk_prefetch = false;
    opts.disk_queue = 0;
    opts.disk_landings = 0;
    const auto warm = span.residency();
    for (unsigned l = 0; l < opts.layers; ++l)
        span.enqueue(l, rows, {workspace.get(), workspace.size()}, {}, ids.get(), weights.get(), shared.get(),
                     raw.get(), y.get(), {}, {}, stream.get(), nullptr, nullptr, nullptr, nullptr, nullptr, x.get(), true);
    stream.sync();
    const auto actual = raw.download(rows*k*H);
    require(!std::memcmp(actual.data(), reference.data(), actual.size()*sizeof(float)), "native span differs from grouped prompt");
    const auto after = span.residency();
    for (auto e : warm) require(std::find(after.begin(), after.end(), e) != after.end(), "span evicted warm expert");
    require(span.tier3_json().find("\"prompt_prefetches\":1") != std::string::npos, "missing span lookahead");
    // With no decode predictions, prompt promotions must stay out of the first delta.
    span.begin_token(stream.get());
    for (unsigned l = 0; l < opts.layers; ++l)
        span.enqueue(l, 1, {workspace.get(), workspace.size()}, {}, ids.get(), weights.get(), shared.get(),
                     raw.get(), y.get(), {}, {}, stream.get(), nullptr, nullptr, nullptr, nullptr, nullptr, x.get());
    span.finish_segments(stream.get());
    stream.sync();
    span.end_token();
    (void)span.collect();
    require(span.stats().landing_promoted == 0, "prompt landings billed to decode");
    opts.slots = opts.spare_slots + experts;
    for (unsigned e = 0; e < experts; ++e) opts.seed.push_back(experts + e);
    dc::TierSite covered(parsed, shape, opts);
    for (unsigned l = 0; l < opts.layers; ++l)
        covered.enqueue(l, rows, {workspace.get(), workspace.size()}, {}, ids.get(), weights.get(), shared.get(),
                        raw.get(), y.get(), {}, {}, stream.get(), nullptr, nullptr, nullptr, nullptr, nullptr, x.get(), true);
    stream.sync();
    const auto direct = raw.download(rows*k*H);
    require(!std::memcmp(direct.data(), reference.data(), direct.size()*sizeof(float)), "resident span differs from grouped prompt");
    cudaDeviceProp props{};
    int device = 0;
    STRIX_CUDA_CHECK(cudaGetDevice(&device));
    STRIX_CUDA_CHECK(cudaGetDeviceProperties(&props, device));
    if (props.major == 12 && props.minor == 0) {
        constexpr unsigned packed_rows = 1153;
        opts.prompt_rows = packed_rows;
        x.resize(packed_rows*H);
        x.upload(std::vector<float>(packed_rows*H, 1.f));
        weights.resize(packed_rows*k);
        weights.upload(std::vector<float>(packed_rows*k, 1.f));
        shared.resize(packed_rows*H);
        shared.zero();
        raw.resize(packed_rows*k*H);
        y.resize(packed_rows*H);
        workspace.resize(dc::moe_layer_workspace_bytes(packed_rows, shape));
        route.resize(packed_rows*k);
        ids.resize(packed_rows*k);
        // Force one group across the 1024-row scratch boundary, with an
        // uneven tail and a different contribution order on every row.
        for (unsigned i = 0; i < route.size(); ++i) route[i] = (i + i/k) % k;
        ids.upload(route);
        opts.seed.clear();
        opts.spare_slots = opts.spare_target = 24;
        opts.slots = 30;
        const auto packed = [&](bool tiled) {
            auto config = opts;
            if (!tiled) config.layer_span = {};
            dc::TierSite fast(parsed, shape, config);
            raw.zero();
            fast.enqueue(0, packed_rows, {workspace.get(), workspace.size()}, {}, ids.get(), weights.get(), shared.get(),
                         raw.get(), y.get(), {}, {}, stream.get(), nullptr, nullptr, nullptr, nullptr, nullptr, x.get(), true);
            stream.sync();
            return raw.download();
        };
        for (bool fast_mode : {false, true}) {
            opts.native_mxfp4_fast = fast_mode;
            const auto full = packed(false);
            const auto tiled = packed(true);
            require(full.front() != 0.f && full.back() == 0.f && full[(packed_rows*k-1)*H] != 0.f &&
                    !std::memcmp(full.data(), tiled.data(), full.size()*sizeof(float)), "route tile changed contributions");
        }
    }
    // Verify zero-sync 2-tier (VRAM + mapped pinned DDR5) subset mode:
    // eager + CUDA Graph capture/replay must match DG reference bit-for-bit,
    // and collect() must report exact VRAM miss counts.
    {
        auto gopts = opts;
        gopts.ooo_subset = true;
        gopts.native_mxfp4_fast = false;
        gopts.pinned_units = 0xFFFFFFFFU;  // all non-VRAM experts in mapped pinned DDR5
        gopts.marginal_shadow = false;
        gopts.seed_heat.clear();
        gopts.layer_span = {};
        gopts.disk_prefetch = false;
        gopts.disk_queue = 0;
        gopts.disk_landings = 0;
        gopts.slots = 8;
        gopts.spare_slots = gopts.spare_target = gopts.host_spares = 2;
        gopts.prompt_rows = rows;
        gopts.max_rows = max_rows;
        std::vector<unsigned> restore_route(rows * k);
        for (unsigned i = 0; i < restore_route.size(); ++i) restore_route[i] = (5 * i) % experts;
        ids.upload(restore_route);
        dc::TierSite gsite(parsed, shape, gopts);
        const unsigned gr = 4U;
        // Capture full multi-layer decode graph (impossible with blocking cudaEventSynchronize).
        cudaGraph_t graph = nullptr;
        cudaGraphExec_t exec = nullptr;
        STRIX_CUDA_CHECK(cudaStreamBeginCapture(stream.get(), cudaStreamCaptureModeThreadLocal));
        for (unsigned l = 0; l < gopts.layers; ++l)
            gsite.enqueue(l, gr, {workspace.get(), workspace.size()}, {}, ids.get(), weights.get(), shared.get(),
                          raw.get(), y.get(), {}, {}, stream.get(), nullptr, nullptr, nullptr, nullptr, nullptr, x.get(), false);
        STRIX_CUDA_CHECK(cudaStreamEndCapture(stream.get(), &graph));
        STRIX_CUDA_CHECK(cudaGraphInstantiate(&exec, graph, 0));
        STRIX_CUDA_CHECK(cudaGraphDestroy(graph));

        raw.zero();
        y.zero();
        gsite.begin_token(stream.get());
        STRIX_CUDA_CHECK(cudaGraphLaunch(exec, stream.get()));
        gsite.finish_segments(stream.get());
        stream.sync();
        gsite.end_token(gr);
        const auto timeline = gsite.collect();
        require(timeline.size() == gopts.layers && gsite.stats().lookups > 0U && gsite.stats().misses > 0U,
                "zero-sync graph subset stats missing");
        const auto got_raw = raw.download(gr * k * H);
        const auto got_y = y.download(gr * H);
        // Samples index: n=1 (2 layers * 2), n=rows (2 layers * 2), n=4 layer 1 is sample index 10/11.
        const auto& exp_raw = samples.at(10);
        const auto& exp_y = samples.at(11);
        require(exp_raw.size() == got_raw.size() &&
                std::memcmp(exp_raw.data(), got_raw.data(), exp_raw.size() * sizeof(float)) == 0,
                "zero-sync CUDA Graph native subset raw mismatch");
        require(exp_y.size() == got_y.size() &&
                std::memcmp(exp_y.data(), got_y.data(), exp_y.size() * sizeof(float)) == 0,
                "zero-sync CUDA Graph native subset combine mismatch");
        STRIX_CUDA_CHECK(cudaGraphExecDestroy(exec));
        if (dc::TierSite::can_reset_cache()) {
            gsite.reset_cache();
            gsite.begin_token(stream.get());
            for (unsigned l = 0; l < gopts.layers; ++l)
                gsite.enqueue(l, 1U, {workspace.get(), workspace.size()}, {}, ids.get(), weights.get(), shared.get(),
                              raw.get(), y.get(), {}, {}, stream.get(), nullptr, nullptr, nullptr, nullptr, nullptr, x.get(), false);
            gsite.finish_segments(stream.get());
            stream.sync();
            gsite.end_token(1U);
            const auto r1_raw = raw.download(k * H);
            require(std::memcmp(samples.at(2).data(), r1_raw.data(), r1_raw.size() * sizeof(float)) == 0,
                    "zero-sync native subset reset_cache mismatch");
        }
    }
    // Single-row cold-miss path with disk landings and hits_first=false (exercises
    // early gate+up projection and device-side physical slot resolution when STRIX_EARLY_GATE_UP=1).
    {
        dc::TierSiteOptions eopts = opts;
        eopts.ooo_subset = false;
        eopts.hits_first = false;
        eopts.native_mxfp4_fast = false;
        eopts.marginal_shadow = false;
        eopts.layer_span = {};
        eopts.slots = 8;
        eopts.spare_slots = eopts.spare_target = 2;
        eopts.host_spares = 2;
        eopts.pinned_units = 2;
        eopts.host_bytes = 1ULL << 30;
        eopts.disk_prefetch = true;
        eopts.disk_queue = 4;
        eopts.disk_landings = 8;
        dc::TierSite esite(parsed, shape, eopts);
        esite.begin_token(stream.get());
        for (unsigned l = 0; l < eopts.layers; ++l) {
            raw.zero();
            y.zero();
            esite.enqueue(l, 1U, {workspace.get(), workspace.size()}, {}, ids.get(), weights.get(), shared.get(),
                          raw.get(), y.get(), {}, {}, stream.get(), nullptr, nullptr, nullptr, nullptr, nullptr, x.get(), false);
            stream.sync();
            const auto got_raw = raw.download(k * H);
            const auto got_y = y.download(H);
            const auto& exp_raw = samples.at(l * 2U);
            const auto& exp_y = samples.at(l * 2U + 1U);
            require(std::memcmp(exp_raw.data(), got_raw.data(), exp_raw.size() * sizeof(float)) == 0,
                    "native early-eligible single-row raw mismatch");
            require(std::memcmp(exp_y.data(), got_y.data(), exp_y.size() * sizeof(float)) == 0,
                    "native early-eligible single-row combine mismatch");
        }
        esite.finish_segments(stream.get());
        stream.sync();
        esite.end_token(1U);
    }
    std::puts("native MXFP4 direct-I/O decode, grouped prompt, zero-sync graph and bitwise span passed");
}

void bench_native_subsets() {
    constexpr unsigned bench_layers = 8, bench_experts = 16, H = 5120, I = 2304, plane = H * I / 2;
    dc::MoeShape shape{H, I, bench_experts, k, 10.f, dc::RoutedFormat::native_mxfp4};
    Fixture file;
    {
        std::ofstream out(file.path, std::ios::binary);
        out.exceptions(std::ios::badbit | std::ios::failbit);
        std::vector<unsigned char> unit(shape.expert_bytes());
        unit[0] = unit[plane] = unit[2 * plane] = 2;
        std::fill(unit.begin() + 3 * plane, unit.end(), 127);
        for (unsigned e = 0; e < bench_experts; ++e) {
            unit[3 * plane + H * I / 32] = static_cast<unsigned char>(119 + e % bench_experts);
            out.write(reinterpret_cast<const char*>(unit.data()), unit.size());
        }
    }
    std::string json = std::string(R"({"schema":"strix-stream/desc-v1","engine":"ds41","unit_align":256,"sources":[{"path":")")
        + file.path.generic_string() + R"(","align":4096}],"layers":[)";
    for (unsigned l = 0; l < bench_layers; ++l) {
        if (l) json += ",";
        json += R"({"index":)" + std::to_string(l)
            + R"(,"kind":"moe","n_units":16,"top_k":6,"parts":[{"name":"expert","source":0,"format":"x-ds41-mxfp4-e8m0","offset":0,"stride":18800640,"bytes":18800640}]})";
    }
    json += "]}";
    ts_desc* parsed = nullptr;
    if (ts_desc_from_json(json.data(), json.size(), &parsed) != TS_OK) throw std::runtime_error(ts_last_error());
    std::unique_ptr<ts_desc, decltype(&ts_desc_free)> descriptor(parsed, ts_desc_free);

    dc::TierSiteOptions opts;
    opts.layers = bench_layers;
    opts.max_rows = 4;
    opts.slots = bench_layers * bench_experts;  // 126 VRAM residents + 2 mapped pinned experts
    opts.spare_slots = opts.spare_target = opts.host_spares = 2;
    opts.pinned_units = 0xFFFFFFFFU;
    opts.device_bytes = 4ULL << 30;
    opts.host_bytes = 1ULL << 30;
    opts.ooo_subset = true;
    dc::TierSite site(parsed, shape, opts);

    dc::Stream stream;
    dc::DeviceBuffer<float> x(H), weights(k), shared(H), raw(k * H), y(H);
    dc::DeviceBuffer<unsigned> ids(k);
    dc::DeviceBuffer<std::uint8_t> workspace(dc::moe_layer_workspace_bytes(opts.max_rows, shape));
    x.upload(std::vector<float>(H, 1.f));
    weights.upload(std::vector<float>(k, 1.f));
    shared.upload(std::vector<float>(H, 0.f));
    ids.upload(std::vector<unsigned>{0, 1, 2, 3, 4, 5});

    auto step_eager = [&] {
        site.begin_token(stream.get());
        for (unsigned l = 0; l < bench_layers; ++l)
            site.enqueue(l, 1U, {workspace.get(), workspace.size()}, {}, ids.get(), weights.get(), shared.get(),
                         raw.get(), y.get(), {}, {}, stream.get(), nullptr, nullptr, nullptr, nullptr, nullptr, x.get(), false);
        site.finish_segments(stream.get());
        stream.sync();
        site.end_token(1U);
    };
    for (int i = 0; i < 3; ++i) step_eager();
    constexpr int reps = 30;
    const auto t0 = Clock::now();
    for (int i = 0; i < reps; ++i) step_eager();
    const double eager_us = std::chrono::duration<double, std::micro>(Clock::now() - t0).count() / reps;
    double graph_us = -1.0;
    try {
        cudaGraph_t graph = nullptr;
        cudaGraphExec_t exec = nullptr;
        STRIX_CUDA_CHECK(cudaStreamBeginCapture(stream.get(), cudaStreamCaptureModeThreadLocal));
        for (unsigned l = 0; l < bench_layers; ++l)
            site.enqueue(l, 1U, {workspace.get(), workspace.size()}, {}, ids.get(), weights.get(), shared.get(),
                         raw.get(), y.get(), {}, {}, stream.get(), nullptr, nullptr, nullptr, nullptr, nullptr, x.get(), false);
        STRIX_CUDA_CHECK(cudaStreamEndCapture(stream.get(), &graph));
        STRIX_CUDA_CHECK(cudaGraphInstantiate(&exec, graph, 0));
        STRIX_CUDA_CHECK(cudaGraphDestroy(graph));
        auto step_graph = [&] {
            site.begin_token(stream.get());
            STRIX_CUDA_CHECK(cudaGraphLaunch(exec, stream.get()));
            site.finish_segments(stream.get());
            stream.sync();
            site.end_token(1U);
        };
        for (int i = 0; i < 3; ++i) step_graph();
        const auto tg0 = Clock::now();
        for (int i = 0; i < reps; ++i) step_graph();
        graph_us = std::chrono::duration<double, std::micro>(Clock::now() - tg0).count() / reps;
        STRIX_CUDA_CHECK(cudaGraphExecDestroy(exec));
    } catch (...) {
        graph_us = -1.0;
    }
    std::printf("native_subset_bench layers=%u eager_us=%.2f eager_40L_ms=%.3f graph_us=%.2f graph_40L_ms=%.3f\n",
                bench_layers, eager_us, (eager_us / bench_layers) * 40.0 / 1000.0,
                graph_us, graph_us > 0 ? (graph_us / bench_layers) * 40.0 / 1000.0 : -1.0);
}
}  // namespace

int main(int argc, char** argv) try {
    const auto device = dc::select_device(0);
    std::printf("device %s sm_%d%d\n", device.name.c_str(), device.major, device.minor);
    if (argc > 1 && std::string(argv[1]) == "--native") {
        exercise_native();
        return 0;
    }
    if (argc > 1 && std::string(argv[1]) == "--native-bench") {
        bench_native_subsets();
        return 0;
    }
    Fixture fixture;
    fixture.write();
    dc::GgufExpertReader reader(fixture.path.string());
    Window w(reader.shape());
    dc::TierSiteOptions o;
    o.model = fixture.path.string();
    o.layers = layers;
    o.max_rows = max_rows;
    o.split = 5;
    o.slots = 18;
    o.spare_slots = o.spare_target = o.host_spares = 2;
    o.device_bytes = o.host_bytes = 2ULL << 30;
    o.disk_queue = dc::kDiskQueueAuto;
    o.disk_staging = 4;
    o.verify_hash = true;
    for (unsigned id = 0; id < 8; ++id)
        for (unsigned l = 0; l < layers; ++l) o.seed.push_back(l * experts + id);
    const bool bench = argc > 1 && std::string(argv[1]) == "--bench";
    if (!bench) {
        // A same-size replacement must fail even with unit verification off.
        Fixture replacement;
        std::ofstream(replacement.path, std::ios::binary).close();
        fs::resize_file(replacement.path, fs::file_size(fixture.path));
        auto wrong = o;
        wrong.verify_hash = false;
        wrong.model = replacement.path.string();
        if (auto status = strix::weight::open_source(o.model, wrong.source); !status)
            throw std::runtime_error(status.detail);
        bool refused = false;
        try { dc::TierSite site(reader, wrong); }
        catch (const std::runtime_error& e) {
            refused = std::string(e.what()).find("file identity") != std::string::npos;
            if (!refused) throw;
        }
        require(refused, "changed primary accepted");
    }
    o.moe_v1b3 = bench;
    exercise(w, reader, o, bench);
    o.pinned_units = 2;
    o.moe_v1b3 = true;
#ifdef SS_DG_DISK_QUEUE_ADAPT
    o.disk_queue_adapt = !bench;
#endif
#ifdef SS_DG_CLEAN_EVICT
    o.clean_evict = !bench;
#endif
#ifdef SS_DG_PF_REVERT
    o.revert_unused = !bench;
#endif
#ifdef SS_DG_BANK_KEEP
    o.bank_keep = bench ? 0 : 1;
#endif
    exercise(w, reader, o, bench);
    if (!bench) {
        exercise_rot_lut(reader, dc::RoutedFormat::rot_lut275, "rot-lut275");
        exercise_rot_lut(reader, dc::RoutedFormat::rot_lut325, "rot-lut325");
        exercise_rot_lut(reader, dc::RoutedFormat::rot_lut275_325, "rot-lut275+325");
        exercise_rot_lut(reader, dc::RoutedFormat::rot_lut225, "rot-lut225");
        exercise_rot_lut(reader, dc::RoutedFormat::rot_lut225_275, "rot-lut225+275");
        exercise_rot_lut(reader, dc::RoutedFormat::rot_lut225_325, "rot-lut225+325");
    }
    if (!bench) {
        // P0-5: verify per-layer prompt expert staging promotes TS_TIER_PINNED experts directly from RAM (0 disk reads).
        auto po = o;
        po.pinned_units = 0xFFFFFFFFU;  // two-tier: 8 VRAM + 8 TS_TIER_PINNED per layer
        dc::TierSite site(reader, po);
        std::vector<std::uint32_t> req(experts);
        for (unsigned e = 0; e < experts; ++e) req[e] = e;
        std::vector<dc::ExpertWeights> out(experts);
        site.with_prompt_layer_experts([&](const dc::TierSite::PromptLayerAcquire& acquire) {
            for (unsigned l = 0; l < layers; ++l) {
                std::fill(out.begin(), out.end(), dc::ExpertWeights{});
                acquire(l, req, out, w.stream.get());
                unsigned got = 0;
                for (unsigned e = 0; e < experts; ++e)
                    if (out[e].gate && out[e].up && out[e].down) ++got;
                require(got == experts, "P0-5: expected all VRAM + TS_TIER_PINNED experts staged into VRAM");
            }
        });
        std::printf("EXACT P0-5 with_prompt_layer_experts staged all %u experts/layer from VRAM+PINNED (0 NVMe reads)\n", experts);
    }
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "tier site test: %s\n", e.what());
    return 1;
}
