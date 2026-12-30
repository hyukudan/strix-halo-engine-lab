#include "strix/models/magi2/magi2_t2v.hpp"
#include "strix/models/magi2/magi2_dit_ops.cuh"
#include "strix/models/magi2/magi2_turbovaed.cuh"
#include "strix/models/magi2/magi2_video_writer.hpp"
#include "strix/cuda/core/staged_upload.hpp"
#include "strix/cuda/core/bank_read.hpp"
#include "strix/exec/static_bank.hpp"
#include "strix/env_flags.hpp"
#include <chrono>
#include <cstdio>
#include <cstring>
#include <functional>
#include <optional>
#include <random>
#include <unordered_map>

namespace strix::magi2::t2v {
namespace {
using namespace dit_ops;
using namespace cuda_block;
using core::checked;
using File = cuda::core::PositionedFile;
using Ring = cuda::core::PinnedUploadRing;
using Tensor = safetensors::TensorView;

// Use the upload stream for compute too. Stream-ordered frees keep borrowed
// roles live until their last consumer, including on exceptional exits.
struct Pool {
    cudaStream_t s;
    std::vector<void *> allocations;
    explicit Pool(cudaStream_t stream) : s(stream) {}
    Pool(const Pool &) = delete;
    ~Pool() {
        for (auto p : allocations)
            cudaFreeAsync(p, s);
    }
    template <class T = float> T *alloc(size_t n) {
        allocations.push_back(nullptr);
        checked(cudaMallocAsync(&allocations.back(), n * sizeof(T), s));
        return static_cast<T *>(allocations.back());
    }
};

struct Runner final : DeviceState::Binding {
    const Job &job;
    const safetensors::Checkpoint &cp;
    const SweepScheduler &sweep;
    sequence::Builder seq;
    std::map<fs::path, File> files;
    Ring ring;
    cudaStream_t s;
    Pool mem;
    size_t n;
    unsigned *mods, *ids, *cursor, *offset, *order;
    float *angles, *normed, *branch, *split_rows, *merged, *probs, *head_input, *head_output, *shared_result;
    Mix *mixes;
    core::Scratch scratch;
    unsigned char *slots;
    float2 *scales;
    DeviceState state;
    using Cache = exec::StaticBank;
    using Clock = std::chrono::steady_clock;
    static constexpr Bytes heads = moe_layers * router_heads, bytes = experts_per_head * slot_bytes;
    static constexpr Bytes gib = 1ULL << 30;
    static constexpr Bytes fixed_cache_cap = 12 * gib;
    static constexpr std::size_t upload_ring_slots = 8U;
    static constexpr std::size_t upload_ring_slot_bytes = std::size_t{16} << 20U; // 128 MiB total pinned ring
    struct Release {
        void operator()(unsigned char *p) const {
            ::operator delete(p, std::align_val_t{File::kAlign});
        }
    };
    using Buffer = std::unique_ptr<unsigned char, Release>;
    struct SlotRun {
        std::size_t start = 0;
        std::size_t count = 0;
    };
    struct RangeKey {
        const File *file;
        std::uint64_t offset;
        std::uint64_t size;
        bool operator==(const RangeKey &) const = default;
    };
    struct RangeKeyHash {
        std::size_t operator()(const RangeKey &k) const noexcept {
            std::size_t h = std::hash<const void *>{}(k.file);
            h ^= std::hash<std::uint64_t>{}(k.offset) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
            h ^= std::hash<std::uint64_t>{}(k.size) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
            return h;
        }
    };
    static constexpr std::size_t sparse_fallback_threshold = 192;
    Cache cache{heads, bytes, 0, 0};
    std::vector<unsigned char *> device;
    std::vector<Buffer> host;
    Buffer staging;
    File pack;
    Clock::time_point start;
    unsigned step = 0;
    Bytes hits[3]{};
    // Per-step split timing and exact I/O telemetry.
    double ssd_wait_ms = 0.0, gpu_wait_ms = 0.0;
    Bytes expert_bytes_read = 0, fixed_bytes_read = 0;
    Bytes sparse_heads = 0, disk_heads_routed = 0, disk_experts_active = 0;
    // Bounded host RAM cache for dense/fixed tensors and tiny secondary scales.
    Bytes fixed_budget = 0, fixed_used = 0;
    std::unordered_map<RangeKey, Buffer, RangeKeyHash> fixed_cache;
    std::unordered_map<RangeKey, float, RangeKeyHash> scalar_cache;
    std::unordered_map<Bytes, std::array<float2, experts_per_head>> head_scale_cache;
    // Sparse routed-only expert fetch state (default ON for Tier::disk banks; opt-out via STRIX_MAGI2_SPARSE_IO=0).
    bool sparse_io = true;
    std::optional<Bytes> active_layer;
    std::vector<unsigned> host_ids;
    std::array<std::vector<unsigned>, router_heads> layer_active;
    std::optional<Bytes> pending_index;
    std::vector<SlotRun> pending_runs;
    // Destroy futures before files and buffers, including on failure.
    std::vector<std::future<void>> pending;

    static std::vector<SlotRun> coalesce_runs(const std::vector<unsigned> &active) {
        std::vector<SlotRun> runs;
        for (unsigned id : active) {
            if (!runs.empty() && runs.back().start + runs.back().count == id) {
                ++runs.back().count;
            } else {
                runs.push_back({id, 1});
            }
        }
        return runs;
    }

    static std::vector<std::future<void>> read_sparse_bank(std::vector<cuda::core::BankPlane> planes,
                                                           unsigned char *dst, std::size_t stride,
                                                           const std::vector<SlotRun> &runs,
                                                           std::size_t workers) {
        std::vector<std::future<void>> tasks;
        if (!workers || !stride || planes.empty() || runs.empty())
            throw std::invalid_argument("invalid sparse bank read");
        for (auto p : planes)
            if (!p.file || !p.bytes || p.bytes > stride || p.destination > stride - p.bytes)
                throw std::invalid_argument("invalid bank plane");
        const auto chunk = (std::max)(std::size_t{1}, (8U << 20) / stride);
        std::vector<SlotRun> items;
        for (auto run : runs) {
            for (std::size_t off = 0; off < run.count; off += chunk) {
                items.push_back({run.start + off, (std::min)(chunk, run.count - off)});
            }
        }
        workers = (std::min)(workers, items.size());
        for (std::size_t w = 0; w < workers; ++w) {
            tasks.emplace_back(std::async(std::launch::async, [=] {
                constexpr auto alignment = std::align_val_t{File::kAlign};
                const auto capacity = chunk * stride + 2 * File::kAlign;
                Buffer scratch(static_cast<unsigned char *>(::operator new(capacity, alignment)));
                for (std::size_t idx = w; idx < items.size(); idx += workers) {
                    const auto item = items[idx];
                    for (auto p : planes) {
                        auto out = dst + item.start * stride + p.destination;
                        auto offset = p.offset + item.start * p.bytes;
                        if (p.bytes == stride && !(reinterpret_cast<std::uintptr_t>(out) % File::kAlign) &&
                            !(offset % File::kAlign)) {
                            p.file->read_exact(offset, item.count * stride, out);
                        } else {
                            p.file->read_exact(offset, item.count * p.bytes, scratch.get(), capacity);
                            for (std::size_t k = 0; k < item.count; ++k)
                                std::memcpy(out + k * stride, scratch.get() + k * p.bytes, p.bytes);
                        }
                    }
                }
            }));
        }
        return tasks;
    }

    unsigned char *buffer(Bytes i) {
        auto &buf = cache.tier(i) == Cache::Tier::host ? host.at(i - cache.device_count) : staging;
        if (!buf) buf.reset(static_cast<unsigned char *>(::operator new(bytes, std::align_val_t{File::kAlign})));
        return buf.get();
    }

    void wait_prefetch() {
        if (pending.empty()) {
            pending_index.reset();
            return;
        }
        auto t0 = Clock::now();
        for (auto &read : pending) read.get();
        ssd_wait_ms += std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
        pending.clear();
        pending_index.reset();
    }

    void upload_from_host_timed(void *dst, const void *src, std::size_t sz) {
        auto t0 = Clock::now();
        ring.upload_from_host(dst, src, sz);
        gpu_wait_ms += std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
    }

    void drain_timed() {
        auto t0 = Clock::now();
        ring.drain();
        gpu_wait_ms += std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
    }

    void upload_tensor(const Tensor &t, void *dst) {
        File &f = file(t);
        RangeKey key{&f, t.offset, t.size};
        if (auto it = fixed_cache.find(key); it != fixed_cache.end()) {
            upload_from_host_timed(dst, it->second.get(), t.size);
            return;
        }
        const std::size_t padded = static_cast<std::size_t>(t.size + 2 * File::kAlign);
        if (fixed_used + padded <= fixed_budget) {
            Buffer buf;
            try {
                buf.reset(static_cast<unsigned char *>(::operator new(padded, std::align_val_t{File::kAlign})));
            } catch (const std::bad_alloc &) {
                buf.reset();
            }
            if (buf) {
                auto t0 = Clock::now();
                f.read_exact(t.offset, t.size, buf.get(), padded);
                ssd_wait_ms += std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
                fixed_bytes_read += t.size;
                auto *ptr = buf.get();
                fixed_used += padded;
                fixed_cache.emplace(key, std::move(buf));
                upload_from_host_timed(dst, ptr, t.size);
                return;
            }
        }
        const Ring::FileRange range{&f, t.offset, dst, static_cast<std::size_t>(t.size)};
        auto t0 = Clock::now();
        ring.upload_file_ranges(std::span<const Ring::FileRange>(&range, 1),
                                job.io_threads > 0 ? static_cast<unsigned>(job.io_threads) : 0U);
        ssd_wait_ms += std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
        fixed_bytes_read += t.size;
    }

    float read_scalar(const Tensor &t) {
        File &f = file(t);
        RangeKey key{&f, t.offset, sizeof(float)};
        if (auto it = scalar_cache.find(key); it != scalar_cache.end()) return it->second;
        float val = 0.f;
        auto t0 = Clock::now();
        f.read_exact(t.offset, sizeof(val), &val);
        ssd_wait_ms += std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
        fixed_bytes_read += sizeof(val);
        scalar_cache.emplace(key, val);
        return val;
    }

    void prefetch(Bytes i) {
        if (i >= heads || cache.source(i, step != 0) != Cache::Tier::disk) return;
        const auto l = i / router_heads, h = i % router_heads;
        // Sparse reads apply ONLY to uncached Tier::disk banks (never half-fill VRAM/RAM banks).
        const bool want_sparse = sparse_io && cache.tier(i) == Cache::Tier::disk;
        if (want_sparse && active_layer != l) return;
        auto key = sweep.cold(l)[h * experts_per_head];
        std::vector<cuda::core::BankPlane> planes;
        if (pack.is_open()) {
            planes.push_back({&pack, key * slot_bytes, slot_bytes, 0});
        } else {
            auto p = prefix(l + dit::first_moe) + "mlp.moe_mlp.";
            auto &gate = cp.projections.at(p + "W_gate_up.weight");
            auto &down = cp.projections.at(p + "W_down.weight");
            const Tensor *t[] = {&gate.codes, &gate.scales, &down.codes, &down.scales};
            for (size_t j = 0; j < 4; ++j)
                planes.push_back({&file(*t[j]), t[j]->offset + key % experts_per_layer * span_bytes[j],
                                  span_bytes[j], slot_offsets[j]});
        }
        pending_runs.clear();
        if (want_sparse) {
            const auto &active = layer_active[h];
            if (!active.empty() && active.size() < sparse_fallback_threshold) {
                pending_runs = coalesce_runs(active);
                pending = read_sparse_bank(std::move(planes), buffer(i), slot_bytes, pending_runs,
                                           job.io_threads);
                pending_index = i;
                expert_bytes_read += static_cast<Bytes>(active.size()) * slot_bytes;
                ++sparse_heads;
                return;
            }
            if (active.empty()) {
                // No active experts in range (e.g. invalid route to be flagged by bucket<>): skip disk I/O.
                pending_index = i;
                return;
            }
        }
        pending = cuda::core::read_bank(std::move(planes), buffer(i), slot_bytes, experts_per_head,
                                        job.io_threads);
        pending_index = i;
        expert_bytes_read += bytes;
    }

    Runner(const Job &j, const safetensors::Checkpoint &checkpoint, const SweepScheduler &plan)
        : job(j), cp(checkpoint), sweep(plan), seq(j.sequence()),
          ring(upload_ring_slots, upload_ring_slot_bytes), s(ring.stream()), mem(s), n(seq.size()),
          mods(mem.alloc<unsigned>(n)), ids(mem.alloc<unsigned>(128 * n)), cursor(mem.alloc<unsigned>(256)),
          offset(mem.alloc<unsigned>(257)), order(mem.alloc<unsigned>(8 * n)), angles(mem.alloc(n * dim)),
          normed(mem.alloc(n * width)), branch(mem.alloc(n * width)), split_rows(mem.alloc(n * 8192)),
          merged(mem.alloc(n * 8192)), probs(mem.alloc(n * 128)), head_input(mem.alloc(n * 512)),
          head_output(mem.alloc(n * 512)), shared_result(mem.alloc(n * width)), mixes(mem.alloc<Mix>(n)),
          scratch{8 * n, mem.alloc(n * 8 * 4096), mem.alloc(n * 8 * 2048), mem.alloc(n * 8 * 512)},
          slots(mem.alloc<unsigned char>(256 * slot_bytes)), scales(mem.alloc<float2>(256)),
          state{mem.alloc(n * wide), n * wide, mem.alloc<unsigned>(1), *this} {
        std::vector<unsigned> m(n);
        std::vector<float> r(n * dim);
        for (size_t t = 0; t < n; ++t) {
            auto row = seq.row(t);
            m[t] = unsigned(row.modality);
            auto a = rope(row);
            std::copy(a.begin(), a.end(), r.data() + t * dim);
        }
        ring.upload_from_host(mods, m.data(), n * sizeof(unsigned));
        ring.upload_from_host(angles, r.data(), r.size() * sizeof(float));
        ring.drain();
        // This binding consumes complete, naturally ordered heads.
        if (!sweep.pinned().empty()) throw std::invalid_argument("expected complete MAGI-2 sweep");
        size_t available, total;
        checked(cudaMemGetInfo(&available, &total));
        // Leave space for transient projections and sequence-dependent work.
        const Bytes reserve = 2 * gib + n * wide * sizeof(float) * 4;
        const Bytes budget = available > reserve ? available - reserve : 0;
        const Bytes ram_budget = j.cache_ram_gib < 0 ? exec::free_physical_bytes() / 2 : j.cache_ram_gib * gib;
        // Dense/fixed weights (~11 GB) are read on every step; reserve their RAM budget first
        // (capped so smaller budgets still leave room for MoE banks) before sizing host MoE banks.
        const Bytes fixed_reserve = ram_budget > 0 ? (std::min)(fixed_cache_cap, ram_budget / 2) : 0;
        const Bytes moe_ram_budget = ram_budget - fixed_reserve;
        cache = Cache(heads, bytes, j.cache_vram_gib < 0 ? budget : j.cache_vram_gib * gib, moe_ram_budget);
        for (size_t i = 0; i < cache.device_count; ++i)
            device.push_back(mem.alloc<unsigned char>(bytes));
        host.resize(cache.host_count);
        const Bytes planned_host = Bytes(cache.host_count) * bytes;
        fixed_budget = ram_budget > planned_host ? (ram_budget - planned_host) : 0;
        sparse_io = envcfg::flag("STRIX_MAGI2_SPARSE_IO", true);
        if (!j.rank_pack_dir.empty()) pack.open(j.rank_pack_dir / "experts.bin", j.io_unbuffered);
        if (j.stats)
            std::fprintf(stderr,
                         "expert banks VRAM=%zu RAM=%zu bytes/bank=%zu threads=%d direct_requested=%d "
                         "sparse_io=%d fixed_cache_budget_mib=%llu\n",
                         device.size(), host.size(), size_t(bytes), j.io_threads, int(j.io_unbuffered),
                         int(sparse_io), static_cast<unsigned long long>(fixed_budget >> 20));
    }
    cudaStream_t stream() const { return s; }
    File &file(const Tensor &t) {
        auto &f = files[t.file];
        if (!f.is_open()) f.open(t.file, job.io_unbuffered);
        return f;
    }
    float *fp(Pool &pool, const std::string &key) {
        auto &t = cp.tensors.at(key);
        auto dst = pool.alloc(t.size / 4);
        upload_tensor(t, dst);
        return dst;
    }
    std::array<size_t, 4> boundaries() const {
        return {0, seq.video_rows(), seq.video_rows() + seq.audio_len(), n};
    }
    DeviceState embed(const dit::Evaluation &e) {
        start = Clock::now();
        std::fill_n(hits, 3, 0);
        ssd_wait_ms = 0.0;
        gpu_wait_ms = 0.0;
        expert_bytes_read = 0;
        fixed_bytes_read = 0;
        sparse_heads = 0;
        disk_heads_routed = 0;
        disk_experts_active = 0;
        active_layer.reset();
        prefetch(0);
        Pool tmp(s);
        auto ends = boundaries();
        std::vector<float> video(e.video.size());
        for (size_t t = 0; t < ends[1]; ++t)
            for (size_t c = 0; c < 48; ++c)
                video[t * 48 + c] = e.video[c * ends[1] + t];
        std::span<const float> inputs[] = {video, e.audio, job.text};
        const char *names[] = {"video", "audio", "text"};
        for (size_t m = 0; m < 3; ++m) {
            auto key = std::string("pre_adapter.") + names[m] + "_embedder.";
            auto rows = ends[m + 1] - ends[m], k = inputs[m].size() / rows;
            auto x = tmp.alloc(inputs[m].size());
            upload_from_host_timed(x, inputs[m].data(), inputs[m].size_bytes());
            auto w = fp(tmp, key + "weight"), bias = fp(tmp, key + "bias");
            auto dst = state.hidden + ends[m] * wide;
            auto features = sequence::sinusoidal(m == 0 ? e.video_t.front() : m == 1 ? e.audio_t : 0.f);
            // 64-channel time prefix uses every fourth frequency of the 256-wide basis.
            float time[64];
            for (size_t i = 0; i < 64; ++i)
                time[i] = features[i * 4];
            auto times = tmp.alloc(64);
            upload_from_host_timed(times, time, sizeof(time));
            const size_t stream_width = wide / 4;
            Device{state, s}.apply(rows * wide, [=] __device__(size_t i) {
                size_t j = i % wide;
                size_t lane = j % stream_width;
                dst[i] = bf(lane < 64 ? times[lane] : dot(x + i / wide * k, w + j * k, k) + bias[j]);
            });
        }
        return state;
    }
    dit::Latents denoise_device(const dit::Evaluation &e, DeviceState &d) {
        Pool tmp(s);
        auto out = tmp.alloc(n * 64);
        Device{d, s}.final_projection({mods, nullptr, fp(tmp, "post_adapter.final_linear_video.weight"),
                                       fp(tmp, "post_adapter.final_linear_audio.weight"), out},
                                      tmp.alloc(n * wide));
        std::vector<float> host((seq.video_rows() + seq.audio_len()) * 64);
        checked(cudaMemcpyAsync(host.data(), out, host.size() * sizeof(float), cudaMemcpyDeviceToHost, s));
        drain_timed();
        ++step;
        if (job.stats) {
            const double ms = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
            const double compute_ms = (std::max)(0.0, ms - ssd_wait_ms - gpu_wait_ms);
            const auto total_read = expert_bytes_read + fixed_bytes_read;
            const double wait_gbps = ssd_wait_ms > 0.0 ? double(total_read) / (ssd_wait_ms * 1e6) : 0.0;
            const double eff_gbps = ms > 0.0 ? double(total_read) / (ms * 1e6) : 0.0;
            const double active_avg =
                disk_heads_routed ? double(disk_experts_active) / double(disk_heads_routed) : 0.0;
            std::fprintf(stderr,
                         "step=%u experts VRAM=%.2f%% RAM=%.2f%% SSD=%.2f%% "
                         "expert_read=%llu fixed_read=%llu "
                         "sparse_heads=%llu disk_heads=%llu active_avg=%.1f "
                         "ssd_wait_ms=%.2f gpu_wait_ms=%.2f compute_ms=%.2f "
                         "wait_GB/s=%.3f effective_GB/s=%.3f ms=%.2f\n",
                         step, 100.0 * hits[0] / heads, 100.0 * hits[1] / heads, 100.0 * hits[2] / heads,
                         static_cast<unsigned long long>(expert_bytes_read),
                         static_cast<unsigned long long>(fixed_bytes_read),
                         static_cast<unsigned long long>(sparse_heads),
                         static_cast<unsigned long long>(disk_heads_routed), active_avg, ssd_wait_ms,
                         gpu_wait_ms, compute_ms, wait_gbps, eff_gbps, ms);
        }
        dit::Latents v;
        v.video.resize(e.video.size());
        for (size_t t = 0; t < seq.video_rows(); ++t)
            for (size_t c = 0; c < 48; ++c)
                v.video[c * seq.video_rows() + t] = host[t * 64 + c];
        v.audio.assign(host.data() + seq.video_rows() * 64, host.data() + host.size());
        return v;
    }

    template <int K>
    void linear(const std::string &key, unsigned out, bool multimodal, const float *x, float *y) {
        Pool tmp(s);
        auto &v = cp.projections.at(key + ".weight");
        auto codes = tmp.alloc<unsigned char>(v.codes.size),
             scales8 = tmp.alloc<unsigned char>(v.scales.size);
        float scale = read_scalar(v.secondary);
        upload_tensor(v.codes, codes);
        upload_tensor(v.scales, scales8);
        auto ends = boundaries();
        for (size_t m = 0; m < (multimodal ? 3u : 1u); ++m) {
            size_t start = ends[m], rows = multimodal ? ends[m + 1] - start : n;
            size_t base = m * out * K;
            core::dense<K>({codes + base / 2, scales8 + base / 16, scale}, unsigned(rows), out, x + start * K,
                           y + start * out, s);
        }
        Device{state, s}.apply(n * out, [=] __device__(size_t i) { y[i] = bf(y[i]); });
    }
    template <int H> void mlp(const std::string &key, bool multi, float *y) {
        Pool tmp(s);
        auto pair = tmp.alloc(n * 2 * H), act = tmp.alloc(n * H);
        linear<6144>(key + "gate_up_proj", 2 * H, multi, normed, pair);
        Device{state, s}.apply(n * H, [=] __device__(size_t i) {
            size_t j = i + i / H * H;
            act[i] = bf(Activation::apply(pair[j], pair[j + H]));
        });
        linear<H>(key + "down_proj", 6144, multi, act, y);
    }

    void enqueue(Bytes b, dit::Op op, DeviceState &d, cudaStream_t stream_arg) override {
        using enum dit::Op;
        Device dev{d, stream_arg};
        Pool tmp(s);
        auto p = prefix(b);
        bool multi = dense_layer(b);
        auto bank = [&](std::string key) {
            return Bank{fp(tmp, p + key + ".weight"), multi ? mods : nullptr};
        };
        switch (op) {
        case mhc_attn_pre:
        case mhc_mlp_pre: {
            std::string h = op == mhc_attn_pre ? "mhc_attn." : "mhc_mlp.";
            dev.pre(bank(h + "proj"), fp(tmp, p + h + "bias"), tmp.alloc(n * wide), tmp.alloc(n * 24), mixes,
                    branch);
            break;
        }
        case mhc_attn_post:
        case mhc_mlp_post:
            dev.post(mixes, branch);
            break;
        case attention_norm:
            dev.norm({bank("attention.pre_norm"), branch, normed, width});
            break;
        case mlp_norm:
            dev.norm({{fp(tmp, p + "mlp.pre_norm.weight"), mods}, branch, normed, width});
            break;
        case attention: {
            auto qkv = tmp.alloc(n * packed), gate = tmp.alloc(n * queries), context = tmp.alloc(n * q_width);
            linear<6144>(p + "attention.linear_qkv", packed, multi, normed, qkv);
            dev.project({bank("attention.linear_g"), normed, gate, width, queries, false});
            dev.apply(n * (queries + groups),
                      Rotate{qkv, bank("attention.q_norm"), bank("attention.k_norm"), angles});
            dev.apply(n * queries * 4, Attend{qkv, fp(tmp, p + "attention.sinks"), gate, context, n});
            linear<8192>(p + "attention.linear_proj", width, multi, context, branch);
            break;
        }
        case dense:
            mlp<16384>(p + "mlp.", true, branch);
            break;
        case split:
            linear<6144>(p + "mlp.split_linear", 8192, false, normed, split_rows);
            break;
        case router: {
            dev.router(split_rows, fp(tmp, p + "mlp.moe_mlp.router.weight"),
                       fp(tmp, p + "mlp.moe_mlp.router.expert_bias"), ids, probs);
            if (sparse_io) {
                const Bytes l = b - dit::first_moe;
                bool has_disk_head = false;
                for (Bytes h = 0; h < router_heads; ++h) {
                    if (cache.tier(l * router_heads + h) == Cache::Tier::disk) {
                        has_disk_head = true;
                        break;
                    }
                }
                if (has_disk_head) {
                    const std::size_t total_ids = router_heads * n * 8;
                    if (host_ids.size() < total_ids) host_ids.resize(total_ids);
                    checked(cudaMemcpyAsync(host_ids.data(), ids, total_ids * sizeof(unsigned),
                                            cudaMemcpyDeviceToHost, s));
                    drain_timed();
                    for (Bytes h = 0; h < router_heads; ++h) {
                        auto &active = layer_active[h];
                        active.clear();
                        const unsigned *row = host_ids.data() + h * n * 8;
                        bool seen[experts_per_head]{};
                        for (std::size_t k = 0; k < n * 8; ++k) {
                            unsigned e = row[k];
                            if (e < experts_per_head && !seen[e]) {
                                seen[e] = true;
                                active.push_back(e);
                            }
                        }
                        std::sort(active.begin(), active.end());
                    }
                    active_layer = l;
                    const Bytes first_idx = l * router_heads;
                    if (!pending_index || *pending_index != first_idx) {
                        wait_prefetch();
                        prefetch(first_idx);
                    }
                }
            }
            break;
        }
        case merge:
            collect(router_heads - 1);
            linear<8192>(p + "mlp.merge_linear", width, false, merged, branch);
            break;
        case shared:
            mlp<2048>(p + "mlp.shared_", false, shared_result);
            break;
        case modality: {
            auto y = tmp.alloc(n * width), r = branch, a = shared_result;
            mlp<2048>(p + "mlp.modality_", true, y);
            dev.apply(n * width, [=] __device__(size_t i) { r[i] = bf(r[i] + bf(a[i] + y[i])); });
            break;
        }
        case routed:
            throw std::logic_error("routed work requires bind_head");
        }
    }

    void collect(Bytes h) {
        auto src = head_output, dst = merged;
        Device{state, s}.apply(
            n * 512, [=] __device__(size_t i) { dst[(i / 512 * 16 + h) * 512 + i % 512] = bf(src[i]); });
    }
    Head bind_head(Bytes b, Bytes h, DeviceState &, cudaStream_t) override {
        if (h)
            collect(h - 1);
        auto src = split_rows, dst = head_input;
        Device{state, s}.apply(
            n * 512, [=] __device__(size_t i) { dst[i] = src[(i / 512 * 16 + h) * 512 + i % 512]; });
        const Bytes index = (b - dit::first_moe) * router_heads + h;
        const auto source = cache.source(index, step != 0);
        ++hits[static_cast<unsigned>(source)];
        auto bank = cache.tier(index) == Cache::Tier::device ? device.at(index) : slots;
        if (sparse_io && cache.tier(index) == Cache::Tier::disk && active_layer == (b - dit::first_moe)) {
            ++disk_heads_routed;
            disk_experts_active += static_cast<Bytes>(layer_active[h].size());
        }
        if (source == Cache::Tier::disk && pending_index != index) {
            wait_prefetch();
            prefetch(index);
            if (pending_index != index)
                throw std::runtime_error("magi2: prefetch did not prepare requested expert bank");
        }
        wait_prefetch();
        // upload_from_host copies into owned pinned slots before returning.
        if (source != Cache::Tier::device) {
            if (!pending_runs.empty()) {
                auto *src_base = buffer(index);
                for (auto run : pending_runs) {
                    upload_from_host_timed(bank + run.start * slot_bytes, src_base + run.start * slot_bytes,
                                           run.count * slot_bytes);
                }
            } else if (!(sparse_io && cache.tier(index) == Cache::Tier::disk &&
                         active_layer == (b - dit::first_moe) && layer_active[h].empty())) {
                upload_from_host_timed(bank, buffer(index), bytes);
            }
        }
        pending_runs.clear();
        prefetch(index + 1);
        auto scale_it = head_scale_cache.find(index);
        if (scale_it == head_scale_cache.end()) {
            auto p = prefix(b) + "mlp.moe_mlp.";
            auto &gate = cp.projections.at(p + "W_gate_up.weight");
            auto &down = cp.projections.at(p + "W_down.weight");
            float g[256], v[256];
            auto t0 = Clock::now();
            file(gate.secondary).read_exact(gate.secondary.offset + h * sizeof(g), sizeof(g), g);
            file(down.secondary).read_exact(down.secondary.offset + h * sizeof(v), sizeof(v), v);
            ssd_wait_ms += std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
            fixed_bytes_read += sizeof(g) + sizeof(v);
            std::array<float2, experts_per_head> pairs{};
            for (int i = 0; i < 256; ++i) pairs[i] = make_float2(g[i], v[i]);
            scale_it = head_scale_cache.emplace(index, pairs).first;
        }
        upload_from_host_timed(scales, scale_it->second.data(), sizeof(scale_it->second));
        return {{bank, scales},
                {unsigned(n), 8, 256, ids + h * n * 8, probs + h * n * 8, cursor, offset, order},
                scratch,
                head_input,
                head_output};
    }
};
} // namespace

void generate(const Job &j, const safetensors::Checkpoint &cp, const SweepScheduler &sweep) {
    checked(cudaSetDevice(j.device));
    core::admit_bf16();
    auto seq = j.sequence();
    std::vector<turbo_detail::B> z(seq.video_rows() * 48);
    {
        Runner runner(j, cp, sweep);
        std::mt19937 rng(0);
        std::normal_distribution<float> gaussian;
        std::vector<float> video(z.size()), audio(seq.audio_len() * 64);
        for (auto &x : video)
            x = gaussian(rng);
        for (auto &x : audio)
            x = gaussian(rng);
        auto latents = dit::denoise(seq.input(video, audio), runner, j.config);
        std::transform(latents.video.begin(), latents.video.end(), z.begin(), turbo_detail::float_to_bf16);
    }
    TurboVAEDCuda decoder(j.vae);
    auto write = [&](VideoWriter writer) {
        decoder.decode(z, int(seq.frames()), int(seq.height()), int(seq.width()), std::ref(writer));
        writer.finish();
    };
    auto ext = j.out.extension();
    if (ext == ".mp4") {
#ifdef __linux__
        write(VideoWriter(j.width, j.height, j.ffmpeg, fs::absolute(j.out), 25));
#else
        throw std::invalid_argument("MP4 requires Linux");
#endif
    } else if (ext == ".rgb" || ext == ".raw") {
        std::ofstream out(j.out, std::ios::binary);
        out.exceptions(std::ios::failbit | std::ios::badbit);
        write(VideoWriter(j.width, j.height, out));
        out.close();
    } else
        write(VideoWriter(j.width, j.height, j.out));
}
} // namespace strix::magi2::t2v
