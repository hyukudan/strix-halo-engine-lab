#include "strix/models/magi2/magi2_t2v.hpp"
#include "strix/models/magi2/magi2_dit_ops.cuh"
#include "strix/models/magi2/magi2_turbovaed.cuh"
#include "strix/models/magi2/magi2_video_writer.hpp"
#include "strix/cuda/core/staged_upload.hpp"
#include "strix/cuda/core/bank_read.hpp"
#include "strix/exec/static_bank.hpp"
#include <chrono>
#include <cstdio>
#include <random>
#include <functional>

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
    struct Release {
        void operator()(unsigned char *p) const {
            ::operator delete(p, std::align_val_t{File::kAlign});
        }
    };
    using Buffer = std::unique_ptr<unsigned char, Release>;
    Cache cache{heads, bytes, 0, 0};
    std::vector<unsigned char *> device;
    std::vector<Buffer> host;
    Buffer staging;
    File pack;
    Clock::time_point start;
    unsigned step = 0;
    Bytes hits[3]{};
    // Destroy futures before files and buffers, including on failure.
    std::vector<std::future<void>> pending;

    unsigned char *buffer(Bytes i) {
        auto &buf = cache.tier(i) == Cache::Tier::host ? host.at(i - cache.device_count) : staging;
        if (!buf) buf.reset(static_cast<unsigned char *>(::operator new(bytes, std::align_val_t{File::kAlign})));
        return buf.get();
    }

    void prefetch(Bytes i) {
        if (i >= heads || cache.source(i, step != 0) != Cache::Tier::disk) return;
        auto l = i / router_heads, h = i % router_heads;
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
        pending = cuda::core::read_bank(std::move(planes), buffer(i), slot_bytes, experts_per_head, job.io_threads);
    }

    Runner(const Job &j, const safetensors::Checkpoint &checkpoint, const SweepScheduler &plan)
        : job(j), cp(checkpoint), sweep(plan), seq(j.sequence()), s(ring.stream()), mem(s), n(seq.size()),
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
        cache = Cache(heads, bytes, j.cache_vram_gib < 0 ? budget : j.cache_vram_gib * gib,
                      j.cache_ram_gib < 0 ? exec::free_physical_bytes() / 2 : j.cache_ram_gib * gib);
        for (size_t i = 0; i < cache.device_count; ++i)
            device.push_back(mem.alloc<unsigned char>(bytes));
        host.resize(cache.host_count);
        if (!j.rank_pack_dir.empty()) pack.open(j.rank_pack_dir / "experts.bin", j.io_unbuffered);
        if (j.stats)
            std::fprintf(stderr, "expert banks VRAM=%zu RAM=%zu bytes/bank=%zu threads=%d direct_requested=%d\n",
                         device.size(), host.size(), size_t(bytes), j.io_threads, int(j.io_unbuffered));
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
        Ring::FileRange range{&file(t), t.offset, dst, t.size};
        ring.upload_file_ranges(std::span(&range, 1));
        return dst;
    }
    std::array<size_t, 4> boundaries() const {
        return {0, seq.video_rows(), seq.video_rows() + seq.audio_len(), n};
    }
    DeviceState embed(const dit::Evaluation &e) {
        start = Clock::now();
        std::fill_n(hits, 3, 0);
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
            ring.upload_from_host(x, inputs[m].data(), inputs[m].size_bytes());
            auto w = fp(tmp, key + "weight"), bias = fp(tmp, key + "bias");
            auto dst = state.hidden + ends[m] * wide;
            auto features = sequence::sinusoidal(m == 0 ? e.video_t.front() : m == 1 ? e.audio_t : 0.f);
            // 64-channel time prefix uses every fourth frequency of the 256-wide basis.
            float time[64];
            for (size_t i = 0; i < 64; ++i)
                time[i] = features[i * 4];
            auto times = tmp.alloc(64);
            ring.upload_from_host(times, time, sizeof(time));
            Device{state, s}.apply(rows * wide, [=] __device__(size_t i) {
                size_t j = i % wide;
                dst[i] = bf(j < 64 ? times[j] : dot(x + i / wide * k, w + j * k, k) + bias[j]);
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
        ring.drain();
        ++step;
        if (job.stats) {
            double ms = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
            auto read = hits[2] * bytes;
            std::fprintf(stderr, "step=%u experts VRAM=%.2f%% RAM=%.2f%% SSD=%.2f%% bytes_read=%llu "
                                 "effective_GB/s=%.3f ms=%.2f\n",
                         step, 100.0 * hits[0] / heads, 100.0 * hits[1] / heads, 100.0 * hits[2] / heads,
                         static_cast<unsigned long long>(read), double(read) / (ms * 1e6), ms);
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
        Ring::FileRange ranges[] = {{&file(v.codes), v.codes.offset, codes, v.codes.size},
                                    {&file(v.scales), v.scales.offset, scales8, v.scales.size}};
        float scale;
        file(v.secondary).read_exact(v.secondary.offset, 4, &scale);
        ring.upload_file_ranges(ranges);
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
        case router:
            dev.router(split_rows, fp(tmp, p + "mlp.moe_mlp.router.weight"),
                       fp(tmp, p + "mlp.moe_mlp.router.expert_bias"), ids, probs);
            break;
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
        for (auto &read : pending) read.get();
        pending.clear();
        // upload_from_host copies into owned pinned slots before returning.
        if (source != Cache::Tier::device) ring.upload_from_host(bank, buffer(index), bytes);
        prefetch(index + 1);
        auto p = prefix(b) + "mlp.moe_mlp.";
        auto &gate = cp.projections.at(p + "W_gate_up.weight");
        auto &down = cp.projections.at(p + "W_down.weight");
        float g[256], v[256];
        float2 pairs[256];
        file(gate.secondary).read_exact(gate.secondary.offset + h * sizeof(g), sizeof(g), g);
        file(down.secondary).read_exact(down.secondary.offset + h * sizeof(v), sizeof(v), v);
        for (int i = 0; i < 256; ++i)
            pairs[i] = make_float2(g[i], v[i]);
        ring.upload_from_host(scales, pairs, sizeof(pairs));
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
