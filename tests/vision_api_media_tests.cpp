// vision::ApiMediaBridge: a real fixture image through decode -> patches -> encode (host reference) -> interned
// span; a repeated image is a hit without decode; WebP and over-budget images are refused with a client error.
#include "strix/vision/api_media.hpp"
#include "strix/vision/serial_media.hpp"  // the serial CLI owner of the same bridge compiles with it

#include "vision_encoder_toy.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <mutex>
#include <new>
#include <string>
#include <thread>
#include <vector>

namespace {

int failures = 0;
#define CHECK(cond)                                                              \
    do {                                                                         \
        if (!(cond)) {                                                           \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
            ++failures;                                                          \
        }                                                                        \
    } while (0)

using namespace strix;
using namespace strix::vision;

// The toy tower behind a real image path: a fixed 2 x 2 grid of the decoded image's size class.
class ImageToy final : public VisionAdapter {
public:
    explicit ImageToy(vision_toy::Tower& t) : tower_(t), inner_(t) {}
    EncoderConfig config() const override { return inner_.config(); }
    std::string identity() const override { return inner_.identity(); }
    ResizeRule resize() const override { return inner_.resize(); }
    PatchGrid patches(const Image& image) const override {
        ++decoded;
        return vision_toy::make_grid(tower_.cfg, 2, 2, static_cast<std::uint64_t>(image.width) * 131U + static_cast<std::uint64_t>(image.height));
    }
    std::uint64_t rows_for_size(int, int) const override { ++sized; return 4; }  // the fixed 2 x 2 grid
    void bind(WeightSource& s, EncoderWeights& w) override { inner_.bind(s, w); }
    void project(EncoderOutput& h, const PatchGrid& g, DenseOps& d, ProjectedRows& out) override { inner_.project(h, g, d, out); }
    SpanLayout layout(const PatchGrid& g) const override { return inner_.layout(g); }
    mutable unsigned decoded = 0, sized = 0;
    unsigned projections() const { return inner_.projections; }

private:
    vision_toy::Tower& tower_;
    vision_toy::ToyAdapter inner_;
};

// The toy tower again, plus one tensor read from the SerialMedia weight source at bind() and kept by the adapter
// (as a family keeps its projector or class row). SerialMedia must keep that source alive after its constructor.
class LateToy final : public VisionAdapter {
public:
    explicit LateToy(vision_toy::Tower& t) : tower_(t), inner_(t) {}
    EncoderConfig config() const override { return inner_.config(); }
    std::string identity() const override { return inner_.identity(); }
    ResizeRule resize() const override { return inner_.resize(); }
    PatchGrid patches(const Image& image) const override {
        return vision_toy::make_grid(tower_.cfg, 2, 2, static_cast<std::uint64_t>(image.width) * 131U + static_cast<std::uint64_t>(image.height));
    }
    void bind(WeightSource& s, EncoderWeights& w) override {
        late = s.tensor("late.weight");
        w = tower_.w;  // views of the toy tower's storage
    }
    void project(EncoderOutput& h, const PatchGrid& g, DenseOps& d, ProjectedRows& out) override {
        // read at encode time, as a projector panel built on first use is
        late_sum = 0.0F;
        for (std::size_t i = 0; i < late.size(); ++i) late_sum += late.at(i);
        inner_.project(h, g, d, out);
    }
    SpanLayout layout(const PatchGrid& g) const override { return inner_.layout(g); }
    Tensor late;
    float late_sum = 0.0F;

private:
    vision_toy::Tower& tower_;
    vision_toy::ToyAdapter inner_;
};

// Concurrency probes. The adapter's patches() waits until `want` request threads are inside it at once (or two
// seconds pass): with the bridge mutex held over the host stage only one thread could ever be there. The backend
// counts the threads inside encode(): the device stage must stay one request at a time.
class GateToy final : public VisionAdapter {
public:
    GateToy(vision_toy::Tower& t, unsigned want) : tower_(t), inner_(t), want_(want) {}
    EncoderConfig config() const override { return inner_.config(); }
    std::string identity() const override { return inner_.identity(); }
    ResizeRule resize() const override { return inner_.resize(); }
    PatchGrid patches(const Image& image) const override {
        std::unique_lock lock(m_);
        ++inside_;
        peak_ = std::max(peak_, inside_);
        cv_.notify_all();
        cv_.wait_for(lock, std::chrono::seconds(2), [&] { return peak_ >= want_; });
        --inside_;
        lock.unlock();
        return vision_toy::make_grid(tower_.cfg, 2, 2, static_cast<std::uint64_t>(image.width) * 131U + static_cast<std::uint64_t>(image.height));
    }
    void bind(WeightSource& s, EncoderWeights& w) override { inner_.bind(s, w); }
    void project(EncoderOutput& h, const PatchGrid& g, DenseOps& d, ProjectedRows& out) override { inner_.project(h, g, d, out); }
    SpanLayout layout(const PatchGrid& g) const override { return inner_.layout(g); }
    unsigned peak() const {
        const std::lock_guard lock(m_);
        return peak_;
    }

private:
    vision_toy::Tower& tower_;
    vision_toy::ToyAdapter inner_;
    unsigned want_;
    mutable std::mutex m_;
    mutable std::condition_variable cv_;
    mutable unsigned inside_ = 0, peak_ = 0;
};
class CountingBackend final : public EncoderBackend {
public:
    explicit CountingBackend(EncoderBackend& inner) : inner_(inner) {}
    EncoderOutput encode(const PatchGrid& g, const PositionInputs& p) override {
        const unsigned now = ++inside_;
        unsigned seen = peak_.load();
        while (now > seen && !peak_.compare_exchange_weak(seen, now)) {}
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
        EncoderOutput out = inner_.encode(g, p);
        --inside_;
        return out;
    }
    void linear(const Tensor& w, const Tensor& bias, const float* x, std::size_t rows, float* y) override { inner_.linear(w, bias, x, rows, y); }
    const char* arithmetic() const override { return inner_.arithmetic(); }
    unsigned peak() const { return peak_.load(); }

private:
    EncoderBackend& inner_;
    std::atomic<unsigned> inside_{0}, peak_{0};
};

// One safetensors file with "late.weight" F32 [2][3] = 1..6 (sum 21).
std::string write_late_shard() {
    std::string data;
    for (int i = 1; i <= 6; ++i) {
        const float f = static_cast<float>(i);
        char b[4];
        std::memcpy(b, &f, 4);
        data.append(b, 4);
    }
    std::string header = R"({"late.weight":{"dtype":"F32","shape":[2,3],"data_offsets":[0,24]}})";
    while (header.size() % 8U) header.push_back(' ');
    const auto path = std::filesystem::temp_directory_path() / "strix_vision_serial_media_test.safetensors";
    std::ofstream f(path, std::ios::binary);
    const std::uint64_t n = header.size();
    char len[8];
    for (unsigned i = 0; i < 8; ++i) len[i] = static_cast<char>((n >> (8U * i)) & 0xFFU);
    f.write(len, 8);
    f.write(header.data(), static_cast<std::streamsize>(header.size()));
    f.write(data.data(), static_cast<std::streamsize>(data.size()));
    return path.string();
}

EncoderConfig toy_config() {
    EncoderConfig c;
    c.layers = 1;
    c.width = 16;
    c.heads = 2;
    c.mlp_width = 24;
    c.patch = 2;
    c.channels = 3;
    c.norm = EncoderConfig::Norm::layernorm;
    c.mlp = EncoderConfig::Mlp::gelu;
    c.qkv_bias = c.out_bias = c.mlp_bias = true;
    c.pos = EncoderConfig::Pos::learned_interp;
    c.pos_grid = 4;
    return c;
}

serve::media::MediaItem item_of(const std::string& bytes, std::uint8_t tag) {
    serve::media::MediaItem m;
    m.bytes = bytes;
    m.digest.fill(tag);
    return m;
}

template <class F>
int status_of(F&& f) {
    try { f(); } catch (const serve::media::MediaError& e) { return e.status; } catch (const std::exception&) { return -1; }
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
#ifdef STRIX_VISION_FIXTURE_DIR
    const std::string dir = argc >= 2 ? argv[1] : STRIX_VISION_FIXTURE_DIR;
#else
    if (argc < 2) { std::fprintf(stderr, "usage: vision-api-media FIXTURE_DIR\n"); return 2; }
    const std::string dir = argv[1];
#endif
    std::ifstream f(dir + "/rgb_noise.png", std::ios::binary);
    const std::string png((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    CHECK(!png.empty());

    auto tower = vision_toy::make_tower(toy_config(), 5, 8);
    ImageToy adapter(tower);
    ReferenceEncoder backend(tower.cfg, tower.w);
    EmbedCache cache;
    session::EmbedInterner interner;
    unsigned loads = 0;
    ApiMediaOptions o;
    o.placeholder = "<image>";
    o.max_rows = 64;
    o.lm_width = 8;
    o.on_first_encode = [&] { ++loads; };
    ApiMediaBridge bridge(adapter, backend, tower.w, &cache, interner, o);
    CHECK(bridge.identity().find(backend.arithmetic()) != std::string::npos);

    std::vector<std::uint16_t> rows1;
    std::uint32_t handle1 = 0;
    {
        const auto s1 = bridge.encode(item_of(png, 1), 64);
        CHECK(s1.lease && s1.layout == s1.lease.ids() && s1.layout.size() == 4U);
        CHECK(!s1.cache_hit && s1.grid_h == 2U && s1.grid_w == 2U && adapter.decoded == 1U && loads == 1U);
        CHECK(s1.lease.rows().width == 8U && s1.lease.rows().real_token_id == 7U);
        // live lease: no decode, same ids
        const auto s2 = bridge.encode(item_of(png, 1), 64);
        CHECK(s2.cache_hit && s2.layout == s1.layout && adapter.decoded == 1U && adapter.projections() == 1U);
        rows1 = s1.lease.rows().data;
        handle1 = s1.lease.handle();
    }
    // every lease dropped: the EmbedCache rows are re-interned, still without a decode or an encode
    const auto s3 = bridge.encode(item_of(png, 1), 64);
    CHECK(s3.cache_hit && adapter.decoded == 1U && adapter.projections() == 1U && s3.lease.rows().data == rows1);
    CHECK(s3.lease.handle() == handle1);  // same digest -> same handle within an epoch
    // a different digest is a new encode
    const auto s4 = bridge.encode(item_of(png, 2), 64);
    CHECK(!s4.cache_hit && adapter.decoded == 2U && s4.lease.handle() != s3.lease.handle());
    // over the row budget: 400 before the encoder runs
    CHECK(status_of([&] { (void)bridge.encode(item_of(png, 3), 3); }) == 400);
    CHECK(adapter.projections() == 2U);
    // the budget is judged from the header geometry: no decode, no patch grid (patches() did not run again)
    CHECK(adapter.decoded == 2U && adapter.sized >= 1U);
    // WebP stays refused with a client error naming the formats that work
    const std::string webp = std::string("RIFF\x24\x00\x00\x00WEBPVP8 ", 16) + std::string(24, '\0');
    int webp_status = 0;
    try { (void)bridge.encode(item_of(webp, 4), 64); } catch (const serve::media::MediaError& e) {
        webp_status = e.status;
        CHECK(std::string(e.what()).find("PNG or JPEG") != std::string::npos);
    }
    CHECK(webp_status == 400);
    CHECK(bridge.stats().refused == 2U);

    // A failed lazy upload releases partial panels and retries before any backend encode.
    unsigned attempts = 0, rollbacks = 0, panels = 0;
    o.on_first_encode = [&] {
        ++attempts;
        CHECK(panels == 0U);
        panels = 1U;
        if (attempts == 1U) throw std::bad_alloc();
    };
    o.on_first_encode_failure = [&] { ++rollbacks; panels = 0U; };
    session::EmbedInterner retry_interner;
    ApiMediaBridge retry(adapter, backend, tower.w, nullptr, retry_interner, o);
    const auto projections = adapter.projections();
    bool allocation_failed = false;
    try { (void)retry.encode(item_of(png, 5), 64); }
    catch (const std::bad_alloc&) { allocation_failed = true; }
    CHECK(allocation_failed && attempts == 1U && rollbacks == 1U && panels == 0U);
    CHECK(adapter.projections() == projections && retry.stats().encodes == 0U);
    const auto recovered = retry.encode(item_of(png, 5), 64);
    CHECK(recovered.lease && attempts == 2U && rollbacks == 1U && panels == 1U);
    const auto fresh = retry.encode(item_of(png, 6), 64);
    CHECK(fresh.lease && attempts == 2U && retry.stats().encodes == 2U);

    // Concurrent requests with new images: the host stage (decode, patches, layout) runs outside the bridge mutex, so
    // four request threads are inside patches() together; the backend still sees one encode at a time, every request
    // gets the rows of a serial run, and the counters add up.
    {
        constexpr unsigned kThreads = 4;
        GateToy gated(tower, kThreads);
        CountingBackend counted(backend);
        EmbedCache shared_cache;
        session::EmbedInterner shared_interner;
        ApiMediaOptions co;
        co.placeholder = "<image>";
        co.max_rows = 64;
        co.lm_width = 8;
        std::atomic<unsigned> first_encodes{0};
        co.on_first_encode = [&] { ++first_encodes; };
        ApiMediaBridge concurrent(gated, counted, tower.w, &shared_cache, shared_interner, co);
        std::vector<serve::ApiMediaSpan> spans(kThreads);
        std::vector<int> status(kThreads, 0);
        std::vector<std::thread> threads;
        for (unsigned t = 0; t < kThreads; ++t)
            threads.emplace_back([&, t] {
                status[t] = status_of([&] { spans[t] = concurrent.encode(item_of(png, static_cast<std::uint8_t>(40U + t)), 64); });
            });
        for (auto& t : threads) t.join();
        CHECK(gated.peak() == kThreads);     // the host stage of the four requests overlapped
        CHECK(counted.peak() == 1U);         // the device stage did not
        CHECK(first_encodes.load() == 1U);
        for (unsigned t = 0; t < kThreads; ++t) {
            CHECK(status[t] == 0 && spans[t].lease && !spans[t].cache_hit && spans[t].layout.size() == 4U);
            CHECK(spans[t].lease && spans[t].lease.rows().data == rows1);  // the same pixels: the rows of the serial run
        }
        const auto cs = concurrent.stats();
        CHECK(cs.encodes == kThreads && cs.cache_hits == 0U && cs.lease_hits == 0U && cs.refused == 0U);
        // a refusal from the unlocked stage is counted, and a repeat is a hit that never reaches patches()
        CHECK(status_of([&] { (void)concurrent.encode(item_of(std::string("not an image"), 60), 64); }) == 400);
        CHECK(concurrent.stats().refused == 1U);
        const auto again = concurrent.encode(item_of(png, 40), 64);
        CHECK(again.cache_hit && concurrent.stats().lease_hits == 1U);
    }

    // Refresh the oldest layout just before overflow. It must survive, while the
    // next oldest must pass through host preprocessing again.
    {
        ImageToy local(tower);
        session::EmbedInterner handles;
        EmbedCache entries;
        ApiMediaOptions options;
        options.placeholder = "<image>";
        options.max_rows = 64;
        options.lm_width = 8;
        ApiMediaBridge bounded(local, backend, tower.w, &entries, handles, options);
        auto item = item_of(png, 0);
        const auto visit = [&](unsigned index) {
            item.digest[0] = static_cast<std::uint8_t>(index);
            item.digest[1] = static_cast<std::uint8_t>(index >> 8U);
            (void)bounded.encode(item, 64);
        };
        for (unsigned i = 0; i < 4096; ++i) visit(i);
        visit(0);
        visit(4096);
        visit(0);
        CHECK(local.decoded == 4097U);
        visit(1);
        CHECK(local.decoded == 4098U);
    }

    // SerialMedia: tensors the adapter read from the weight source stay valid after construction and at encode time
    // (regression: the source was a constructor local, so every such view dangled).
    {
        SerialMediaSpec spec;
        spec.shard = write_late_shard();
        spec.tensors = {{"late.weight", "F32", {2, 3}}};
        spec.placeholder = "<image>";
        spec.lm_width = 8;
        auto late = std::make_unique<LateToy>(tower);
        LateToy* probe = late.get();
        SerialMedia media(std::move(late), spec, [&](const EncoderConfig& c, const EncoderWeights&) -> std::unique_ptr<EncoderBackend> {
            return std::make_unique<ReferenceEncoder>(c, tower.w);
        });
        const std::vector<float> filler(64, -1.0F);  // takes any freed small block before the views are read again
        CHECK(probe->late.rows == 2U && probe->late.cols == 3U);
        for (std::size_t i = 0; i < 6; ++i) CHECK(probe->late.at(i) == static_cast<float>(i + 1U));
        const auto span = media.adapter().encode(item_of(png, 9), 64);
        CHECK(span.lease && span.lease.rows().data == rows1 && probe->late_sum == 21.0F && filler[0] == -1.0F);
    }

    if (failures) { std::fprintf(stderr, "%d failure(s)\n", failures); return 1; }
    std::puts("vision-api-media: ok");
    return 0;
}
