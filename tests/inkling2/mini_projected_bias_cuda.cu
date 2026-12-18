// The Inkling 2 Mini projected-bias attention route through the dispatcher the resident backend runs
// (dispatch_mini_cuda_attention: one preparation, route decision, submission of that admitted value) against the
// incumbent image route (enqueue_mini_cuda_attention on the image the production producer makes
// from the same features and weights). K/V cache bytes, output bytes and the failure flag must be equal. Cases: two rows,
// a partial 128-row tile, continuation positions on a filled cache, a wrapped sliding window, and non-finite bias values
// (a NaN feature and an infinite weight at a masked distance: the image's finite check flags them, so must the flash).
// Every admitted arm must report an observed projected dispatch. Then the transition: with the device's dynamic
// shared-memory opt-in below the 1024-column projection's need (pad2: 68,624 bytes) still in effect, the dispatcher
// declines (no error), runs the image route (observed image dispatch) and its bytes equal the projected route's; a limit
// lowered after the preparation (between the route decision and the submission) does not refuse the admitted value.
#include "core/row_transforms.hpp"
#include "inkling2/inkling2_mini_attention_cuda.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace strix::cuda_core {
void set_projected_optin_limit_for_test(int bytes);  // attn_flash.cu test seam
}

namespace {
namespace cc = strix::cuda_core;
namespace mini = strix::inkling2;
namespace prep = strix::core::row_transforms;

constexpr unsigned kHeads = mini::kQueryHeads, kKv = mini::kKvHeads, kDim = mini::kHeadWidth,
                   kExtent = mini::kRelativeExtent, kWidth = cc::kPreparedProjectedBiasWidth;
int failures = 0;

void check(cudaError_t status, const char* operation) {
    if (status == cudaSuccess) return;
    std::fprintf(stderr, "mini-projected-bias %s: %s\n", operation, cudaGetErrorString(status));
    std::exit(EXIT_FAILURE);
}

template <typename T>
class Device {
public:
    explicit Device(std::size_t count) : count_(count) { check(cudaMalloc(&ptr_, (count ? count : 1) * sizeof(T)), "cudaMalloc"); }
    explicit Device(const std::vector<T>& data) : Device(data.size()) {
        check(cudaMemcpy(ptr_, data.data(), data.size() * sizeof(T), cudaMemcpyHostToDevice), "upload");
    }
    ~Device() { (void)cudaFree(ptr_); }
    Device(const Device&) = delete;
    Device& operator=(const Device&) = delete;
    [[nodiscard]] T* data() const { return ptr_; }
    [[nodiscard]] std::vector<T> download() const {
        std::vector<T> data(count_);
        check(cudaMemcpy(data.data(), ptr_, count_ * sizeof(T), cudaMemcpyDeviceToHost), "download");
        return data;
    }

private:
    std::size_t count_;
    T* ptr_ = nullptr;
};

class Values {
public:
    explicit Values(unsigned seed) : state_(seed) {}
    float next(float scale) {
        state_ = state_ * 1664525U + 1013904223U;
        return static_cast<float>(static_cast<int>(state_ >> 16) - 32768) * (scale / 32768.0F);
    }
    std::uint16_t bf16(float scale) {
        const float value = next(scale);
        std::uint32_t bits = 0;
        std::memcpy(&bits, &value, sizeof bits);
        return static_cast<std::uint16_t>(bits >> 16U);
    }

private:
    unsigned state_;
};

enum class Poison { none, nan_feature, inf_weight_masked };

struct Case {
    const char* name;
    bool full_attention;
    unsigned rows, first, slots;
    bool wrapped;
    Poison poison;
};

template <typename T>
bool same_bytes(const char* name, const char* what, const std::vector<T>& a, const std::vector<T>& b) {
    if (a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(T)) == 0) return true;
    std::size_t at = 0;
    while (at < a.size() && std::memcmp(&a[at], &b[at], sizeof(T)) == 0) ++at;
    std::fprintf(stderr, "FAIL %s: %s differs (first index %zu of %zu)\n", name, what, at, a.size());
    ++failures;
    return false;
}

mini::LayerVisit visit_of(bool full) {
    for (const auto visit : mini::mini_schedule())
        if (mini::is_full_attention(visit.physical_layer) == full) return visit;
    std::fprintf(stderr, "mini-projected-bias: no %s attention visit\n", full ? "full" : "sliding");
    std::exit(EXIT_FAILURE);
}

// One case's operands, both routes' caches and the image the producer made; `route` runs one of the two enqueues.
struct Fixture {
    explicit Fixture(const Case& one)
        : c(one), visit(visit_of(one.full_attention)), q(std::size_t{one.rows} * kHeads * kDim),
          k(std::size_t{one.rows} * kKv * kDim), v(k.size()), sinks(std::size_t{one.rows} * kHeads),
          features(std::size_t{one.rows} * kHeads * kWidth), weights(std::size_t{kWidth} * kExtent),
          cache(std::size_t{one.slots} * kKv * kDim) {
        Values values(0xA511E9B3U ^ (one.rows * 131U + one.first * 7U + one.slots));
        for (auto& x : q) x = values.next(2.0F);
        for (auto& x : k) x = values.next(2.0F);
        for (auto& x : v) x = values.next(1.0F);
        for (auto& x : sinks) x = values.next(3.0F);
        for (auto& x : features) x = values.next(1.5F);
        for (auto& w : weights) w = values.bf16(2.0F);
        for (auto& x : cache) x = values.bf16(1.0F);
        const unsigned hit = (one.rows / 2U) * kHeads + 5U;
        if (one.poison == Poison::nan_feature) features[std::size_t{hit} * kWidth + 3U] = std::nanf("");
        // The last distance (kExtent - 1) is masked for every row below it: the infinity sits where no key is live.
        if (one.poison == Poison::inf_weight_masked) weights[std::size_t{7} * kExtent + kExtent - 1U] = 0x7F80U;
    }

    const Case& c;
    mini::LayerVisit visit;
    std::vector<float> q, k, v, sinks, features;
    std::vector<std::uint16_t> weights, cache;
};

struct Result {
    std::vector<std::uint16_t> k_cache, v_cache;
    std::vector<float> output;
    unsigned flag = 0;
};

enum class Route { image, projected };

// The image route of `rows`: the production image producer, then the image flash.
cudaError_t image_route(const Fixture& f, mini::MiniCudaAttentionRows rows, mini::MiniVisitKvCache cache, const float* features,
                        const std::uint16_t* weights, float* image, unsigned* flag) {
    using Wide = prep::ShortBf16Projection<kWidth, false, 4U>;
    if (!Wide::fits(features, weights, image, kExtent)) {
        std::fprintf(stderr, "FAIL %s: producer layout\n", f.c.name);
        std::exit(EXIT_FAILURE);
    }
    check(prep::elements(Wide::launch_size(std::size_t{f.c.rows} * kHeads, kExtent), Wide{features, weights, image, kExtent},
                         cudaStream_t{}), "image producer");
    rows.relative_logits = image;
    return mini::enqueue_mini_cuda_attention(f.visit, rows, cache, nullptr, cc::FlashPipe::pad2, flag);
}

// `between` runs at the dispatcher's prepared-to-submit boundary of an admitted arm (where the resident backend enqueues
// the q / k / v preparation). `ran` is the route the dispatcher took.
Result run_route(const Fixture& f, Route route, mini::MiniCudaAttentionRoute* ran = nullptr, void (*between)() = nullptr) {
    const auto& c = f.c;
    Device<float> dq(f.q), dk(f.k), dv(f.v), ds(f.sinks), df(f.features);
    Device<std::uint16_t> dw(f.weights), kc(f.cache), vc(f.cache);
    Device<float> image(std::size_t{c.rows} * kHeads * kExtent), out(f.q.size());
    Device<unsigned> flag(1);
    check(cudaMemset(flag.data(), 0, sizeof(unsigned)), "flag");
    mini::MiniCudaAttentionRows rows{dq.data(), dk.data(), dv.data(), nullptr, ds.data(), out.data(), c.first, c.rows};
    const mini::MiniVisitKvCache cache{kc.data(), vc.data(), c.slots, c.wrapped};
    if (route == Route::image) {
        check(image_route(f, rows, cache, df.data(), dw.data(), image.data(), flag.data()), "image route");
    } else {
        auto taken = mini::MiniCudaAttentionRoute::image;
        check(mini::dispatch_mini_cuda_attention(
                  f.visit, rows, cache, df.data(), dw.data(), flag.data(), cudaStream_t{},
                  [between] {
                      if (between) between();
                      return cudaSuccess;
                  },
                  [&] { return image_route(f, rows, cache, df.data(), dw.data(), image.data(), flag.data()); }, taken),
              "dispatched route");
        if (ran) *ran = taken;
    }
    check(cudaDeviceSynchronize(), "sync");
    return {kc.download(), vc.download(), out.download(), flag.download()[0]};
}

void run(const Case& c) {
    const Fixture f(c);
    const auto image = run_route(f, Route::image);
    auto ran = mini::MiniCudaAttentionRoute::image;
    const auto projected = run_route(f, Route::projected, &ran);
    const bool flagged = c.poison != Poison::none;
    bool ok = image.flag == projected.flag;
    if (ran != mini::MiniCudaAttentionRoute::projected) {
        std::fprintf(stderr, "FAIL %s: the admitted arm did not dispatch the projected route\n", c.name);
        ok = false;
    }
    if (image.flag != (flagged ? 1U : 0U)) {
        std::fprintf(stderr, "FAIL %s: image route flag %u, expected %u\n", c.name, image.flag, flagged ? 1U : 0U);
        ++failures;
        ok = false;
    }
    ok = same_bytes(c.name, "K cache", image.k_cache, projected.k_cache) && ok;
    ok = same_bytes(c.name, "V cache", image.v_cache, projected.v_cache) && ok;
    if (c.poison != Poison::nan_feature) ok = same_bytes(c.name, "output", image.output, projected.output) && ok;
    if (!ok) ++failures;
    std::printf("%s %s rows %u first %u %s slots %u%s flag %u\n", ok ? "PASS" : "FAIL", c.name, c.rows, c.first,
                c.full_attention ? "full" : "sliding", c.slots, c.wrapped ? " wrapped" : "", projected.flag);
}

// The transition, through the dispatcher the resident backend runs. At the real limit the projected route is observed;
// with the 48 KiB opt-in still in effect the dispatcher declines without an error, the image route is observed and its
// output, cache and flag equal the projected route's; a limit lowered after the preparation does not refuse the
// admitted value (setup once): the projected route runs with the same bytes.
void lower_limit() { cc::set_projected_optin_limit_for_test(48 * 1024); }

void transition() {
    const Case c{"transition", true, 130, 300, 4096, false, Poison::none};
    const Fixture f(c);
    auto real = mini::MiniCudaAttentionRoute::image;
    const auto projected = run_route(f, Route::projected, &real);
    cc::set_projected_optin_limit_for_test(48 * 1024);
    auto limited = mini::MiniCudaAttentionRoute::projected;
    const auto declined = run_route(f, Route::projected, &limited);
    cc::set_projected_optin_limit_for_test(0);
    auto late = mini::MiniCudaAttentionRoute::image;
    const auto lowered = run_route(f, Route::projected, &late, &lower_limit);
    cc::set_projected_optin_limit_for_test(0);
    bool ok = real == mini::MiniCudaAttentionRoute::projected && limited == mini::MiniCudaAttentionRoute::image &&
              late == mini::MiniCudaAttentionRoute::projected && declined.flag == projected.flag &&
              lowered.flag == projected.flag;
    ok = same_bytes(c.name, "K cache (declined)", declined.k_cache, projected.k_cache) && ok;
    ok = same_bytes(c.name, "V cache (declined)", declined.v_cache, projected.v_cache) && ok;
    ok = same_bytes(c.name, "output (declined)", declined.output, projected.output) && ok;
    ok = same_bytes(c.name, "K cache (lowered after preparation)", lowered.k_cache, projected.k_cache) && ok;
    ok = same_bytes(c.name, "V cache (lowered after preparation)", lowered.v_cache, projected.v_cache) && ok;
    ok = same_bytes(c.name, "output (lowered after preparation)", lowered.output, projected.output) && ok;
    if (!ok) ++failures;
    std::printf("%s transition (real limit: projected dispatch; 48 KiB opt-in in effect: declined, image dispatch, same "
                "output, cache and flag; limit lowered after the preparation: the admitted projected value still runs, same "
                "bytes)\n", ok ? "PASS" : "FAIL");
}

struct PagedResult {
    std::vector<std::uint8_t> storage;
    std::vector<float> output;
    unsigned flag = 0;
};

PagedResult run_paged_route(const Fixture& f, strix::kv::Form form, Route route, mini::MiniCudaAttentionRoute* ran = nullptr,
                            void (*between)() = nullptr) {
    namespace grouped = strix::attn::kv_grouped_rows;
    const auto& c = f.c;
    const unsigned block_rows = grouped::page_rows_for(form);
    const unsigned pages_count = (c.slots + block_rows - 1U) / block_rows;
    const std::size_t row_bytes = grouped::dispatch(form, [&]<strix::kv::Form F>() {
        return grouped::Row<F>{kKv, kDim}.bytes();
    }, std::size_t{0});
    const std::size_t plane_bytes = std::size_t{block_rows} * row_bytes;
    const std::size_t block_bytes = 2U * plane_bytes;
    // Scramble physical page order so the test exercises real page-table indirection, not affine linear offsets.
    std::vector<std::uint8_t> host_storage(std::size_t{pages_count} * block_bytes, 0U);
    if (form == strix::kv::Form::bf16) {
        const auto* src = reinterpret_cast<const std::uint8_t*>(f.cache.data());
        for (unsigned slot = 0; slot < c.slots; ++slot) {
            const unsigned logical_page = slot / block_rows;
            const unsigned phys_page = pages_count - 1U - logical_page;
            const unsigned row_in_page = slot % block_rows;
            const std::size_t src_off = std::size_t{slot} * row_bytes;
            const std::size_t dst_base = std::size_t{phys_page} * block_bytes + std::size_t{row_in_page} * row_bytes;
            std::memcpy(host_storage.data() + dst_base, src + src_off, row_bytes);
            std::memcpy(host_storage.data() + dst_base + plane_bytes, src + src_off, row_bytes);
        }
    }
    Device<std::uint8_t> dstorage(host_storage);
    std::vector<std::uintptr_t> table(pages_count);
    for (unsigned p = 0; p < pages_count; ++p) {
        const unsigned phys = pages_count - 1U - p;
        table[p] = reinterpret_cast<std::uintptr_t>(dstorage.data() + std::size_t{phys} * block_bytes);
    }
    Device<std::uintptr_t> dtable(table);
    Device<float> dq(f.q), dk(f.k), dv(f.v), ds(f.sinks), df(f.features);
    Device<std::uint16_t> dw(f.weights);
    Device<float> image(std::size_t{c.rows} * kHeads * kExtent), out(f.q.size());
    Device<unsigned> flag(1);
    check(cudaMemset(flag.data(), 0, sizeof(unsigned)), "paged flag");
    mini::MiniCudaAttentionRows rows{dq.data(), dk.data(), dv.data(), nullptr, ds.data(), out.data(), c.first, c.rows};
    mini::MiniVisitKvCache cache{};
    cache.slots = c.slots;
    cache.wrapped = c.wrapped;
    cache.form = form;
    cache.pages = grouped::Pages{dtable.data(), 0U, plane_bytes, {}, block_rows};
    if (route == Route::image) {
        check(image_route(f, rows, cache, df.data(), dw.data(), image.data(), flag.data()), "paged image route");
    } else {
        auto taken = mini::MiniCudaAttentionRoute::image;
        check(mini::dispatch_mini_cuda_attention(
                  f.visit, rows, cache, df.data(), dw.data(), flag.data(), cudaStream_t{},
                  [between] {
                      if (between) between();
                      return cudaSuccess;
                  },
                  [&] { return image_route(f, rows, cache, df.data(), dw.data(), image.data(), flag.data()); }, taken),
              "paged dispatched route");
        if (ran) *ran = taken;
    }
    check(cudaDeviceSynchronize(), "paged sync");
    return {dstorage.download(), out.download(), flag.download()[0]};
}

void run_paged(const Case& c, strix::kv::Form form, const char* label) {
    const Fixture f(c);
    const auto image = run_paged_route(f, form, Route::image);
    auto ran = mini::MiniCudaAttentionRoute::image;
    const auto projected = run_paged_route(f, form, Route::projected, &ran);
    const bool flagged = c.poison != Poison::none;
    bool ok = image.flag == projected.flag;
    if (ran != mini::MiniCudaAttentionRoute::projected) {
        std::fprintf(stderr, "FAIL %s-%s: the admitted paged arm did not dispatch the projected route\n", c.name, label);
        ok = false;
    }
    if (image.flag != (flagged ? 1U : 0U)) {
        std::fprintf(stderr, "FAIL %s-%s: paged image route flag %u, expected %u\n", c.name, label, image.flag,
                     flagged ? 1U : 0U);
        ok = false;
    }
    ok = same_bytes(c.name, "paged KV storage", image.storage, projected.storage) && ok;
    if (c.poison != Poison::nan_feature) ok = same_bytes(c.name, "paged output", image.output, projected.output) && ok;
    if (form == strix::kv::Form::bf16 && c.poison == Poison::none) {
        const auto contiguous = run_route(f, Route::projected);
        ok = same_bytes(c.name, "paged vs contiguous output", contiguous.output, projected.output) && ok;
    }
    if (!ok) ++failures;
    std::printf("%s %s-%s rows %u first %u %s slots %u%s flag %u\n", ok ? "PASS" : "FAIL", c.name, label, c.rows,
                c.first, c.full_attention ? "full" : "sliding", c.slots, c.wrapped ? " wrapped" : "", projected.flag);
}

void paged_transition() {
    const Case c{"paged-transition", true, 130, 300, 4096, false, Poison::none};
    const Fixture f(c);
    auto real = mini::MiniCudaAttentionRoute::image;
    const auto projected = run_paged_route(f, strix::kv::Form::bf16, Route::projected, &real);
    cc::set_projected_optin_limit_for_test(48 * 1024);
    auto limited = mini::MiniCudaAttentionRoute::projected;
    const auto declined = run_paged_route(f, strix::kv::Form::bf16, Route::projected, &limited);
    cc::set_projected_optin_limit_for_test(0);
    auto late = mini::MiniCudaAttentionRoute::image;
    const auto lowered = run_paged_route(f, strix::kv::Form::bf16, Route::projected, &late, &lower_limit);
    cc::set_projected_optin_limit_for_test(0);
    bool ok = real == mini::MiniCudaAttentionRoute::projected && limited == mini::MiniCudaAttentionRoute::image &&
              late == mini::MiniCudaAttentionRoute::projected && declined.flag == projected.flag &&
              lowered.flag == projected.flag;
    ok = same_bytes(c.name, "paged KV (declined)", declined.storage, projected.storage) && ok;
    ok = same_bytes(c.name, "paged output (declined)", declined.output, projected.output) && ok;
    ok = same_bytes(c.name, "paged KV (lowered after preparation)", lowered.storage, projected.storage) && ok;
    ok = same_bytes(c.name, "paged output (lowered after preparation)", lowered.output, projected.output) && ok;
    if (!ok) ++failures;
    std::printf("%s paged-transition (real limit: projected; 48 KiB opt-in: declined to image; late lower: projected, "
                "same bytes)\n", ok ? "PASS" : "FAIL");
}
}  // namespace

int main() {
    const Case cases[] = {
        {"two-rows-full", true, 2, 0, 4096, false, Poison::none},
        {"two-rows-sliding", false, 2, 0, 4096, false, Poison::none},
        {"two-rows-continuation", true, 2, 1500, 4096, false, Poison::none},
        {"partial-tile-130", true, 130, 0, 4096, false, Poison::none},
        {"partial-tile-sliding-continuation", false, 257, 2100, 4096, false, Poison::none},
        {"sliding-wrapped", false, 200, 3000, 1536, true, Poison::none},
        {"nan-feature", true, 130, 10, 4096, false, Poison::nan_feature},
        {"inf-weight-masked-distance", false, 2, 0, 4096, false, Poison::inf_weight_masked},
    };
    for (const auto& c : cases) run(c);
    transition();
    for (const auto& c : cases) run_paged(c, strix::kv::Form::bf16, "paged-bf16");
    run_paged({"partial-tile-130-fp8", true, 130, 0, 4096, false, Poison::none},
              strix::kv::Form::e4m3_e8m0_g32, "paged-fp8");
    paged_transition();
    std::printf("%s mini projected bias (%d failures)\n", failures == 0 ? "PASS" : "FAIL", failures);
    return failures == 0 ? 0 : 1;
}
