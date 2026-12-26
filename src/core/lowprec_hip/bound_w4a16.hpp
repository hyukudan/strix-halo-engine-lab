#pragma once
// TURBO+ onfly INT4 g64 decode projections for the q8_rows sites (rows <= 8). A site opts in with
// `static constexpr unsigned turbo_group` (one bit of strix::turbo_onfly_groups); the launch uses the INT4 copies
// (q6p::iu4 registry, built at load by hip_qwen_onfly_i4.cpp) when EVERY segment of the site has one, else the
// Q8_0 kernels run unchanged. Shared kernel over the one W4A16 small-M core (core/w4a16.hpp): activations (BF16 / F32
// rows) are staged once per block as FP16, F32 accumulation, a block of S waves
// splits K and reduces its partial sums in LDS in a fixed order (deterministic), Site::store is the epilogue.
// Included from hip_q8_rows_gemv.hpp (namespace strix::q8_rows).


// turbo_group of a site that takes the registered copy of any of its weights (the stock sites, hip_q8_rows_sites.hpp).
inline constexpr unsigned kIu4AnyCopy = 0x80000000U;
inline std::atomic<std::uint64_t>& iu4_dispatches() { static std::atomic<std::uint64_t> n{0}; return n; }
template <class Site> constexpr unsigned iu4_group_of() {
    if constexpr (requires { Site::turbo_group; }) return Site::turbo_group; else return 0U;
}
constexpr std::uint32_t kIu4StageBytes = 40U * 1024U;

struct Iu4Weights { const unsigned char* base[kMaxSegments]; };

// Plan per (rows R, groups G): S waves split the K groups of a pass, GC groups are staged per pass (G % GC == 0). Rows
// The control uses two 4-row halves for rows 7-8. Staged-dot single decode is
// selected for the measured G96 output shape on gfx1151; force is diagnostic.
using core::iu4_rows::Iu4Plan;
using core::iu4_rows::iu4_plan;

// Properties are cached per calling thread and current device, including device
// changes. The hot path only reads HIP's current-device index, not properties.
inline bool iu4_single_decode_device_qualified() {
    int device = -1;
    if (hipGetDevice(&device) != hipSuccess) return false;
    static thread_local int cached_device = -1;
    static thread_local bool qualified = false;
    if (cached_device != device) {
        hipDeviceProp_t properties{};
        if (hipGetDeviceProperties(&properties, device) != hipSuccess) return false;
        qualified = core::iu4_rows::measured_single_decode_device(properties.gcnArchName,
                                                                 static_cast<unsigned>(properties.warpSize));
        cached_device = device;
    }
    return qualified;
}

// Grid: one block per (segment, 64 output columns); G = K / 64 groups in G / GC passes, S waves split each pass.
// Rot (contract iu4r-h256-v1, a tiled_h256 copy): each wave rotates the 256 inputs it stages (core/iu4r.hpp, R x) before
// the FP16 conversion; the dot, the reduction and the store are unchanged. Rot = false is the incumbent kernel.
template <class Site, unsigned S, unsigned G, unsigned GC, bool FromSlot, bool SingleDecode = false,
          bool Rot = false, bool A8 = false>
__global__ __launch_bounds__(32 * S) void project_rows_iu4_kernel(Site site, Iu4Weights weights, const std::int8_t* codes,
                                                                  const float* deltas) {
    constexpr unsigned R = Site::rows, K = G * 64U, Kc = GC * 64U, MaxG = GC / S, Threads = 32U * S;
    constexpr bool StoreDots = SingleDecode;
    static_assert(G % GC == 0U && GC % S == 0U && MaxG % 2U == 0U && R >= 1U && R <= 8U && R * Kc * 2U <= kIu4StageBytes);
    static_assert(!SingleDecode || !StoreDots || R * Kc * 2U + R * 32U * S * sizeof(core::w4a16::Float2) <= 64U * 1024U);
    static_assert(Kc * 2U >= S * 256U, "partial sums alias the staged activations");
    static_assert(!Rot || Kc % core::iu4r::kBlock == 0U, "a rotated pass stages whole 256-input blocks, one per wave");
    static_assert(!A8 || (Rot && !SingleDecode && Kc >= S * 256U), "A8 uses the canonical split and H256 tiles");
    __shared__ __attribute__((aligned(16))) core::w4a16::Activation<A8> xs[A8 ? R * Kc / 4U : R * Kc];
    __shared__ float a8_scales[A8 ? R * (Kc / core::iu4r::kBlock) : 1U];
    __shared__ core::w4a16::Float2 staged_dot[SingleDecode && StoreDots && R >= 7U ? R * 32U * S : 1U];
    const unsigned tid = threadIdx.x, lane = tid & 31U, wave = tid / 32U;
    // Block -> (segment m, 64-column quad).
    unsigned m = 0, quad = blockIdx.x;
    for (;; ++m) {
        const unsigned q = ((site.segments.first[m + 1U] - site.segments.first[m]) + 63U) / 64U;
        if (quad < q || m + 1U == site.segments.count) break;
        quad -= q;
    }
    const std::uint32_t n_real = site.segments.first[m + 1U] - site.segments.first[m], n_pad = (n_real + 63U) / 64U * 64U;
    const auto* wq = weights.base[m];
    const auto* ws = reinterpret_cast<const std::uint16_t*>(wq + core::onfly::packed_bytes(n_pad, K));
    float res[R][2] = {};
    for (unsigned pass = 0; pass < G / GC; ++pass) {
        const unsigned c0 = pass * Kc;
        if (pass) __syncthreads();  // the previous pass's waves are done reading the staged rows
        // Stage this pass's activations as FP16 (finite values saturate, NaN propagates).
        for (unsigned r = 0; r < R; ++r)
            for (unsigned i = tid * 8U; i < Kc; i += Threads * 8U) {
                float x[8];
                if constexpr (FromSlot) {
                    const float delta = deltas[((c0 + i) / 32U) * dense_a8_pitch<R>() + r];
                    const std::int8_t* c = codes + static_cast<std::uint64_t>(r) * K + c0 + i;
#pragma unroll
                    for (unsigned j = 0; j < 8U; ++j) x[j] = static_cast<float>(c[j]) * delta;
                } else load8(row_input(site, r) + c0 + i, x);
                // The wave's 32 lanes hold inputs [c0 + i - 8 lane, +256): one whole block (Kc % 256 == 0, i wave-uniform).
                if constexpr (Rot) core::iu4r::rotate256_lane8(x, lane);
                if constexpr (A8) {
                    float scale = 0.0F;
                    const auto words = core::iu4r::quantize_lane8(x, scale);
                    xs[(r * Kc + i) / 4U] = words.even;
                    xs[(r * Kc + i) / 4U + 1U] = words.odd;
                    if (lane == 0U) a8_scales[(r * Kc + i) / core::iu4r::kBlock] = scale;
                } else {
                    _Float16 h[8];
#pragma unroll
                    for (unsigned j = 0; j < 8U; ++j)
                        h[j] = static_cast<_Float16>(x[j] != x[j] ? x[j] : fminf(65504.0F, fmaxf(-65504.0F, x[j])));
                    *reinterpret_cast<uint4*>(xs + r * Kc + i) = *reinterpret_cast<const uint4*>(h);
                }
            }
        __syncthreads();
        const unsigned kl = wave * MaxG * 4U, k0 = pass * GC * 4U + kl;
        // Keep each row's dot/group/reduction order unchanged. The full-row form
        // reuses the same nibble decode across both halves; the control limits VGPR use.
        constexpr unsigned Rc = R >= 7U && !SingleDecode ? 4U : R;
#pragma unroll
        for (unsigned h = 0; h * Rc < R; ++h)
            core::w4a16::wave_rows<Rc, MaxG * 4U, MaxG, SingleDecode, StoreDots, false, A8>(
                wq, ws, n_pad, K, k0, k0 + MaxG * 4U, quad * 4U, xs + (h * Rc * Kc + kl * 16U) / (A8 ? 4U : 1U), Kc,
                lane, R - h * Rc < Rc ? R - h * Rc : Rc,
                [&](unsigned, unsigned r, unsigned column, float value) { res[h * Rc + r][column & 1U] += value; },
                SingleDecode && StoreDots ? staged_dot + wave * R * 32U : nullptr,
                A8 ? a8_scales + h * Rc * (Kc / core::iu4r::kBlock) : nullptr);
    }
    __syncthreads();  // every wave is done reading the staged rows: reuse them for the partial sums
    float* part = reinterpret_cast<float*>(xs);
    const unsigned rel = (lane >> 3U) * 16U + 2U * (lane & 7U);
#pragma unroll
    for (unsigned r = 0; r < R; ++r) {
        part[(r * S + wave) * 64U + rel] = res[r][0];
        part[(r * S + wave) * 64U + rel + 1U] = res[r][1];
    }
    __syncthreads();
    for (unsigned t = tid; t < R * 64U; t += Threads) {
        const unsigned r = t / 64U, c = t % 64U;
        float sum = part[(r * S) * 64U + c];
#pragma unroll
        for (unsigned s = 1; s < S; ++s) sum += part[(r * S + s) * 64U + c];
        if (quad * 64U + c < n_real) site.store(site.segments.first[m] + quad * 64U + c, r, sum);
    }
}

// Calibration tap (q6p::iu4::tap_open): row r of the site's input, as FP32, to out[r * width ...].
template <class Site> __global__ void tap_rows_kernel(Site site, float* out, unsigned width) {
    const unsigned r = blockIdx.y;
    for (unsigned i = (blockIdx.x * blockDim.x + threadIdx.x) * 8U; i < width; i += gridDim.x * blockDim.x * 8U) {
        float x[8];
        load8(row_input(site, r) + i, x);
#pragma unroll
        for (unsigned j = 0; j < 8U; ++j) out[r * width + i + j] = x[j];
    }
}
// Appends the input rows of a launch to its segments that have INT4 copies (q6p::iu4::tap_site_ids: a partly copied
// site such as the GDN input, whose beta / alpha rows have no copy, records for its qkv / z copies); the launch itself
// stays on Q8_0.
template <class Site> void tap_rows(const Site& site, hipStream_t stream) {
    std::uint32_t ids[kMaxSegments];
    const unsigned named = q6p::iu4::tap_site_ids(site.segments.weights, site.segments.types, site.segments.count, ids);
    const unsigned width = site.width;
    if (named == 0U || width % 8U) return;
    static thread_local float* device = nullptr;
    static thread_local std::size_t capacity = 0;
    const std::size_t floats = std::size_t{Site::rows} * width;
    if (capacity < floats) {
        if (device) (void)hipFree(device);
        device = nullptr;
        capacity = 0;
        if (hipMalloc(&device, floats * sizeof(float)) != hipSuccess) throw std::runtime_error("IU4 calibration tap: allocation");
        capacity = floats;
    }
    hipStreamCaptureStatus capture = hipStreamCaptureStatusNone;
    if (hipStreamIsCapturing(stream, &capture) != hipSuccess || capture != hipStreamCaptureStatusNone)
        throw std::runtime_error("IU4 calibration tap needs an eager run (no graph capture)");
    std::vector<float> host(floats);
    hipLaunchKernelGGL(tap_rows_kernel<Site>, dim3(4U, Site::rows), dim3(256U), 0, stream, site, device, width);
    if (hipMemcpyAsync(host.data(), device, floats * sizeof(float), hipMemcpyDeviceToHost, stream) != hipSuccess ||
        hipStreamSynchronize(stream) != hipSuccess)
        throw std::runtime_error("IU4 calibration tap: copy");
    q6p::iu4::tap_append(std::span<const std::uint32_t>(ids, named), width, host.data(), Site::rows);
}

// Launch observer trait for graph emitters that name every captured kernel (GDN islands: src/hip_gdn_launcher.hip). While
// an Iu4LaunchObserverScope is bound on the calling thread, each INT4 launch below appends its kernel symbol, grid, block
// and the copies it reads; the emitter records the node in its ledger and holds the leases for as long as its graph
// replays. Unbound (every eager caller), nothing is recorded and the launch is unchanged.
struct Iu4LaunchRecord {
    const void* function = nullptr;
    dim3 grid{}, block{};
    std::vector<std::pair<const void*, std::shared_ptr<const q6p::iu4::Tensor>>> copies;  // (original Q8_0 address, copy)
};
struct Iu4LaunchObserver { std::vector<Iu4LaunchRecord> launches; };
inline Iu4LaunchObserver*& iu4_launch_observer() noexcept { static thread_local Iu4LaunchObserver* bound = nullptr; return bound; }
class Iu4LaunchObserverScope {
public:
    explicit Iu4LaunchObserverScope(Iu4LaunchObserver& observer) noexcept : previous_(iu4_launch_observer()) {
        iu4_launch_observer() = &observer;
    }
    ~Iu4LaunchObserverScope() { iu4_launch_observer() = previous_; }
    Iu4LaunchObserverScope(const Iu4LaunchObserverScope&) = delete;
    Iu4LaunchObserverScope& operator=(const Iu4LaunchObserverScope&) = delete;
private:
    Iu4LaunchObserver* previous_;
};

// True when INT4 launched. A8 slots remain exclusively for the Q8 fallback.
// Even with a slot, use the original site rows and the serial FP16 conversion.
template <class Site> bool launch_iu4_rows(const Site& site, hipStream_t stream, bool any_order, const DenseA8Slot* slot) {
    if constexpr (Site::rows > 8U || !iu4_group_of<Site>()) return false;
    else {
        if (q6p::iu4::tap_active()) {  // calibration capture: record the rows, compute with the reference Q8_0 weights
            tap_rows(site, stream);
            return false;
        }
        if (!q6p::iu4::count() || q6p::iu4::suspended()) return false;
        const unsigned width = site.width;
        // Kernel availability (the instantiated K / 64 plans); which tensors get a copy is the loader's choice.
        if (width % 64U != 0U || !core::iu4_rows::supports_groups(width / 64U) || site.segments.count == 0U) return false;
        Iu4Weights w{};
        std::shared_ptr<const q6p::iu4::Tensor> leases[kMaxSegments];
        unsigned blocks = 0;
        bool count_dispatch = false;
        // Every segment in one basis: plain (tiled) or rotated (tiled_h256); a mixed site keeps its Q8_0 launch.
        bool rot = false;
        for (unsigned m = 0; m < site.segments.count; ++m) {
            const auto t = q6p::iu4::find_rows(site.segments.weights[m]);
            const unsigned n = site.segments.first[m + 1U] - site.segments.first[m];
            if (!t || t->cols != width || t->rows != n || site.segments.types[m]) return false;
            const bool rotated = t->layout == q6p::iu4::Layout::tiled_h256;
            if (m && rotated != rot) return false;
            rot = rotated;
            w.base[m] = t->base;
            leases[m] = t;
            count_dispatch |= t->count_decode_dispatch;
            blocks += (n + 63U) / 64U;
        }
        onfly_i4::require_serial_projection(Site::rows, false);
        const auto& execution = core::iu4_rows::execution_policy();
        const auto reduction = execution.reduction;
        const bool a8 = rot && execution.rotated_a8 && reduction == core::iu4_rows::RowReduction::canonical &&
            iu4_single_decode_device_qualified();
        bool launched = false;
        const auto run = [&]<unsigned G, core::iu4_rows::RowReduction Reduction>() {
            constexpr auto plan = iu4_plan(Site::rows, G, Reduction);
            constexpr unsigned S = plan.S, GC = plan.GC;
            constexpr bool rot_plan = GC * 64U % core::iu4r::kBlock == 0U;  // whole 256-blocks per pass
            if (rot && !rot_plan) return;  // no rotating form of this plan: the site keeps its Q8_0 launch
            const auto launch = [&](auto kernel, const std::int8_t* codes, const float* deltas) {
                if (auto* observer = iu4_launch_observer()) {
                    Iu4LaunchRecord record;
                    record.function = reinterpret_cast<const void*>(kernel);
                    record.grid = dim3(blocks); record.block = dim3(32U * S);
                    for (unsigned m = 0; m < site.segments.count; ++m)
                        record.copies.emplace_back(site.segments.weights[m], leases[m]);
                    observer->launches.push_back(std::move(record));
                }
                if (any_order && !slot)
                    hipExtLaunchKernelGGL(kernel, dim3(blocks), dim3(32U * S), 0, stream, nullptr, nullptr, hipExtAnyOrderLaunch, site, w,
                        codes, deltas);
                else hipLaunchKernelGGL(kernel, dim3(blocks), dim3(32U * S), 0, stream, site, w, codes, deltas);
                launched = true;
            };
            // The plain kernel, or its rotating twin (the same template with Rot) for a tiled_h256 copy.
            const auto go = [&]<bool FS, bool SD>(const std::int8_t* codes, const float* deltas) {
                if constexpr (rot_plan) {
                    if (rot) {
                        if constexpr (!SD && core::iu4_rows::rotated_a8_runs(Site::rows, G, Reduction)) {
                            if (a8) {
                                launch(project_rows_iu4_kernel<Site, S, G, GC, FS, false, true, true>, codes, deltas);
                                return;
                            }
                        }
                        launch(project_rows_iu4_kernel<Site, S, G, GC, FS, SD, true>, codes, deltas);
                        return;
                    }
                }
                launch(project_rows_iu4_kernel<Site, S, G, GC, FS, SD>, codes, deltas);
            };
            if constexpr (Site::rows * GC * 128U <= kIu4StageBytes) {  // staged FP16 rows must fit the LDS budget
                if constexpr (Site::rows >= 7U) {
                    const auto policy = execution.single_decode;
                    const unsigned outputs = site.segments.first[site.segments.count] - site.segments.first[0];
                    const bool device_qualified = policy == core::iu4_rows::SingleDecodePolicy::automatic &&
                        core::iu4_rows::measured_single_decode_admitted(Site::rows, G, outputs) && iu4_single_decode_device_qualified();
                    if (!a8 && core::iu4_rows::single_decode_applies(Site::rows, G, policy, outputs, device_qualified)) {
                        core::iu4_rows::single_decode_launches.fetch_add(1, std::memory_order_relaxed);
                        if (slot) go.template operator()<true, true>(slot->codes, slot->deltas);
                        else go.template operator()<false, true>(nullptr, nullptr);
                    } else {
                        if (slot) go.template operator()<true, false>(slot->codes, slot->deltas);
                        else go.template operator()<false, false>(nullptr, nullptr);
                    }
                } else {
                    if (slot) go.template operator()<true, false>(slot->codes, slot->deltas);
                    else go.template operator()<false, false>(nullptr, nullptr);
                }
            }
        };
        const auto dispatch = [&]<unsigned G>() {
            if constexpr (iu4_plan(Site::rows, G).GC != iu4_plan(Site::rows, G, core::iu4_rows::RowReduction::canonical).GC) {
                if (reduction == core::iu4_rows::RowReduction::canonical)
                    run.template operator()<G, core::iu4_rows::RowReduction::canonical>();
                else run.template operator()<G, core::iu4_rows::RowReduction::legacy>();
            } else run.template operator()<G, core::iu4_rows::RowReduction::legacy>();
        };
        switch (width / 64U) {
        case 16U: dispatch.template operator()<16U>(); break;
        case 32U: dispatch.template operator()<32U>(); break;
        case 40U: dispatch.template operator()<40U>(); break;
        case 48U: dispatch.template operator()<48U>(); break;
        case 64U: dispatch.template operator()<64U>(); break;
        case 96U: dispatch.template operator()<96U>(); break;
        case 128U: dispatch.template operator()<128U>(); break;
        case 144U: dispatch.template operator()<144U>(); break;
        default: return false;
        }
        if (!launched) return false;
        iu4_dispatches().fetch_add(1U, std::memory_order_relaxed);
        q6p::iu4::launches.fetch_add(1U, std::memory_order_relaxed);
        if (count_dispatch) q6p::iu4::decode_dense_launches.fetch_add(1U, std::memory_order_relaxed);
        return true;
    }
}

// Sites whose only per-segment member is output[segment][row] declare `iu4_partial_segments = true`: a launch of such a
// site may run a subset of its segments (core::iu4_rows::split_segments).
template <class Site> constexpr bool iu4_partial_segments_of() {
    if constexpr (requires { Site::iu4_partial_segments; }) return Site::iu4_partial_segments; else return false;
}
// The site restricted to segments order[0..count), in that order (outputs renumbered, output pointers carried along).
template <class Site> Site iu4_segment_subsite(const Site& site, const unsigned* order, unsigned count) {
    Site sub = site;
    sub.segments = {};
    core::iu4_rows::subset_first(site.segments.first, order, count, sub.segments.first);
    for (unsigned i = 0; i < count; ++i) {
        const unsigned m = order[i];
        sub.segments.weights[i] = site.segments.weights[m];
        sub.segments.types[i] = site.segments.types[m];
        for (unsigned r = 0; r < Site::rows; ++r) sub.output[i][r] = site.output[m][r];
    }
    sub.segments.count = count;
    sub.outputs = sub.segments.first[count];
    return sub;
}
// Partly copied launch: the copied segments run on INT4 here; `rest` gets the others for the caller's Q8_0 launch.
// False (nothing launched) when the site has every copy, none, or a calibration tap is open.
template <class Site>
bool launch_iu4_partial(const Site& site, hipStream_t stream, bool any_order, const DenseA8Slot* slot, Site& rest) {
    if constexpr (!iu4_partial_segments_of<Site>() || Site::rows > 8U || !iu4_group_of<Site>()) return false;
    else {
        static_assert(!requires { site.compact_segments; }, "IU4 partial segments: per-segment compact flags are not carried");
        if (!q6p::iu4::count() || q6p::iu4::suspended() || q6p::iu4::tap_active() || site.segments.count < 2U) return false;
        unsigned copied = 0U;
        for (unsigned m = 0; m < site.segments.count; ++m) {
            const auto t = q6p::iu4::find_rows(site.segments.weights[m]);
            if (t && t->cols == site.width && t->rows == site.segments.first[m + 1U] - site.segments.first[m] &&
                !site.segments.types[m])
                copied |= 1U << m;
        }
        const auto split = core::iu4_rows::split_segments(site.segments.count, copied);
        if (!split.partial()) return false;
        if (!launch_iu4_rows(iu4_segment_subsite(site, split.copied.data(), split.copied_count), stream, any_order, slot))
            return false;
        rest = iu4_segment_subsite(site, split.rest.data(), split.rest_count);
        return true;
    }
}


