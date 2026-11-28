// Isolated identity of the grouped decode glue of the HIP prepared attention (no model): one-row decode visits of one
// stream through the shared enqueue_prepared_gqa with the stage-by-stage sequence (glue off) and with the one grouped
// launch (glue on) store the same bits: prepared query / key / value / relative logits / sinks, the clipped relative
// features, both convolution histories, the failure word, for the base and the projected-bias backends, on local and
// full visits (dynamic taps, position scaled clips across the 8192 floor), with and without a failure word, with
// NaN / Inf operands next to finite ones. A two-row chunk inside the stream keeps the separate stages in both arms.
// The launches of the prepare stage are counted (captured graph nodes): the grouped arm launches exactly
// PreparedGqaGluePlan::launches_saved fewer kernels per one-row visit. `bench` times the prepare stage of both arms.
#include "strix/hip/legacy_intrinsics.hpp"
#include "strix/hip/legacy_launch.hpp"
#include "inkling2/inkling2_mini_attention_prepare_hip.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <span>
#include <vector>

namespace {

using namespace strix::inkling2;
namespace sf = strix::weight::scalar_float;
namespace gqa = strix::attn_core;

void ok(hipError_t e, const char* what) {
    if (e != hipSuccess) {
        std::fprintf(stderr, "FAIL mini-prepared-glue %s: %s\n", what, hipGetErrorString(e));
        std::exit(1);
    }
}

struct Rng {
    std::uint64_t s;
    std::uint32_t next() { s ^= s << 13; s ^= s >> 7; s ^= s << 17; return static_cast<std::uint32_t>(s >> 11); }
    float unit() { return static_cast<float>(next() & 0xFFFFFFU) / 16777216.0F * 2.0F - 1.0F; }
};

template <class T> T* device_copy(const std::vector<T>& host) {
    T* d = nullptr;
    ok(hipMalloc(&d, host.size() * sizeof(T) + 16U), "malloc");
    ok(hipMemcpy(d, host.data(), host.size() * sizeof(T), hipMemcpyHostToDevice), "upload");
    return d;
}
template <class T> T* device_zeros(std::size_t n) { return device_copy(std::vector<T>(n)); }

std::vector<std::uint16_t> weights_bf16(std::size_t n, float scale, Rng& rng, bool nan) {
    std::vector<std::uint16_t> w(n);
    for (auto& v : w) v = sf::bf16_encode(rng.unit() * scale);
    if (nan && n > 4096U) {
        constexpr std::uint16_t patterns[] = {0x7FC1U, 0xFFC1U, 0x7F81U, 0x7F80U, 0xFF80U};
        for (unsigned k = 0; k < 5U; ++k) w[(977U * (k + 1U)) % n] = patterns[k];
    }
    return w;
}

// The production backend with the glue decision forced by the fixture (the production one is an env opt-in).
template <class Base>
struct Arm : Base {
    bool glue{};
    bool decode_glue_admitted() const { return glue; }
};

struct Result {
    std::vector<std::uint32_t> bits;
    std::size_t prepare_nodes = 0;
    double us_per_visit = 0.0;
};

struct Operands {
    std::array<std::uint16_t*, MiniProjectionWeights::role_count> matrix{};
    std::uint16_t *query_gain{}, *relative_gain{};
    float *key_lags{}, *value_lags{};
};

Operands make_operands(Rng& rng, bool nan) {
    Operands o;
    using Role = MiniAttentionProjection;
    for (unsigned i = 0; i < o.matrix.size(); ++i) {
        const auto spec = mini_attention_projection_spec(static_cast<Role>(i));
        o.matrix[i] = device_copy(weights_bf16(std::size_t{spec.input_width} * spec.output_width, 0.04F, rng,
                                               nan && (static_cast<Role>(i) == Role::value ||
                                                       static_cast<Role>(i) == Role::relative_bias)));
    }
    std::vector<std::uint16_t> gain(kQueryWidth), rgain(kQueryHeads * kRelativeWidth);
    for (auto& g : gain) g = sf::bf16_encode(0.5F + 0.5F * std::abs(rng.unit()));
    for (auto& g : rgain) g = sf::bf16_encode(0.5F + 0.5F * std::abs(rng.unit()));
    o.query_gain = device_copy(gain);
    o.relative_gain = device_copy(rgain);
    const auto lags = [&](std::size_t channels) {
        std::vector<float> l(channels * kConvTaps);
        for (auto& v : l) v = rng.unit() * 0.5F;
        return device_copy(l);
    };
    o.key_lags = lags(kKvWidth);
    o.value_lags = lags(kKvWidth);
    return o;
}

void release(Operands& o) {
    for (auto* m : o.matrix) (void)hipFree(m);
    for (void* p : {static_cast<void*>(o.query_gain), static_cast<void*>(o.relative_gain),
                    static_cast<void*>(o.key_lags), static_cast<void*>(o.value_lags)})
        (void)hipFree(p);
}

void append(Result& r, const float* device, std::size_t n) {
    std::vector<float> host(n);
    ok(hipMemcpy(host.data(), device, n * sizeof(float), hipMemcpyDeviceToHost), "download");
    for (const float v : host) r.bits.push_back(sf::f2u(v));
}

std::size_t graph_nodes(hipStream_t stream, const auto& body) {
    ok(hipStreamBeginCapture(stream, hipStreamCaptureModeRelaxed), "begin capture");
    body();
    hipGraph_t graph{};
    ok(hipStreamEndCapture(stream, &graph), "end capture");
    std::size_t count = 0;
    ok(hipGraphGetNodes(graph, nullptr, &count), "graph nodes");
    ok(hipGraphDestroy(graph), "graph destroy");
    return count;
}

template <class MakeBackend>
Result run_arm(const Operands& o, bool full, unsigned first_position, std::span<const unsigned> chunks,
               const std::vector<float>& input_all, bool glue, bool with_failure, MakeBackend make_backend,
               bool projected, unsigned bench_iterations, hipStream_t stream) {
    const unsigned max_rows = *std::max_element(chunks.begin(), chunks.end());
    float* x = device_zeros<float>(std::size_t{max_rows} * kHiddenWidth);
    MiniProjectionWeights weights;
    for (unsigned i = 0; i < o.matrix.size(); ++i) weights.matrix[i] = o.matrix[i];
    weights.query_gain = o.query_gain;
    weights.relative_gain = o.relative_gain;
    weights.key_convolution = o.key_lags;
    weights.value_convolution = o.value_lags;
    float* raw_keys = device_zeros<float>(std::size_t{max_rows} * kKvWidth);
    float* raw_values = device_zeros<float>(std::size_t{max_rows} * kKvWidth);
    float* dyn_keys = device_zeros<float>(std::size_t{max_rows} * kKvHeads * kConvTaps);
    float* dyn_values = device_zeros<float>(std::size_t{max_rows} * kKvHeads * kConvTaps);
    float* features = device_zeros<float>(std::size_t{max_rows} * kQueryHeads * kRelativeWidth);
    float* key_history = device_zeros<float>((kConvTaps - 1U) * kKvWidth);
    float* value_history = device_zeros<float>((kConvTaps - 1U) * kKvWidth);
    const MiniProjectionWorkspace work{raw_keys, raw_values, dyn_keys, dyn_values, features, key_history, value_history};
    float* query = device_zeros<float>(std::size_t{max_rows} * kQueryWidth);
    float* key = device_zeros<float>(std::size_t{max_rows} * kKvWidth);
    float* value = device_zeros<float>(std::size_t{max_rows} * kKvWidth);
    float* logits = device_zeros<float>(std::size_t{max_rows} * kQueryHeads * kRelativeExtent);
    float* sinks = device_zeros<float>(std::size_t{max_rows} * kQueryHeads);
    float* gate_logits = device_zeros<float>(std::size_t{max_rows} * kQueryWidth);
    const MiniPreparedAttention prepared{query, key, value, logits, sinks, gate_logits};
    unsigned* failure = device_zeros<unsigned>(1);
    const auto backend = make_backend(glue);
    Result result;
    unsigned position = first_position, offset = 0;
    for (const unsigned rows : chunks) {
        ok(hipMemcpy(x, input_all.data() + std::size_t{offset} * kHiddenWidth, std::size_t{rows} * kHiddenWidth * 4U,
                     hipMemcpyHostToDevice), "x");
        const MiniProjectionInputs inputs{x, x, x};
        const auto stage = [&] {
            ok(gqa::enqueue_prepared_gqa<MiniPreparedGqaShape>(backend, full, position, rows, inputs, weights, work,
                                                               prepared, with_failure ? failure : nullptr), "prepare");
        };
        if (rows == 1U) result.prepare_nodes += graph_nodes(stream, stage);
        stage();
        ok(hipStreamSynchronize(stream), "sync");
        append(result, query, std::size_t{rows} * kQueryWidth);
        append(result, key, std::size_t{rows} * kKvWidth);
        append(result, value, std::size_t{rows} * kKvWidth);
        append(result, features, std::size_t{rows} * kQueryHeads * kRelativeWidth);
        if (!projected) append(result, logits, std::size_t{rows} * kQueryHeads * kRelativeExtent);
        append(result, sinks, std::size_t{rows} * kQueryHeads);
        append(result, key_history, (kConvTaps - 1U) * kKvWidth);
        append(result, value_history, (kConvTaps - 1U) * kKvWidth);
        unsigned word = 0;
        ok(hipMemcpy(&word, failure, 4, hipMemcpyDeviceToHost), "failure");
        result.bits.push_back(word);
        position += rows;
        offset += rows;
    }
    if (bench_iterations != 0U) {
        const MiniProjectionInputs inputs{x, x, x};
        const auto stage = [&] {
            ok(gqa::enqueue_prepared_gqa<MiniPreparedGqaShape>(backend, full, position, 1U, inputs, weights, work,
                                                               prepared, with_failure ? failure : nullptr), "bench prepare");
        };
        for (unsigned i = 0; i < 200U; ++i) stage();
        ok(hipStreamSynchronize(stream), "bench warm");
        const auto begin = std::chrono::steady_clock::now();
        for (unsigned i = 0; i < bench_iterations; ++i) stage();
        ok(hipStreamSynchronize(stream), "bench sync");
        const std::chrono::duration<double, std::micro> elapsed = std::chrono::steady_clock::now() - begin;
        result.us_per_visit = elapsed.count() / bench_iterations;
    }
    for (void* p : {static_cast<void*>(x), static_cast<void*>(raw_keys), static_cast<void*>(raw_values),
                    static_cast<void*>(dyn_keys), static_cast<void*>(dyn_values), static_cast<void*>(features),
                    static_cast<void*>(key_history), static_cast<void*>(value_history), static_cast<void*>(query),
                    static_cast<void*>(key), static_cast<void*>(value), static_cast<void*>(logits),
                    static_cast<void*>(sinks), static_cast<void*>(gate_logits), static_cast<void*>(failure)})
        (void)hipFree(p);
    return result;
}

template <class MakeBackend>
bool compare(const char* variant, const Operands& o, bool full, unsigned first, std::span<const unsigned> chunks, bool nan,
             bool with_failure, Rng& rng, MakeBackend make_backend, bool projected, hipStream_t stream) {
    unsigned total = 0;
    for (const auto c : chunks) total += c;
    std::vector<float> input(std::size_t{total} * kHiddenWidth);
    for (auto& v : input) v = rng.unit();
    if (nan) {
        constexpr std::uint32_t patterns[] = {0x7FC12345U, 0xFFC12345U, 0x7F800001U, 0x7F800000U, 0xFF800000U};
        for (unsigned k = 0; k < 5U; ++k)
            input[(std::size_t{1U + 3U * k} % total) * kHiddenWidth + 11U * k] = sf::u2f(patterns[k]);
    }
    const auto off = run_arm(o, full, first, chunks, input, false, with_failure, make_backend, projected, 0U, stream);
    const auto on = run_arm(o, full, first, chunks, input, true, with_failure, make_backend, projected, 0U, stream);
    std::size_t one_row = 0;
    for (const auto c : chunks) one_row += c == 1U ? 1U : 0U;
    using Plan = gqa::PreparedGqaGluePlan<MiniPreparedGqaShape>;
    const std::size_t saved = Plan::launches_saved(!projected);
    const bool counted = off.prepare_nodes == on.prepare_nodes + one_row * saved;
    // Equal bits, except that two NaNs (whatever their payloads) are one outcome: which payload an operation returns for
    // two NaN operands of different payloads is the compiler's operand order (a commutative FP32 operation may be
    // emitted either way in two kernels); no finite value, infinity or NaN-ness depends on it. Counted apart.
    const auto is_nan = [](std::uint32_t b) { return (b & 0x7fffffffU) > 0x7f800000U; };
    std::size_t differing = 0, payload_only = 0, nans = 0, shown = 0;
    for (std::size_t i = 0; i < std::min(off.bits.size(), on.bits.size()); ++i) {
        if (off.bits[i] == on.bits[i]) continue;
        ++differing;
        const bool both_nan = is_nan(off.bits[i]) && is_nan(on.bits[i]);
        payload_only += both_nan ? 1U : 0U;
        if (shown++ < 3U)
            std::printf("  diff index %zu off=%08x on=%08x %s\n", i, off.bits[i], on.bits[i], both_nan ? "(NaN payload)" : "");
    }
    for (const auto b : on.bits) nans += is_nan(b) ? 1U : 0U;
    const bool reached = !nan || nans != 0U;
    const bool pass = off.bits.size() == on.bits.size() && differing == payload_only && counted && reached;
    std::printf("glue-prepared %s %s %s pos=%u chunks=%zu nan=%d failure=%d outputs=%zu differing=%zu "
                "nan_payload_only=%zu nan_outputs=%zu prepare_launches off=%zu on=%zu expected_saved=%zu\n",
                pass ? "PASS" : "FAIL", variant, full ? "full" : "local", first, chunks.size(), nan ? 1 : 0,
                with_failure ? 1 : 0, off.bits.size(), differing, payload_only, nans, off.prepare_nodes,
                on.prepare_nodes, one_row * saved);
    return pass;
}

}  // namespace

int main(int argc, char** argv) {
    const bool bench = argc > 1 && std::strcmp(argv[1], "bench") == 0;
    hipStream_t stream{};
    ok(hipStreamCreate(&stream), "stream");
    Rng rng{0x9E3779B97F4A7C15ULL};
    bool all = true;
    namespace detail_ = strix::inkling2::detail;
    const auto base = [&](bool glue) { return Arm<detail_::MiniPreparedHipBackend>{{{stream}, true}, glue}; };
    const auto projected_backend = [&](bool glue) {
        return Arm<detail_::MiniPreparedHipProjectedBackend>{{{{stream}, true}}, glue};
    };
    const std::vector<std::vector<unsigned>> shapes = {
        {1U, 1U, 1U, 1U, 1U, 1U, 1U, 1U}, {1U, 1U, 2U, 1U, 1U, 3U, 1U}};
    for (const bool nan : {false, true}) {
        auto operands = make_operands(rng, nan);
        for (const bool full : {false, true}) {
            for (const unsigned first : {0U, 8189U}) {
                for (const auto& chunks : shapes) {
                    for (const bool with_failure : {true, false}) {
                        all = compare("base", operands, full, first, chunks, nan, with_failure, rng, base, false, stream) && all;
                        all = compare("projected-bias", operands, full, first, chunks, nan, with_failure, rng,
                                      projected_backend, true, stream) && all;
                    }
                }
            }
        }
        release(operands);
    }
    if (bench) {
        // ABAB of the prepare stage alone (projections included, identical in both arms): microseconds per one-row visit.
        auto operands = make_operands(rng, false);
        const std::vector<unsigned> one{1U};
        std::vector<float> input(kHiddenWidth);
        for (auto& v : input) v = rng.unit();
        for (const bool full : {false, true}) {
            double sum[2] = {0.0, 0.0};
            for (unsigned round = 0; round < 6U; ++round) {
                for (const bool glue : {round % 2U == 0U, round % 2U != 0U}) {
                    const auto r = run_arm(operands, full, 1000U, one, input, glue, true, base, false, 3000U, stream);
                    sum[glue ? 1 : 0] += r.us_per_visit;
                    std::printf("bench %s glue=%d us_per_visit=%.3f\n", full ? "full" : "local", glue ? 1 : 0, r.us_per_visit);
                }
            }
            std::printf("bench-mean %s off=%.3f on=%.3f delta=%.3f us/visit (x48 = %.3f ms/step)\n", full ? "full" : "local",
                        sum[0] / 6.0, sum[1] / 6.0, (sum[0] - sum[1]) / 6.0, (sum[0] - sum[1]) / 6.0 * 48.0 / 1000.0);
        }
        release(operands);
    }
    std::puts(all ? "mini_prepared_glue_hip: PASS" : "mini_prepared_glue_hip: FAIL");
    ok(hipStreamDestroy(stream), "destroy");
    return all ? 0 : 1;
}
