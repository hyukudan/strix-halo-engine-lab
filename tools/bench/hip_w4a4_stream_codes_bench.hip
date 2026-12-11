// No-model bench of the streamed W4A4 encoder (grouped_iu4a4_csr::hip::enqueue_stream_gguf: one layer's gate / up and
// down codes from the stored GGUF experts at the resident steps). Production-sized banks with distinct pseudo-random
// data per expert and matrix (the working set is far above the 32 MiB MALL, so the cache does not flatter a pass),
// one shared layer scratch, the step table of each configuration searched on the device once
// (enqueue_stream_gguf_steps). Configurations run interleaved (the order rotates every round), warm-up rounds are
// discarded, each launch is timed alone with HIP events.
//   ds41      IQ2_XXS gate / up, Q2_K down (the DeepSeek routed bank)
//   iq2_xxs   IQ2_XXS for all three matrices
//   q2_k      Q2_K for all three matrices
//   q8_0      Q8_0 for all three matrices
// Per configuration: min / median / mean ms of the encode, effective GB/s (stored experts read + codes written + steps
// read, over the median) and the FNV-1a 64 digest of the encoded scratch and of the step table, so two builds of the
// encoder are compared bit for bit from the printed lines (the digest after the first and the last run must agree).
// Class: BASE (no model, no oracle; tests/moe_core/w4a4_stream_codes_edge_hip.hip is the oracle). Exit 77 without a
// HIP device, 2 on bad arguments or too little device memory.
//   --experts N (192)  --hidden H (5120)  --inter I (2304)  --repeats R (7)  --warmup W (1)
//   --configs a,b,...  (ds41,iq2_xxs,q2_k,q8_0)  --rule amax|mse_clip (amax)  --seed S (1)  --no-digest
#include "strix/hip/legacy_intrinsics.hpp"  // STRIX_HIP_WMMA_IU4 of core/iu4a4_dense.hpp
#include "moe_core/grouped_iu4a4_csr.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace {
namespace csr = strix::moe_core::grouped_iu4a4_csr;
namespace g64 = strix::moe_core::grouped_iu4_g64;
namespace hg = strix::hip_ggml;

void ok(hipError_t e, const char* what) {
    if (e == hipSuccess) return;
    std::fprintf(stderr, "%s: %s\n", what, hipGetErrorString(e));
    std::exit(1);
}
__host__ __device__ inline std::uint64_t mix(std::uint64_t z) {  // splitmix64 finaliser
    z = (z ^ (z >> 30U)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27U)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31U);
}
// Pseudo-random blocks of one ggml type; every FP16 scale field is a finite positive value in [2^-13, 2^-9) (the other
// bytes of IQ2_XXS / Q2_K / Q8_0 blocks are valid for any value).
__global__ void fill_bank(std::uint8_t* p, std::size_t blocks, unsigned block_bytes, std::uint32_t type, std::uint64_t seed) {
    for (std::size_t i = std::size_t{blockIdx.x} * blockDim.x + threadIdx.x; i < blocks; i += std::size_t{gridDim.x} * blockDim.x) {
        std::uint8_t* x = p + i * block_bytes;
        std::uint64_t h = 0;
        for (unsigned j = 0; j < block_bytes; ++j) {
            if (j % 8U == 0U) h = mix(seed + 0x9E3779B97F4A7C15ULL * (i * 8U + j / 8U + 1U));
            x[j] = static_cast<std::uint8_t>(h >> (8U * (j % 8U)));
        }
        const std::uint64_t s = mix(seed ^ (i + 0x5851F42D4C957F2DULL));
        const auto put = [&](unsigned at, std::uint64_t r) {
            const unsigned half = ((2U + static_cast<unsigned>(r % 4U)) << 10U) | static_cast<unsigned>((r >> 2U) % 1024U);
            x[at] = static_cast<std::uint8_t>(half & 0xFFU);
            x[at + 1U] = static_cast<std::uint8_t>(half >> 8U);
        };
        if (type == hg::type_q2_k) {
            put(80U, s);
            put(82U, s >> 16U);
        } else {
            put(0U, s);
        }
    }
}
std::uint64_t fnv1a(const std::vector<std::uint8_t>& bytes) {
    std::uint64_t h = 14695981039346656037ULL;
    for (const std::uint8_t b : bytes) h = (h ^ b) * 1099511628211ULL;
    return h;
}
template <class T> std::uint64_t device_digest(const T* p, std::size_t count) {
    std::vector<std::uint8_t> host(count * sizeof(T));
    ok(hipMemcpy(host.data(), p, host.size(), hipMemcpyDeviceToHost), "digest copy");
    return fnv1a(host);
}

struct Config {
    std::string name;
    std::uint32_t gate_up_type, down_type;
};
const char* type_name(std::uint32_t t) { return t == hg::type_iq2_xxs ? "IQ2_XXS" : t == hg::type_q2_k ? "Q2_K" : "Q8_0"; }
bool config_of(std::string_view name, Config& c) {
    if (name == "ds41") c = {"ds41", hg::type_iq2_xxs, hg::type_q2_k};
    else if (name == "iq2_xxs") c = {"iq2_xxs", hg::type_iq2_xxs, hg::type_iq2_xxs};
    else if (name == "q2_k") c = {"q2_k", hg::type_q2_k, hg::type_q2_k};
    else if (name == "q8_0") c = {"q8_0", hg::type_q8_0, hg::type_q8_0};
    else return false;
    return true;
}
// One stored bank per (type, role); a role is gate, up or down. Shared by every configuration that reads it.
struct Bank {
    std::uint32_t type;
    unsigned role;
    std::uint8_t* p;
    std::size_t row_bytes;
};

}  // namespace

int main(int argc, char** argv) {
    unsigned experts = 192U, hidden = 5120U, inter = 2304U, repeats = 7U, warmup = 1U;
    std::uint64_t seed = 1U;
    bool digest = true;
    std::string configs = "ds41,iq2_xxs,q2_k,q8_0";
    auto rule = csr::rot::WeightRule::amax;
    for (int i = 1; i < argc; ++i) {
        const std::string_view a = argv[i];
        const auto value = [&]() -> const char* {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "%s needs a value\n", argv[i]);
                std::exit(2);
            }
            return argv[++i];
        };
        const auto number = [&]() { return static_cast<unsigned>(std::strtoul(value(), nullptr, 10)); };
        if (a == "--experts") experts = number();
        else if (a == "--hidden") hidden = number();
        else if (a == "--inter") inter = number();
        else if (a == "--repeats") repeats = number();
        else if (a == "--warmup") warmup = number();
        else if (a == "--seed") seed = std::strtoull(value(), nullptr, 10);
        else if (a == "--configs") configs = value();
        else if (a == "--no-digest") digest = false;
        else if (a == "--rule") {
            const std::string_view r = value();
            if (r == "amax") rule = csr::rot::WeightRule::amax;
            else if (r == "mse_clip") rule = csr::rot::WeightRule::mse_clip;
            else {
                std::fprintf(stderr, "--rule amax|mse_clip\n");
                return 2;
            }
        } else {
            std::fprintf(stderr, "unknown argument %s (see the header of tools/bench/hip_w4a4_stream_codes_bench.hip)\n", argv[i]);
            return 2;
        }
    }
    std::vector<Config> list;
    for (std::size_t at = 0; at <= configs.size();) {
        const std::size_t end = std::min(configs.find(',', at), configs.size());
        Config c{};
        if (!config_of(std::string_view(configs).substr(at, end - at), c)) {
            std::fprintf(stderr, "unknown configuration in --configs %s\n", configs.c_str());
            return 2;
        }
        list.push_back(c);
        at = end + 1U;
    }
    if (experts == 0U || experts > 65535U || repeats == 0U || !csr::supported(hidden, inter) || hidden % 256U != 0U ||
        inter % 256U != 0U) {
        std::fprintf(stderr, "bad shape: experts %u, hidden %u, inter %u (W4A4 shape, multiples of 256), repeats %u\n", experts,
                     hidden, inter, repeats);
        return 2;
    }
    int count = 0;
    if (hipGetDeviceCount(&count) != hipSuccess || count == 0) {
        std::printf("SKIP no HIP device\n");
        return 77;
    }
    hipDeviceProp_t prop{};
    ok(hipGetDeviceProperties(&prop, 0), "device properties");

    // Banks.
    std::vector<Bank> banks;
    std::size_t bank_bytes = 0;
    const auto bank_size = [&](std::uint32_t type, unsigned role) {
        const auto g = hg::geometry(type);
        const unsigned width = role == 2U ? inter : hidden;
        const std::size_t rows = std::size_t{experts} * (role == 2U ? hidden : inter);
        return std::pair<std::size_t, std::size_t>{rows * (width / g.elements) * g.bytes, std::size_t{width / g.elements} * g.bytes};
    };
    const auto need = [&](std::uint32_t type, unsigned role) {
        for (const Bank& b : banks)
            if (b.type == type && b.role == role) return;
        banks.push_back({type, role, nullptr, bank_size(type, role).second});
        bank_bytes += bank_size(type, role).first;
    };
    for (const Config& c : list) {
        need(c.gate_up_type, 0U);
        need(c.gate_up_type, 1U);
        need(c.down_type, 2U);
    }
    const auto layout = csr::stream_layout(experts, hidden, inter, true);
    const std::size_t step_floats = csr::step_table_floats(experts, hidden, inter, true);
    const std::size_t total = bank_bytes + layout.bytes + list.size() * step_floats * 4U;
    std::size_t free_bytes = 0, device_bytes = 0;
    ok(hipMemGetInfo(&free_bytes, &device_bytes), "memory info");
    std::printf("device %s (%s), %d CUs, %d MHz; experts %u, hidden %u, inter %u, rule %s, seed %llu\n", prop.name, prop.gcnArchName,
                prop.multiProcessorCount, prop.clockRate / 1000, experts, hidden, inter,
                rule == csr::rot::WeightRule::amax ? "amax" : "mse_clip", static_cast<unsigned long long>(seed));
    std::printf("device memory: %.2f GiB banks + %.2f GiB code scratch + %.2f GiB steps (%.2f GiB free)\n",
                static_cast<double>(bank_bytes) / 1073741824.0, static_cast<double>(layout.bytes) / 1073741824.0,
                static_cast<double>(list.size() * step_floats * 4U) / 1073741824.0, static_cast<double>(free_bytes) / 1073741824.0);
    if (total > free_bytes) {
        std::fprintf(stderr, "not enough device memory: lower --experts or --configs\n");
        return 2;
    }
    std::uint64_t bank_seed = seed * 0x100000001B3ULL;
    for (Bank& b : banks) {
        const std::size_t bytes = bank_size(b.type, b.role).first;
        void* p = nullptr;
        ok(hipMalloc(&p, bytes), "bank");
        b.p = static_cast<std::uint8_t*>(p);
        const auto g = hg::geometry(b.type);
        fill_bank<<<dim3(4096), dim3(256), 0, nullptr>>>(b.p, bytes / g.bytes, g.bytes, b.type, ++bank_seed);
        ok(hipGetLastError(), "fill bank");
    }
    void* scratch_p = nullptr;
    ok(hipMalloc(&scratch_p, layout.bytes), "code scratch");
    auto* scratch = static_cast<std::uint8_t*>(scratch_p);
    const auto bank_of = [&](std::uint32_t type, unsigned role) -> const Bank& {
        for (const Bank& b : banks)
            if (b.type == type && b.role == role) return b;
        std::abort();
    };

    // Per configuration: the stored experts and the step table searched on the device.
    struct Run {
        Config c;
        csr::hip::StoredExperts w;
        float* steps;
        std::size_t bytes;  // read + written by one encode
        std::vector<float> ms;
        std::uint64_t first{}, last{}, step_digest{};
    };
    std::vector<Run> runs;
    for (const Config& c : list) {
        Run r{c, {}, nullptr, 0, {}, 0, 0, 0};
        const Bank &g = bank_of(c.gate_up_type, 0U), &u = bank_of(c.gate_up_type, 1U), &d = bank_of(c.down_type, 2U);
        r.w.gate = {g.p, std::size_t{inter} * g.row_bytes, g.row_bytes};
        r.w.up = {u.p, std::size_t{inter} * u.row_bytes, u.row_bytes};
        r.w.down = {d.p, std::size_t{hidden} * d.row_bytes, d.row_bytes};
        r.w.gate_up_type = c.gate_up_type;
        r.w.down_type = c.down_type;
        void* p = nullptr;
        ok(hipMalloc(&p, step_floats * 4U), "steps");
        r.steps = static_cast<float*>(p);
        ok(csr::hip::enqueue_stream_gguf_steps(r.w, experts, hidden, inter, true, rule, rule, r.steps, nullptr), "stream steps");
        r.bytes = std::size_t{experts} * (2U * std::size_t{inter} * g.row_bytes + std::size_t{hidden} * d.row_bytes) +
                  std::size_t{experts} * (g64::code_bytes(hidden, 2U * inter) + g64::code_bytes(inter, hidden)) + step_floats * 4U;
        runs.push_back(std::move(r));
    }
    ok(hipDeviceSynchronize(), "setup");
    if (digest)
        for (Run& r : runs) r.step_digest = device_digest(r.steps, step_floats);

    hipEvent_t start{}, stop{};
    ok(hipEventCreate(&start), "event");
    ok(hipEventCreate(&stop), "event");
    const unsigned rounds = warmup + repeats;
    for (unsigned round = 0; round < rounds; ++round)
        for (std::size_t k = 0; k < runs.size(); ++k) {
            Run& r = runs[(k + round) % runs.size()];
            ok(hipEventRecord(start, nullptr), "record");
            ok(csr::hip::enqueue_stream_gguf(r.w, experts, hidden, inter, true, r.steps, scratch, nullptr), "stream codes");
            ok(hipEventRecord(stop, nullptr), "record");
            ok(hipEventSynchronize(stop), "sync");
            float ms = 0.0F;
            ok(hipEventElapsedTime(&ms, start, stop), "elapsed");
            if (round >= warmup) r.ms.push_back(ms);
            if (digest && round == 0U) r.first = device_digest(scratch, layout.bytes);
            if (digest && round + 1U == rounds) r.last = device_digest(scratch, layout.bytes);
        }

    std::printf("%-8s %-8s %-8s %9s %9s %9s %9s %18s %18s\n", "config", "gate/up", "down", "min ms", "median ms", "mean ms", "GB/s",
                "codes fnv1a64", "steps fnv1a64");
    bool stable = true;
    for (Run& r : runs) {
        std::vector<float> s = r.ms;
        std::sort(s.begin(), s.end());
        const double median = s.size() % 2U ? s[s.size() / 2U] : 0.5 * (static_cast<double>(s[s.size() / 2U - 1U]) + s[s.size() / 2U]);
        double mean = 0.0;
        for (const float v : s) mean += v;
        mean /= static_cast<double>(s.size());
        std::printf("%-8s %-8s %-8s %9.3f %9.3f %9.3f %9.1f 0x%016llx 0x%016llx%s\n", r.c.name.c_str(), type_name(r.c.gate_up_type),
                    type_name(r.c.down_type), static_cast<double>(s.front()), median, mean,
                    static_cast<double>(r.bytes) / (median * 1e6), static_cast<unsigned long long>(r.last),
                    static_cast<unsigned long long>(r.step_digest), digest && r.first != r.last ? "  UNSTABLE" : "");
        stable = stable && r.first == r.last;
    }
    std::printf("class BASE, %u interleaved timed rounds after %u warm-up; "
                "GB/s = (experts read + codes written + steps read) / median\n",
                repeats, warmup);
    ok(hipEventDestroy(start), "event");
    ok(hipEventDestroy(stop), "event");
    for (Run& r : runs) ok(hipFree(r.steps), "free");
    for (Bank& b : banks) ok(hipFree(b.p), "free");
    ok(hipFree(scratch), "free");
    if (!stable) {
        std::fprintf(stderr, "encoded codes differ between the first and the last run of a configuration\n");
        return 1;
    }
    return 0;
}
