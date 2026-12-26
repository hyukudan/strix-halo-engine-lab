#ifdef STRIX_HAVE_TIERSTREAM_HIP
#include "strix/ds41_landing.hpp"
#include "strix/ds41_prefill.hpp"
#include <hip/hip_runtime.h>
#if __has_include(<tierstream/dg_matrix.h>)
#include "../../hip/core/early_gate_up.hpp"
#include "strix/tier/early_row.hpp"
#endif
#include <strix/env_flags.hpp>
#include "strix/tier/deferred_admit.hpp"
#include "ds41_strix.hpp"
#include "strix/tier/route_heat.cuh"
#include "../../hip/core/subset_streamer.hpp"
#include "../../hip/core/shadow_advice.hpp"
#include "../../hip/core/prefill_banks.hpp"
#if __has_include(<tierstream/transient_arena_lease.hpp>)
#include <tierstream/transient_arena_lease.hpp>
#define STRIX_TS_PROMPT_TAIL 1
#endif
#include "strix/moe/hip_b17_short.hpp"
#include "strix/ds41_tier_order.hpp"
#include "strix/exec/layer_span_prefill.hpp"
#include "strix/serve/json.hpp"
#include <recipes/ds41_strix.hpp>
#include <recipes/ds41_strix_ep2.hpp>
#include <algorithm>
#include <array>
#include <cstdio>
#include <fstream>
#include <future>
#include <utility>
#include <mutex>
#include <numeric>
#include <stdexcept>

namespace strix::deepseek41 {
namespace {
constexpr unsigned layers = 40, experts = 384, top_k = 6;
constexpr std::uint64_t matrix = 5120ULL * 2304 / 32 * 17;
void require_ts(ts_status status) {
    if (status != TS_OK) throw std::runtime_error(std::string("native experts: ") + ts_last_error());
}
void require_hip(hipError_t status) {
    if (status != hipSuccess) throw std::runtime_error(hipGetErrorString(status));
}
const serve::Json& field(const serve::Json& j, const char* name) {
    const auto* v = j.find(name);
    if (!v) throw std::invalid_argument(std::string("native descriptor missing ") + name);
    return *v;
}

using Descriptor = std::unique_ptr<ts_desc, decltype(&ts_desc_free)>;
serve::Json read_descriptor(const std::filesystem::path& path, Descriptor& desc, std::string& identity, bool slim) {
    std::ifstream input(path);
    if (!input) throw std::runtime_error("cannot open native expert descriptor");
    const std::string text{std::istreambuf_iterator<char>(input), {}};
    auto doc = serve::parse_json(text);
    const auto& banks = field(doc, "layers").as_array();
    if (banks.size() != layers) throw std::invalid_argument("native experts require 40 layers");
    for (unsigned i = 0; i < layers; ++i) {
        const auto& parts = field(banks[i], "parts").as_array();
        if (parts.size() != 1 || field(parts.front(), "format").as_string() != "x-ds41-mxfp4-b17" ||
            field(banks[i], "index").as_int() != i || field(banks[i], "top_k").as_int() != top_k ||
            field(banks[i], "n_units").as_int() != experts || field(parts.front(), "bytes").as_int() != 3 * matrix)
            throw std::invalid_argument("native experts require DS41 b17 w1/w2/w3 units");
    }
    if (slim) {
        const auto& files = field(doc, "sources").as_array();
        if (files.size() != layers) throw std::invalid_argument("native slim source count");
        for (unsigned i = 0; i < layers; ++i) {
            const auto& part = field(banks[i], "parts").as_array().front();
            if (field(part, "source").as_int() != i || field(part, "offset").as_int() != 0 ||
                field(part, "stride").as_int() != 3 * matrix ||
                std::filesystem::file_size(field(files[i], "path").as_string()) != experts * 3 * matrix)
                throw std::invalid_argument("invalid native slim bank");
        }
    }
    ts_desc* d = nullptr;
    require_ts(ts_desc_from_json(text.data(), text.size(), &d));
    desc.reset(d);
    std::uint64_t hash = 14695981039346656037ULL;
    for (char c : text) hash = (hash ^ static_cast<unsigned char>(c)) * 1099511628211ULL;
    identity = "ds41-native-b17-v1-" + std::to_string(hash);
    return doc;
}
}

std::string HipTierSite::slim_identity(const std::filesystem::path& path) {
    Descriptor desc(nullptr, ts_desc_free);
    std::string identity;
    read_descriptor(path, desc, identity, true);
    return identity;
}
struct HipTierSite::State {
#if __has_include(<tierstream/dg_matrix.h>)
    using Early = tier::EarlyGateUpDispatcher<tier::HipEarlySlot>;
    std::unique_ptr<Early> early; // must outlive ctx
#endif
    std::unique_ptr<ts_desc, decltype(&ts_desc_free)> desc{nullptr, ts_desc_free};
    std::unique_ptr<ts_ctx, decltype(&ts_close)> ctx{nullptr, ts_close};
    ts_dg_device_view view{};
    const unsigned char* file_tiers = nullptr;
    const unsigned* file_counts = nullptr;
    spec::MissSample retired{};
    bool budget_drafts = false;
    unsigned* retired_files = nullptr;
    unsigned long long skipped = 0, files = 0, windows = 0, replays = 0;
    std::unique_ptr<::strix::hip::core::SubsetStreamer> subsets;
    struct SubsetStage {
        unsigned count = 0;
        unsigned groups[experts]{};
        std::uint8_t ready[experts]{};
    };
    SubsetStage* subset_stage = nullptr;
    std::vector<unsigned> subset_misses;
    hipEvent_t subset_done = nullptr;
    hipStream_t subset_stream = nullptr;
    bool subset_pending = false;
    std::vector<::strix::moe::SubsetSource> sources;
    std::unique_ptr<::strix::hip::core::PrefillBanks> banks;
#ifdef STRIX_TS_PROMPT_TAIL
    ts::TransientArenaLease prompt_tail;
#endif
    unsigned warm_layer = layers;
    std::vector<unsigned> warm_ids;
    std::uint64_t prompt_generation = 0;
    std::mutex boundary;
    ::strix::tier::BailoutMailbox* mailbox = nullptr;
    ::strix::tier::BailoutMailbox* reply = nullptr;
    int* directory = nullptr;
    unsigned* local_ids = nullptr;
    ::strix::tier::DeferredAdmitTracker deferred_admit{::strix::tier::spec_deferred_admit_enabled()};
    unsigned* deferred_ids = nullptr;
    std::vector<std::uint8_t> deferred_resident;
    unsigned pass_row_capacity = 0;
    unsigned pass_rows = 1;
    bool pass_speculative = false;
    ts_dg_stats before{};
    unsigned long long passes = 0, launches = 0, cold = 0, probes = 0;
    ::strix::tier::Protection protection;
    unsigned prompt_experts = 0, prompt_prefix = 0;
    hipEvent_t consumer_done = nullptr, map_ready = nullptr;
    void consumer_fence(void* stream) {
        if (!consumer_done) require_hip(hipEventCreateWithFlags(&consumer_done, hipEventDisableTiming));
        require_hip(hipEventRecord(consumer_done, static_cast<hipStream_t>(stream)));
    }
    void snapshot_fence(void* stream) {
        auto queue = static_cast<hipStream_t>(stream);
        if (!map_ready) require_hip(hipEventCreateWithFlags(&map_ready, hipEventDisableTiming));
        require_hip(hipEventRecord(map_ready, queue));
    }
    void subset_fence(hipStream_t queue) {
        require_hip(hipEventRecord(subset_done, queue));
        subset_stream = queue;
        subset_pending = true;
    }
    void drain_subset() {
        if (!subset_pending) return;
        require_hip(hipEventSynchronize(subset_done));
        subset_pending = false;
        subset_stream = nullptr;
    }
    // Estimate the current consumer's share of the ring. Existing hits
    // can themselves be transient, so TierStream still decides admission.
    unsigned consumer_misses = 0;
    unsigned prompt_pending = layers;
    unsigned prompt_full = 0, prompt_split = 0, prompt_refused = 0;
    unsigned long long* heat = nullptr;
    std::string save_path, sha;

    void save() const {
        std::uint32_t n = 0;
        require_ts(ts_dg_seed_order(ctx.get(), nullptr, 0, &n));
        std::vector<ts_dg_unit> units(n);
        require_ts(ts_dg_seed_order(ctx.get(), units.data(), n, &n));
        ::strix::tier::Keys keys;
        for (auto u : units)
            keys.push_back(static_cast<unsigned>(u.gated)*local_count + static_cast<unsigned>(u.unit));
        const ::strix::tier::Slice slice{experts, first_expert, local_count};
        ::strix::tier::Heat counts(layers * experts);
        require_hip(hipMemcpy(counts.data(), heat, counts.size() * sizeof(*heat), hipMemcpyDeviceToHost));
        for (unsigned k = 0; k < counts.size(); ++k)
            if (k % experts < first_expert || k % experts >= first_expert + local_count) counts[k] = 0;
        const auto text = ::strix::tier::encode_seed(slice.global(keys), ::strix::ds41::tier_profile().units, sha, counts);
        const auto temp = save_path + ".tmp";
        std::ofstream out(temp, std::ios::binary);
        out << text;
        out.close();
        if (!out) throw std::runtime_error("cannot write " + temp);
        std::filesystem::rename(temp, save_path);
        std::fprintf(stderr, "native experts: saved %u residency keys to %s\n", n, save_path.c_str());
    }
    unsigned ids_per_part = 0;
    bool short_b17 = false;
    using Cache = moe_core::B17HitGraphs<layers>;
    std::unique_ptr<Cache> graphs;
    std::uint8_t* ready = nullptr;
    std::array<double, layers> hits{};
    unsigned long long demand = 0, missed = 0;
    void report_demand() {
        if (demand) std::fprintf(stderr, "native demand: lookups=%llu misses=%llu\n", demand, missed);
        if (windows) std::fprintf(stderr, "native decode: windows=%llu graphs=%llu file_misses=%llu\n",
                                  windows, replays, files);
        windows = replays = files = 0;
        demand = missed = 0;
    }
    std::array<double, layers> wait_per_row{};
    unsigned min_rows = 0;
    bool prior_enabled = false, hint_pending = false;
#ifdef STRIX_HAVE_TIERSTREAM_LANDING_HINT
    // Last observed routes are already rank-local, including EP unions.
    NativeRouteHistory history;
    unsigned* early_ids = nullptr;
    bool rolling = false;
    std::uint64_t hint_calls = 0;
#endif
    double bandwidth = 0;
    std::string identity;
    unsigned held = layers, local_count = experts;
    unsigned staged = layers;
    std::size_t resident_slots = 0;
    const std::int32_t* mapped_slots = nullptr;
    unsigned warm_cap = 0, first_expert = 0;
    std::array<std::vector<std::int32_t>,layers> warm;
    std::vector<std::int32_t> retiring;
    bool partial_hold = false;
    ::strix::exec::WarmManifest manifest;
    std::vector<::strix::exec::HotPromoter::Rank> priority;
    void release_warm(unsigned layer) {
        if (warm[layer].empty()) return;
        drain_subset();
        require_ts(protection.apply(ts_dg_keep, ctx.get(),static_cast<int>(layer),nullptr,0));
        warm[layer].clear();
    }
    int device = 0;
    // Only the prefill owner touches the future. All context operations,
    // including interleaved decode, serialize through boundary.
    std::future<void> loading;
    std::vector<std::int32_t> deferred_chunk;
    ~State() {
        if (loading.valid()) loading.wait();
        if (subset_pending && subset_done) (void)hipEventSynchronize(subset_done);
        subset_pending = false;
        subset_stream = nullptr;
        if (subset_done) (void)hipEventDestroy(subset_done);
        if (subset_stage) (void)hipHostFree(subset_stage);
        if (consumer_done) (void)hipEventDestroy(consumer_done);
        if (map_ready) (void)hipEventDestroy(map_ready);
        if (!save_path.empty()) {
            try { save(); }
            catch (const std::exception& e) { std::fprintf(stderr, "native residency save failed: %s\n", e.what()); }
        }
        try { manifest.commit(priority); }
        catch (const std::exception&) { std::fprintf(stderr,"could not save native span warm rank\n"); }
#ifdef STRIX_HAVE_TIERSTREAM_LANDING_HINT
        // One shutdown receipt per rank. Submission is best effort, so keep
        // calls distinct from reads actually issued and used by demand.
        if (early_ids) (void)hipHostFree(early_ids);
        ts_dg_stats stats{};
        if (rolling && ts_stats_dg(ctx.get(), &stats) == TS_OK)
            std::fprintf(stderr, "ds41 native local_experts=%u hint_calls=%llu landing_issued=%llu "
                                 "landing_promoted=%llu landing_late=%llu\n", local_count,
                         static_cast<unsigned long long>(hint_calls),
                         static_cast<unsigned long long>(stats.landing_issued),
                         static_cast<unsigned long long>(stats.landing_promoted),
                         static_cast<unsigned long long>(stats.landing_late));
#endif
        report_demand();
        if (prompt_experts) {
            ts_dg_stats totals{};
            if (ts_stats_dg(ctx.get(), &totals) == TS_OK)
                std::fprintf(stderr, "native prompt: full=%u split=%u refused=%u make_resident_reads=%llu copies=%llu\n",
                             prompt_full, prompt_split, prompt_refused,
                             static_cast<unsigned long long>(totals.mkres_file_reads),
                             static_cast<unsigned long long>(totals.resident_units));
        }
        if (passes) std::fprintf(stderr, "native passes=%llu graph_launches=%llu cold=%llu probes=%llu\n", passes, launches, cold, probes);
        if (deferred_admit.stats().passes_committed || deferred_admit.stats().passes_discarded)
            std::fprintf(stderr, "native deferred admit: committed_passes=%llu discarded_passes=%llu committed_units=%llu rejected_only_units=%llu\n",
                         static_cast<unsigned long long>(deferred_admit.stats().passes_committed),
                         static_cast<unsigned long long>(deferred_admit.stats().passes_discarded),
                         static_cast<unsigned long long>(deferred_admit.stats().units_committed),
                         static_cast<unsigned long long>(deferred_admit.stats().units_rejected_only));
        if (file_counts) std::fprintf(stderr, "native shadow skipped=%llu\n", skipped);
        if (mailbox) (void)hipFree(mailbox);
        if (retired_files) (void)hipHostFree(retired_files);
        if (reply) (void)hipHostFree(reply);
        if (deferred_ids) (void)hipHostFree(deferred_ids);
        if (directory) (void)hipFree(directory);
        if (local_ids) (void)hipFree(local_ids);
        if (heat) (void)hipFree(heat);
        graphs.reset();
        if (ready) (void)hipFree(ready);
    }
    void snapshot_residents(std::vector<std::uint8_t>& out) const {
        out.assign(std::size_t{layers} * local_count, 0U);
        if (mapped_slots) {
            const ::strix::tier::RouteDirectory directory_view{mapped_slots};
            for (std::size_t i = 0; i < out.size(); ++i)
                out[i] = directory_view.lookup(static_cast<unsigned>(i)) >= 0 ? 1U : 0U;
            return;
        }
        std::vector<ts_dg_unit> units(out.size());
        unsigned total = 0;
        require_ts(ts_dg_residency(ctx.get(), units.data(), static_cast<unsigned>(units.size()), &total));
        for (unsigned i = 0; i < total && i < units.size(); ++i) {
            const auto g = static_cast<unsigned>(units[i].gated);
            const auto u = static_cast<unsigned>(units[i].unit);
            if (g < layers && u < local_count) out[std::size_t{g} * local_count + u] = 1U;
        }
    }
    std::array<bool, experts> prompt_residents(unsigned layer) const {
        std::array<bool, experts> present{};
        if (mapped_slots) {
            const ::strix::tier::RouteDirectory directory_view{mapped_slots};
            for (unsigned i = 0; i < local_count; ++i)
                present[i] = directory_view.lookup(layer * local_count + i) >= 0;
            return present;
        }
        std::vector<ts_dg_unit> units(layers * local_count);
        unsigned total = 0;
        require_ts(ts_dg_residency(ctx.get(), units.data(), static_cast<unsigned>(units.size()), &total));
        for (unsigned i = 0; i < total; ++i)
            if (units[i].gated == static_cast<int>(layer)) present.at(static_cast<unsigned>(units[i].unit)) = true;
        return present;
    }
    void protect_sweep() {
        if (!mapped_slots || ::strix::env_flag_default_off("DG_PREFILL_TRANSIENT")) return;
        // The context is between tokens, under boundary and before the
        // loader starts. Only use this map as advice, never as a payload
        // address. make_resident remains authoritative for every layer.
        auto slots = resident_slots;
#ifdef STRIX_TS_PROMPT_TAIL
        slots -= prompt_tail.slots();
#endif
        auto rows = ::strix::exec::LayerSpanPrefill::sweep_keeps(layers, local_count, slots,
            [&](unsigned l, unsigned e) { return ::strix::tier::RouteDirectory{mapped_slots}.lookup(l * local_count + e) >= 0; });
        for (unsigned l = 0; l < layers; ++l) {
            require_ts(protection.apply(ts_dg_keep, ctx.get(), static_cast<int>(l), rows[l].data(), static_cast<int>(rows[l].size())));
            warm[l].swap(rows[l]);
        }
    }
    void pin(unsigned layer) {
        std::array<int32_t, experts> ids{};
        std::iota(ids.begin(), ids.end(), 0);
        require_ts(protection.apply(ts_dg_make_resident, ctx.get(), static_cast<int>(layer), ids.data(), static_cast<int>(local_count)));
    }
};
HipTierSite::~HipTierSite() = default;
HipTierSite::HipTierSite(const std::filesystem::path& path, NativeExpertSlice slice, unsigned row_capacity,
                         const ::strix::tier::Options& options, const std::string& sha, bool ooo_subset,
                         bool hit_graphs, std::uint64_t reserve_bytes) : state_(std::make_unique<State>()) {
    auto& s = *state_;
    slice.validate();
    // Decode exports at most the batch row capacity. Wider batches still
    // use multipart exports. Prefill holds use a separate resident API.
    const auto rows_per_part = std::min<unsigned>(row_capacity, TS_DG_MAX_IDS / top_k);
    if (!rows_per_part) throw std::invalid_argument("empty native batch");
    s.pass_row_capacity = rows_per_part;
    s.ids_per_part = rows_per_part * top_k;
    s.local_count = slice.count;
    s.first_expert = slice.first;
    auto doc = read_descriptor(path, s.desc, s.identity, false);
    auto* d = s.desc.get();
    if (slice.world == 2) {
        for (auto& [key, value] : doc.as_object())
            if (key == "layers")
                for (auto& bank : value.as_array()) slice.slice_layer(bank);
        const auto local = doc.dump();
        d = nullptr;
        require_ts(ts_desc_from_json(local.data(), local.size(), &d));
        s.desc.reset(d);
        s.identity += "-ep2-r" + std::to_string(slice.rank);
    }
    if (ooo_subset) {
        using Spans = std::vector<::strix::moe::SubsetSpan>;
        s.subsets = std::make_unique<::strix::hip::core::SubsetStreamer>(
            Spans{{0,matrix},{2*matrix,matrix}}, Spans{{matrix,matrix}});
        require_hip(hipHostMalloc(&s.subset_stage, sizeof(*s.subset_stage)));
        *s.subset_stage = {};
        require_hip(hipEventCreateWithFlags(&s.subset_done, hipEventDisableTiming));
        s.subset_misses.reserve(slice.count);
    }
    if (ooo_subset || ::strix::env_flag_default_off("STRIX_DS41_PREFILL_GU_FIRST")) {
        for (const auto& bank : field(doc, "layers").as_array()) {
            const auto& part = field(bank, "parts").as_array().front();
            const auto& file = field(doc, "sources").as_array().at(static_cast<std::size_t>(field(part,"source").as_int()));
            s.sources.push_back(::strix::moe::SubsetSource::open(field(file,"path").as_string().c_str(),
                static_cast<std::uint64_t>(field(part,"offset").as_int()),
                static_cast<std::uint64_t>(field(part,"stride").as_int()), 3*matrix, slice.count));
        }
    }
    require_hip(hipMalloc(&s.ready, slice.count + 1U));
    std::size_t free = 0, total = 0;
    require_hip(hipMemGetInfo(&free, &total));
    // Registered host payloads consume physical RAM but do not debit the
    // driver's free GTT counter. Bound the pool by both resources and
    // charge the deferred allocations to physical RAM only once.
    const std::size_t device_free = free;
    const auto used = total - std::min(total, free);
    std::ifstream meminfo("/proc/meminfo");
    std::string key, unit;
    std::size_t kib = 0;
    while (meminfo >> key >> kib >> unit)
        if (key == "MemAvailable:") {
#ifdef STRIX_HIP_TIER_BUFFERED
            free = std::min(device_free, kib * 1024U);
#else
            free = kib * 1024U;
#endif
            break;
        }
    const auto bytes = [](double gib) { return static_cast<std::size_t>(gib * 1073741824.0); };
    for (auto cap : {options.vram_total_gib, options.ram_total_gib}) {
        if (!cap || *cap <= 0) continue;
        free = std::min(free, bytes(*cap) > used ? bytes(*cap) - used : 0U);
    }
    // The drafter and remaining serving workspaces are allocated after this
    // site. Neither recipe can see those allocations in hipMemGetInfo yet.
    // DSpark uses ~8.2 GiB and 8192-row prefill estimates ~4 GiB.
    // Leave room for transients in addition to the recipe's 2 GiB margin.
    constexpr std::size_t gib = 1ULL << 30;
    const auto deferred = ::strix::env_bytes("STRIX_DS41_UMA_RESERVE", reserve_bytes, reserve_bytes);
    if (std::min(free, device_free) <= deferred)
        throw std::runtime_error("native experts: insufficient UMA for serving");
    // Credit at most the measured drafter allocation. Keep the remaining
    // workspace allowance even on hosts reporting a large RAM surplus.
    free = std::min(free, device_free + 8 * gib);
    free -= deferred;
    // Wide spans use the existing pair of holds for bulk I/O. Share
    // decode's small landing pool instead of reserving a prompt bank.
    constexpr unsigned landing_count = 5;
    ts_budget b;
    ts_options o;
    const auto& profile = ::strix::ds41::tier_profile();
    if (profile.units != ::strix::tier::Keys(layers, experts))
        throw std::invalid_argument("native tier profile / descriptor mismatch");
    const ::strix::tier::Slice partition{experts, slice.first, slice.count};
    auto fixed = partition.local(::strix::tier::fixed_keys(profile, options));
    auto seed = options.residency_seed.value_or("none");
    auto save = options.residency_save.value_or("none");
    if (slice.world > 1) {
        const auto suffix = ".rank" + std::to_string(slice.rank);
        if (seed != "none" && std::filesystem::exists(seed + suffix))
            seed += suffix;
        if (save != "none") save += suffix;
    }
    ::strix::tier::Keys ranked;
    ::strix::tier::Heat counts(layers * experts);
    if (seed != "none") {
        ranked = partition.local(::strix::tier::read_seed(seed, profile.units, sha, &counts));
        std::fprintf(stderr, "native experts: rank %u seeded %zu local keys\n", slice.rank, ranked.size());
    }
    auto hot = ::strix::ds41::native_tier_order(ranked, slice.count, layers * slice.count, 0, fixed);
    const auto config = slice.lookahead(doc);
    constexpr spec::PrefetchGatePolicy policy;
    ts_plan* raw = nullptr;
    const bool transient = ::strix::env_flag_default_off("DG_PREFILL_TRANSIENT");
    if (slice.world == 2 && !transient) {
        ::ds41::strix_ep2::Rank ep{};
        require_ts(::ds41::strix_ep2::plan(d, slice.rank, rows_per_part, free, hot, ep, &raw));
        b = ep.budget;
        o = ep.options;
    } else {
        // Transient EP uses the same sliced descriptor and landing policy
        // as the standalone EP recipe, with the live per-rank UMA bound.
        ::ds41::Limits limits;
        limits.world = slice.world;
        limits.rank = slice.rank;
        if (slice.world == 2) limits.unit_bytes = ::ds41::strix_ep2::unit_bytes;
        limits.skew_aware = !ranked.empty();
        limits.weights.clear(); // hot is already apportioned, including fixed slots
        require_ts(::ds41::plan_strix(d, free, hot, b, o, &raw, rows_per_part, limits));
    }
    std::unique_ptr<ts_plan, decltype(&ts_plan_free)> plan(raw, ts_plan_free);
    ts_plan_totals totals{};
    ts_plan_get_totals(raw, &totals);
#ifdef STRIX_HIP_TIER_BUFFERED
    // Without a staging adapter Linux direct reads can fail on HIP pages.
    o.direct_io = 0;
#endif
    require_hip(hipGetDevice(&o.device));
    s.device = o.device;
    hipDeviceProp_t props{};
    require_hip(hipGetDeviceProperties(&props, s.device));
    s.short_b17 = moe_core::admits_short_b17(props);
    if (hit_graphs) s.graphs = std::make_unique<State::Cache>();
#ifdef STRIX_HAVE_TIERSTREAM_LANDING_HINT
    // History hints require no prior. Keep the recipe's demand queue.
    if (totals.n_disk) {
        o.dg_landing_blocks = landing_count;
        o.dg_landing_ttl = 2;
    }
#endif
    // The prior is bound to the sliced descriptor (including file offsets).
    // ts_open validates its identity and copies the table.
    std::string prior;
    s.min_rows = config.min_rows;
    if (!config.prior.empty()) {
        std::ifstream file(path.parent_path() / config.prior, std::ios::binary);
        prior.assign(std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>());
        if (prior.empty() || file.bad()) throw std::runtime_error("cannot read native token prior");
        o.dg_prior = prior.data();
        o.dg_prior_len = prior.size();
        // The native queue covers demand and speculation together.
        if (totals.n_disk) {
            o.dg_disk_queue = policy.max_inflight_disk_prefetch;
            o.dg_landing_blocks = landing_count;
            // Each multipart layer ends a TierStream token. Keep early
            // layer landings across those boundaries through layer four.
            o.dg_landing_ttl = 5;
        }
    }
    if (o.dg_landing_blocks) o.dg_landing_max_queued = ::strix::ds41::landing_readers(4);
    if (options.weight_dirs) o.weight_dirs = options.weight_dirs->c_str();
    // EP2 fills the aperture up to its margin. The open also bills the
    // reader pool against that same aperture. Keep the original cap and
    // remove those slots from the end of the weighted resident prefix.
    // The single-rank recipe already reserves reset and reader buffers.
    const bool decode_lru = transient && totals.n_disk &&
                            ::strix::env_flag_default_off("STRIX_DS41_DECODE_LRU");
    ::strix::tier::Overrides recipe_defaults{};
    recipe_defaults.evict = ::strix::tier::Evict::scored;
    recipe_defaults.clean_copies = o.dg_inclusive_blocks;
#ifdef TS_DG_BANK_KEEP
    recipe_defaults.bank_keep = o.dg_bank_keep;
#endif
#ifdef TS_DG_DISK_QUEUE
    const bool had_disk_queue_zero = (o.dg_disk_queue == 0U);
    if (o.dg_disk_queue == TS_DG_DISK_QUEUE_AUTO || o.dg_disk_queue == 0U) {
        recipe_defaults.disk_queue = std::optional<unsigned>(std::nullopt);
    } else {
        recipe_defaults.disk_queue = std::optional<unsigned>(o.dg_disk_queue);
    }
#endif
#ifdef TS_DG_LANDING
    if (o.dg_landing_blocks) recipe_defaults.landing_ttl = o.dg_landing_ttl;
#endif
    // Transient prompt holds leave the decode working set intact. Admit
    // first touches immediately when optimizing for a repeated turn.
    ::strix::tier::Overrides overrides{};
    if (decode_lru) overrides.evict = ::strix::tier::Evict::lru;
    const auto ds41_policy = ::strix::ds41::tier_policy(overrides, {}, recipe_defaults);
    ::strix::tier::apply(ds41_policy, o);
#ifdef TS_DG_DISK_QUEUE
    if (!totals.n_disk && had_disk_queue_zero && !ds41_policy.disk_queue.has_value())
        o.dg_disk_queue = 0U;
#endif
    if (decode_lru) {
        o.score_hysteresis = 0;
        s.budget_drafts = true;
        std::fprintf(stderr, "native experts: decode LRU admission\n");
    }
    if (totals.n_disk) {
        constexpr std::uint64_t stride = (3 * matrix + 4095) / 4096 * 4096;
        unsigned billed_queue = o.dg_disk_queue;
#ifdef TS_DG_DISK_QUEUE_AUTO
        if (billed_queue == TS_DG_DISK_QUEUE_AUTO) {
            ts_budget_in qin;
            ts_budget_in_defaults(&qin);
            if (ts_budget_in_dg_library(&qin, d, &o) == TS_OK && qin.dg_disk_queue > 0U) {
                billed_queue = qin.dg_disk_queue;
            } else {
                billed_queue = 24U;
            }
        }
#endif
        const auto reserve = native_buffer_slots(slice.world, stride, o.dg_landing_blocks, billed_queue);
        // Keep the already billed global pool even for fully seeded layers.
        if (transient)
            o.dg_spare_slots = std::min<unsigned>(layers * b.dynamic_slots_per_layer,
                                                  static_cast<unsigned>(totals.n_disk + reserve));
        const auto budget = native_prompt_pool(native_slot_budget(totals.n_resident, reserve, transient,
                                                                 o.dg_spare_slots), slice.world, !fixed.empty(), decode_lru);
        if (transient) o.dg_spare_slots = budget.prompt_experts;
        s.prompt_experts = budget.prompt_experts;
        if (transient && !s.prompt_experts) throw std::runtime_error("native experts: insufficient transient slots");
        if (!budget.residents) throw std::runtime_error("native experts: insufficient UMA for readers");
        std::vector<std::uint8_t> tiers(hot.size(), TS_TIER_DISK);
        for (std::size_t i = 0; i < budget.residents; ++i) tiers[hot[i]] = TS_TIER_RESIDENT;
        ts_plan* adjusted = nullptr;
        require_ts(ts_plan_from_tiers(d, &b, tiers.data(), tiers.size(), &adjusted));
        plan.reset(adjusted);
        ts_plan_get_totals(adjusted, &totals);
    }
    std::fprintf(stderr, "native experts: available=%zu MiB device=%zu MiB deferred=%zu MiB resident=%llu disk=%llu\n",
                 (free + deferred) >> 20, device_free >> 20, deferred >> 20, static_cast<unsigned long long>(totals.n_resident),
                 static_cast<unsigned long long>(totals.n_disk));
    if (options.max_pinned_gib) {
        ts_budget_in in;
        ts_budget_in_defaults(&in);
        in.unit_bytes = (3 * matrix + 4095) / 4096 * 4096;
        in.max_pinned_bytes = bytes(*options.max_pinned_gib);
        require_ts(ts_budget_in_dg_library(&in, d, &o));
        ts_budget_out out{};
        out.struct_size = sizeof out;
        require_ts(ts_budget_plan(&in, &out));
    }
    std::vector<ts_dg_unit> initial;
    for (auto k : hot) initial.push_back({static_cast<int>(k/slice.count), static_cast<int>(k%slice.count)});
    o.dg_seed = initial.data();
    o.dg_seed_n = static_cast<unsigned>(initial.size());
    const unsigned holds = s.prompt_experts ? 0U : 2U * slice.count;
    if (totals.n_resident < holds)
        throw std::runtime_error("native experts: insufficient UMA for two held layers");
    if (totals.n_disk && fixed.size() > totals.n_resident - holds)
        throw std::invalid_argument("fixed experts leave insufficient UMA for two held layers");
    const auto available = totals.n_resident - fixed.size();
    s.warm_cap = s.prompt_experts || available <= 2*slice.count ? 0U :
        static_cast<unsigned>(std::min<std::uint64_t>(24,(available-2*slice.count)/layers));
    if (totals.n_disk && ::strix::env_flag_default_off("DG_PREFILL_TRANSIENT")) s.warm_cap = 0;
    ts_ctx* ctx = nullptr;
    require_ts(ts_open(d, &b, plan.get(), &o, &ctx));
    s.ctx.reset(ctx);
#if __has_include(<tierstream/dg_matrix.h>)
    if (o.dg_landing_blocks && slice.count == experts)
        s.early = State::Early::open(ctx, {0, matrix, 2*matrix, matrix, matrix, matrix},
                                     top_k, 256 + 2304*5/4);
#endif
    s.protection.assign(fixed, slice.count);
    for (unsigned l = 0; l < s.protection.rows.size(); ++l)
        if (!s.protection.rows[l].empty())
            require_ts(s.protection.apply(ts_dg_keep, ctx, static_cast<int>(l), nullptr, 0));
#ifdef STRIX_HAVE_TIERSTREAM_LANDING_HINT
    s.rolling = totals.n_disk && o.dg_landing_blocks;
#endif
    if (!prior.empty()) {
        ts_dg_winpf_params params{};
        ts_dg_winpf_defaults(&params);
        params.enable = 1;
        params.top_k = top_k;
        params.prior_layers = ds41_policy.winpf.prior_layers;
        // One threshold for the entire table: never let a file-backed
        // candidate through the cheaper warm gate on a mixed placement.
        params.prior_pmin = static_cast<float>(totals.n_disk ? policy.p_min_disk : policy.p_min_warm);
        params.prior_cap = totals.n_disk ? 1U : policy.max_warm_per_layer;
        require_ts(ts_dg_winpf_set(ctx, &params));
        s.prior_enabled = true;
    }
    require_ts(ts_dg_get_device_view(ctx, &s.view));
    if (s.view.n_parts != 1 || s.view.parts[0].bytes != 3 * matrix || s.view.n_gated != layers)
        throw std::runtime_error("native slot geometry mismatch");
    for (int i = 0; i < static_cast<int>(layers); ++i)
        if (ts_dg_gated_index(ctx, i) != i) throw std::runtime_error("native layer mapping mismatch");
    if (slice.world == 1 && ::strix::env_flag_default_off("STRIX_DS41_SHADOW_FILE")) {
        [&]<class View>(const View& v) {
            if constexpr (requires { v.tier_of; v.file_misses; }) {
                s.file_tiers = v.tier_of;
                s.file_counts = v.file_misses;
            }
        }(s.view);
    }
    s.resident_slots = totals.n_resident;
    hipPointerAttribute_t attr{};
    require_hip(hipPointerGetAttributes(&attr, s.view.slot_of));
    if (attr.hostPointer && attr.devicePointer == s.view.slot_of)
        s.mapped_slots = static_cast<const std::int32_t*>(attr.hostPointer);
    if (!s.subsets && std::string_view(props.gcnArchName).starts_with("gfx1151")) {
        require_hip(hipExtMallocWithFlags(reinterpret_cast<void**>(&s.mailbox), sizeof(*s.mailbox), hipDeviceMallocUncached));
        require_hip(hipHostMalloc(&s.reply, sizeof(*s.reply)));
        if (s.file_counts && s.file_tiers)
            require_hip(hipHostMalloc(&s.retired_files, layers * sizeof(unsigned)));
#ifdef STRIX_HAVE_TIERSTREAM_LANDING_HINT
        if (s.rolling && s.mapped_slots)
            require_hip(hipHostMalloc(&s.early_ids, 2 * top_k * sizeof(unsigned)));
#endif
        require_hip(hipMalloc(&s.directory, layers * slice.count * sizeof(int)));
        if (slice.world == 2) require_hip(hipMalloc(&s.local_ids, TS_DG_MAX_IDS * sizeof(unsigned)));
        if (s.deferred_admit.enabled())
            require_hip(hipHostMalloc(&s.deferred_ids, std::size_t{layers} * s.pass_row_capacity * top_k * sizeof(unsigned)));
    }
    s.hits.fill(1.0);
    s.sha = sha;
    if (save != "none") {
        const auto bytes_needed = counts.size() * sizeof(*s.heat);
        require_hip(hipMalloc(reinterpret_cast<void**>(&s.heat), bytes_needed));
        require_hip(hipMemcpy(s.heat, counts.data(), bytes_needed, hipMemcpyHostToDevice));
        s.save_path = save;
    }
}
const std::string& HipTierSite::identity() const { return state_->identity; }
ds41::PrefillMoeWeights HipTierSite::weights(unsigned layer, float limit) const {
    const auto& v = state_->view;
    const auto* base = static_cast<const std::uint8_t*>(v.parts[0].base);
    ds41::PrefillMoeWeights w;
    w.gate_up_format = w.down_format = ds41::WeightFormat::mxfp4;
    w.gate = base;
    w.down = base + matrix;
    w.up = base + 2 * matrix;
    w.hidden = 5120;
    w.inter = 2304;
    w.limit = limit;
    w.gate_row_bytes = w.hidden / 32 * 17;
    w.down_row_bytes = w.inter / 32 * 17;
    w.resident = {v.slot_of, v.unit_base, v.abort, v.absent_err, v.parts[0].stride, layer, v.guard_slot};
    return w;
}
void HipTierSite::bind_warm(const ::strix::exec::SpanPolicy& policy) {
    auto& s = *state_;
    std::lock_guard lock(s.boundary);
    if (!s.manifest.path.empty()) {
        if (s.manifest.path!=policy.warm_manifest || s.manifest.identity!=policy.manifest_identity)
            throw std::invalid_argument("native warm manifest changed on live target");
        return;
    }
    ::strix::exec::WarmManifest manifest;
    auto ranks = manifest.open(policy,layers,s.local_count);
    for (auto r : ranks) {
        auto& row = s.warm[r.layer];
        if (row.size()<std::min(s.warm_cap,policy.warm_per_layer))
            row.push_back(static_cast<std::int32_t>(r.expert));
    }
    s.drain_subset();
    for (unsigned l=0;l<layers;++l) {
        auto& row = s.warm[l];
        if (row.empty()) continue;
        std::sort(row.begin(),row.end());
        require_ts(s.protection.apply(ts_dg_make_resident, s.ctx.get(),static_cast<int>(l),row.data(),static_cast<int>(row.size())));
    }
    s.priority = std::move(ranks);
    s.manifest = std::move(manifest);
}
void HipTierSite::hold(unsigned layer, unsigned end, bool lookahead) {
    auto& s = *state_;
    std::lock_guard lock(s.boundary);
    s.drain_subset();
    if (!lookahead) s.release_warm(layer);
    else if (s.held == layers) s.protect_sweep();
    s.partial_hold = false;
    if (s.held == layers) {
        s.pin(layer);
        s.held = layer;
    }
    if (s.held != layer || s.loading.valid()) throw std::logic_error("native prefill out of order");
    // A successful full hold subsumes the keep. Restore that same set
    // after the last consumer so decode starts with its hot pages.
    if (lookahead) s.retiring.swap(s.warm[layer]);
    if (layer + 1 >= end) return;
#ifdef STRIX_TS_PROMPT_LANDINGS
    if (lookahead) {
        // Leave room for the second horizon. TierStream skips non-file
        // homes and caps admission at the available landing blocks.
        std::array<std::int32_t, experts> ids{};
        std::iota(ids.begin(), ids.end(), 0);
        const auto count = static_cast<int>(s.local_count);
        require_ts(ts_dg_prefetch_landings(s.ctx.get(), static_cast<int>(layer + 1),
                                           ids.data() + count - 2, 2));
        if (layer + 2 < end)
            require_ts(ts_dg_prefetch_landings(s.ctx.get(), static_cast<int>(layer + 2), ids.data(), count));
    }
#endif
    // Whole-layer holds protect both slot ranges and slot table entries.
    // Start before attention so even host-synchronized MoE chunks overlap I/O.
    s.loading = std::async(std::launch::async, [&s, next = layer + 1, lookahead] {
        require_hip(hipSetDevice(s.device));
        std::lock_guard guard(s.boundary);
        s.drain_subset();
        if (!lookahead) s.release_warm(next);
        s.pin(next);
        s.staged = next;
    });
}
bool HipTierSite::can_borrow_prompt_bytes() const noexcept {
#ifdef STRIX_TS_PROMPT_TAIL
    if (::strix::env_flag_default_off("DG_PREFILL_TRANSIENT")) return false;
    return std::none_of(state_->protection.rows.begin(), state_->protection.rows.end(),
                        [](const auto& row) { return !row.empty(); });
#else
    return false;
#endif
}
void* HipTierSite::borrow_prompt_bytes(std::uint64_t bytes) {
#ifdef STRIX_TS_PROMPT_TAIL
    std::lock_guard lock(state_->boundary);
    auto& lease = state_->prompt_tail;
    // A sweep needs two full layers in addition to the protected keys.
    // The slot count below excludes the spare target reserved by the cache.
    if (!bytes) return nullptr;
    const auto slots = 1U + (bytes - 1U) / (3U * matrix);
    if (!state_->banks && (slots > ::strix::exec::LayerSpanPrefill::sweep_spare(state_->resident_slots, state_->local_count) ||
        std::any_of(state_->protection.rows.begin(), state_->protection.rows.end(),
                    [](const auto& row) { return !row.empty(); }))) return nullptr;
    state_->drain_subset();
    const auto status = lease.borrow(state_->ctx.get(), bytes);
    if (status == TS_E_CAPACITY) return nullptr;
    require_ts(status);
    auto* data = lease.allocate(bytes);
    if (!data) require_ts(lease.release());
    else std::fprintf(stderr, "native prefill: leased %u slots for %llu bytes\n", lease.slots(),
                      static_cast<unsigned long long>(bytes));
    return data;
#else
    (void)bytes;
    return nullptr;
#endif
}

void HipTierSite::return_prompt_bytes() noexcept {
#ifdef STRIX_TS_PROMPT_TAIL
    std::lock_guard lock(state_->boundary);
    if (state_->prompt_tail.release() != TS_OK) std::terminate();
#endif
}

static std::uint64_t arena_generation(const ts_dg_device_view& view) {
#ifdef STRIX_TS_PROMPT_TAIL
    if (view.arena_write_gen) return __atomic_load_n(view.arena_write_gen, __ATOMIC_ACQUIRE);
#else
    (void)view;
#endif
    return 0;
}

bool HipTierSite::begin_prefill_banks() {
    auto& s = *state_;
    if (s.sources.empty() || !::strix::env_flag_default_off("STRIX_DS41_PREFILL_GU_FIRST")) return false;
    s.warm_layer = layers;
    s.warm_ids.clear();
    s.prompt_generation = arena_generation(s.view);
    s.banks = std::make_unique<::strix::hip::core::PrefillBanks>(matrix);
    std::fprintf(stderr, "native prefill: gate/up first, %u landing slots\n", 3U * s.banks->width);
    return true;
}

void HipTierSite::prefill_banks(unsigned layer, std::span<const unsigned> ids, const ds41::PrefillMoeWeights& weights,
                                std::int32_t* slots, void* stream, const BankPass& pass) {
    using Banks = ::strix::hip::core::PrefillBanks;
    auto& s = *state_;
    std::lock_guard lock(s.boundary);
    const auto queue = static_cast<hipStream_t>(stream);
    // A changed generation requires a new acquire before launching readers.
    // The boundary lock excludes publication until the jobs are submitted.
    const auto generation = arena_generation(s.view);
    if (s.prompt_generation != generation) {
        require_hip(hipStreamSynchronize(queue));
        s.prompt_generation = generation;
    }
    const auto present = s.prompt_residents(layer);
    const auto counts = ::strix::exec::LayerSpanPrefill::counts(ids, experts);
    std::vector<unsigned> hits, misses;
    for (unsigned j = 0; j < s.local_count; ++j)
        if (counts[s.first_expert + j]) (present[j] ? hits : misses).push_back(j);
    // Spend idle read capacity on one decoder bank. Never displace a
    // resident and never change which slots contribute to the combine.
    constexpr auto decoder = ds41::SuffixReplayGeometry{}.first_decoder;
    if (misses.empty() && layer < decoder && s.warm_layer == layers) {
        for (unsigned next = decoder; next < layers; ++next) {
            const auto future = s.prompt_residents(next);
            for (unsigned j = 0; j < s.local_count && s.warm_ids.size() < Banks::width; ++j)
                if (!future[j]) s.warm_ids.push_back(j);
            if (s.warm_ids.empty()) continue;
            s.warm_layer = next;
            s.banks->start(2, s.sources.at(next), s.warm_ids);
            break;
        }
    }
    const bool warm = layer == s.warm_layer;
    if (warm) std::erase_if(misses, [&](unsigned j) {
        return std::binary_search(s.warm_ids.begin(), s.warm_ids.end(), j);
    });
    const auto start = [&](unsigned bank, std::size_t offset) {
        s.banks->start(bank, s.sources.at(layer), std::span(misses).subspan(offset, std::min<std::size_t>(Banks::width, misses.size() - offset)));
    };
    if (!misses.empty()) start(0, 0);
    if (!hits.empty() || (!warm && misses.empty())) pass(weights, hits, {}, !warm && misses.empty());
    const auto consume = [&](unsigned bank, std::span<const unsigned> group, bool last) {
        s.banks->consume(bank, queue, [&](const unsigned char* base, auto ready) {
            std::array<std::int32_t, experts> map;
            map.fill(-1);
            for (unsigned j = 0; j < group.size(); ++j) map[group[j]] = static_cast<std::int32_t>(j);
            require_hip(hipMemcpyAsync(slots, map.data(), s.local_count * sizeof(*slots), hipMemcpyHostToDevice, queue));
            auto w = weights;
            w.gate = base;
            w.down = base + matrix;
            w.up = base + 2 * matrix;
            w.resident = {slots, nullptr, nullptr, weights.resident.absent_err, 3 * matrix, 0, 0};
            w.resident.frozen = true;
            pass(w, group, ready, last);
        });
    };
    if (warm) consume(2, s.warm_ids, misses.empty());
    unsigned bank = 0;
    for (std::size_t at = 0; at < misses.size(); at += Banks::width, bank ^= 1U) {
        const auto n = std::min<std::size_t>(Banks::width, misses.size() - at);
        const bool last = at + n == misses.size();
        if (!last) start(bank ^ 1U, at + n);
        consume(bank, std::span(misses).subspan(at, n), last);
    }
}

unsigned HipTierSite::prompt_experts() const { return state_->prompt_experts; }
// Dense sweeps know the layer before attention starts. Lease the longest
// prefix that fits the billed spares, counting only absent experts. A
// capacity refusal changes no holds, so a conservative demand pass is safe.
void HipTierSite::stage_prompt(unsigned layer, unsigned rows) {
    auto& s = *state_;
    if (s.prompt_pending == layer) return; // already started by the previous MoE pass
    if (s.loading.valid() || s.staged != layers || (s.held != layers && s.held + 1U != layer))
        throw std::logic_error("overlapping prompt leases");
    s.prompt_pending = layer;
    s.prompt_prefix = 0;
    s.loading = std::async(std::launch::async, [&s, layer, rows] {
        require_hip(hipSetDevice(s.device));
        if (s.map_ready) require_hip(hipEventSynchronize(s.map_ready));
        std::lock_guard lock(s.boundary);
        s.drain_subset();
        const auto present = s.prompt_residents(layer);
        std::array<unsigned, experts> local{};
        std::iota(local.begin(), local.begin() + s.local_count, 0U);
        const ::strix::exec::PrefillLookahead policy{s.prompt_experts, s.consumer_misses};
        const auto budget = policy.prefix(rows, true, 8192U,
                                          ::strix::exec::prompt_consumer_reserve(s.prompt_experts), 64U);
        const auto prefix = std::span(local).first(s.local_count);
        const auto fits = [&](unsigned id) { return present[id]; };
        std::array<std::int32_t, experts> ids{};
        std::iota(ids.begin(), ids.begin() + s.local_count, 0);
        const auto width = ::strix::exec::admit_prompt_prefix(prefix, policy, budget, fits, [&](unsigned n) {
            const auto status = s.protection.apply(ts_dg_make_resident, s.ctx.get(), static_cast<int>(layer),
                                                   ids.data(), static_cast<int>(n));
            if (status == TS_E_CAPACITY) return false;
            require_ts(status);
            return true;
        });
        if (!width) {
            ++s.prompt_refused;
            return;
        }
        s.consumer_misses = static_cast<unsigned>(std::count(present.begin(), present.begin() + width, false));
        s.prompt_prefix = width;
        s.staged = layer;
        if (width < s.local_count) ++s.prompt_split;
        else ++s.prompt_full;
#ifdef STRIX_TS_PROMPT_LANDINGS
        // The landing queue is separate from slot ownership. Submit the
        // overflow while this prefix runs. Demand joins matching reads.
        if (width < s.local_count) {
            require_ts(ts_dg_prefetch_landings(s.ctx.get(), static_cast<int>(layer), ids.data() + width,
                                               static_cast<int>(s.local_count - width)));
        }
#endif
    });
}
unsigned HipTierSite::join_prompt(unsigned layer) {
    auto& s = *state_;
    s.loading.get();
    std::lock_guard lock(s.boundary);
    if (s.prompt_pending != layer || (s.prompt_prefix && s.staged != layer))
        throw std::logic_error("wrong prompt lease");
    // A single-rank sweep can enqueue attention before retiring the old
    // consumer. Its slots stay protected until this event completes.
    s.drain_subset();
    if (s.held != layers && s.consumer_done) require_hip(hipEventSynchronize(s.consumer_done));
    if (s.held != layers)
        require_ts(s.protection.apply(ts_dg_keep, s.ctx.get(), static_cast<int>(s.held), nullptr, 0));
    s.held = std::exchange(s.staged, layers);
    s.partial_hold = s.prompt_prefix && s.prompt_prefix < s.local_count;
    s.prompt_pending = layers;
    return s.prompt_prefix;
}
// make_resident protects the previous hold throughout the transfer and
// replaces it on success. No further cache mutation is allowed until both
// the old GPU consumer and this single producer have finished.
unsigned HipTierSite::stage_chunk(unsigned layer, std::span<const unsigned> remaining, void* stream) {
    auto& s = *state_;
    if (s.held != layer || s.loading.valid() || remaining.empty()) throw std::logic_error("invalid prompt handoff");
    s.snapshot_fence(stream);
    std::lock_guard lock(s.boundary);
    const auto present = s.prompt_residents(layer);
    const auto bank = ::strix::exec::PrefillLookahead{s.prompt_experts, s.consumer_misses}.partition();
    const auto width = native_prompt_width(remaining, bank, [&](unsigned id) {
        return present.at(id - s.first_expert);
    });
    std::vector<std::int32_t> demand;
    s.consumer_misses = 0;
    for (auto id : remaining.first(width)) {
        const auto local = id - s.first_expert;
        if (!present.at(local)) ++s.consumer_misses;
        demand.push_back(static_cast<std::int32_t>(local));
    }
    s.loading = std::async(std::launch::async, [&s, layer, demand = std::move(demand)]() mutable {
        require_hip(hipSetDevice(s.device));
        if (s.map_ready) require_hip(hipEventSynchronize(s.map_ready));
        std::lock_guard guard(s.boundary);
        s.drain_subset();
        const auto status = s.protection.apply(ts_dg_make_resident, s.ctx.get(), static_cast<int>(layer),
                                               demand.data(), static_cast<int>(demand.size()));
        // A hit in the consumer can itself occupy a transient slot. A
        // capacity refusal leaves its lease intact until the GPU fence.
        if (status == TS_E_CAPACITY) {
            ++s.prompt_refused;
            s.deferred_chunk = std::move(demand);
        } else require_ts(status);
    });
    return width;
}
void HipTierSite::join_chunk(void* stream) {
    auto& s = *state_;
    s.consumer_fence(stream);
    s.loading.get();
    // On success the next producer waits for the next snapshot, ordered
    // after this consumer on the same stream. Only a refused handoff must
    // retire the lease here, before replacing it outside that ordering.
    if (s.deferred_chunk.empty()) return;
    require_hip(hipEventSynchronize(s.consumer_done));
    std::lock_guard lock(s.boundary);
    s.drain_subset();
    auto demand = std::exchange(s.deferred_chunk, {});
    const auto layer = static_cast<int>(s.held);
    // Drop only the finished consumer, preserving fixed protection.
    require_ts(s.protection.apply(ts_dg_keep, s.ctx.get(), layer, nullptr, 0));
    require_ts(s.protection.apply(ts_dg_make_resident, s.ctx.get(), layer,
                                  demand.data(), static_cast<int>(demand.size())));
}
void HipTierSite::lookahead_prompt(unsigned layer, unsigned end, unsigned rows, void* stream) {
    auto& s = *state_;
    if (s.held != layer || s.prompt_experts < 2U || layer + 1U >= end) return;
    // Finish the private snapshot before the producer publishes a new map.
    s.snapshot_fence(stream);
    stage_prompt(layer + 1U, rows);
}
void HipTierSite::hold_union(unsigned layer, std::span<const unsigned> ids, unsigned k, double coverage, unsigned warm,
                             std::span<const unsigned> predictions) {
    auto& s = *state_;
    std::lock_guard lock(s.boundary);
    s.drain_subset();
    if ((s.held != layers && s.held != layer) || s.loading.valid())
        throw std::logic_error("invalid native span hold");
    const auto previous = s.warm[layer];
    s.release_warm(layer);
    using Span = ::strix::exec::LayerSpanPrefill;
    bool dense = false;
    const auto hits = Span::counts(ids, experts);
    const auto order = Span::requests(std::span(hits).subspan(s.first_expert,s.local_count), coverage, dense);
    std::vector<std::int32_t> demand(order.begin(), order.end());
    if (demand.empty() && s.held==layers) return;
    if (!demand.empty())
        require_ts(s.protection.apply(ts_dg_make_resident, s.ctx.get(), static_cast<int>(layer), demand.data(), static_cast<int>(demand.size())));
    s.held = layer;
    s.partial_hold = true;
    s.retiring.clear();
    const auto tail = ids.last(std::min(ids.size(), std::size_t{2048} * k));
    const auto ranks = warm ? ::strix::exec::HotPromoter::rank(layer,tail,k,experts,{},s.first_expert,s.local_count)
                            : std::vector<::strix::exec::HotPromoter::Rank>{};
    if (!s.manifest.path.empty() && !ranks.empty()) {
        std::erase_if(s.priority,[&](auto r){return r.layer==layer;});
        s.priority.insert(s.priority.end(),ranks.begin(),ranks.end());
    }
    for (auto r : ranks) {
        if (s.retiring.size() >= std::min(warm,s.warm_cap)) break;
        s.retiring.push_back(static_cast<std::int32_t>(r.expert));
    }
    // Only keep slots protected by this hold. A sparse union can omit old routes.
    if (!previous.empty() && !s.retiring.empty()) {
        ::strix::exec::SpanJob job;
        job.active.assign(order.begin(), order.end());
        std::sort(job.active.begin(), job.active.end());
        job.hot = ranks;
        std::vector<std::int32_t> live;
        for (auto e : previous)
            if (std::binary_search(job.active.begin(), job.active.end(), unsigned(e))) live.push_back(e);
        for (auto e : s.retiring)
            if (live.size() < s.retiring.size() && std::find(live.begin(), live.end(), e) == live.end())
                live.push_back(e);
        s.retiring = job.keep_ranked(live, s.warm_cap);
    }
    std::vector<std::int32_t> ahead;
    for (auto e : predictions)
        if (e>=s.first_expert && e-s.first_expert<s.local_count)
            ahead.push_back(static_cast<std::int32_t>(e-s.first_expert));
    if (!ahead.empty() && layer+1 < layers) {
#ifdef STRIX_TS_PROMPT_LANDINGS
        // TierStream filters non-file homes and joins only requested landings.
        require_ts(ts_dg_prefetch_landings(s.ctx.get(), static_cast<int>(layer + 1),
                                           ahead.data(), static_cast<int>(ahead.size())));
#else
        s.loading = std::async(std::launch::async,[&s,next=layer+1,ahead=std::move(ahead)] {
            require_hip(hipSetDevice(s.device));
            std::lock_guard guard(s.boundary);
            s.drain_subset();
            s.release_warm(next);
            require_ts(s.protection.apply(ts_dg_make_resident, s.ctx.get(),static_cast<int>(next),ahead.data(),static_cast<int>(ahead.size())));
            s.staged = next;
        });
#endif
    }
#ifdef STRIX_HAVE_TIERSTREAM_LANDING_HINT
    if (warm && s.rolling) {
        auto& row = s.history.rows.at(layer);
        row.count = 0;
        for (auto r : ranks) {
            if (row.count >= warm || row.count >= row.ids.size()) break;
            row.ids[row.count++] = r.expert;
        }
    }
#endif
}
void HipTierSite::advance(unsigned layer, void* stream, bool partial) {
    auto& s = *state_;
    if (s.prompt_pending != layers) {
        s.consumer_fence(stream);
        return;
    }
    require_hip(hipStreamSynchronize(static_cast<hipStream_t>(stream)));
    if (s.loading.valid()) s.loading.get();
    std::lock_guard lock(s.boundary);
    s.drain_subset();
    if (partial && s.held == layers) return; // empty replay cone
    if (s.held != layer) throw std::logic_error("native prefill lost its held layer");
    // Retain already registered slots until the first decode export.
    // No expert payload crosses a PCIe or host-copy boundary here.
    require_ts(s.protection.apply(ts_dg_keep, s.ctx.get(),static_cast<int>(layer),
                          s.retiring.empty() ? nullptr : s.retiring.data(),static_cast<int>(s.retiring.size())));
    s.warm[layer].swap(s.retiring);
    s.retiring.clear();
    s.held = std::exchange(s.staged, layers);
    s.partial_hold = partial && s.held != layers;
}
void HipTierSite::drain(void* stream) noexcept {
    auto& s = *state_;
    s.banks.reset();
    if (s.loading.valid()) {
        s.loading.wait();
        s.loading = {};
    }
    std::lock_guard lock(s.boundary);
    s.consumer_misses = 0;
    s.report_demand();
    s.deferred_chunk.clear();
    s.retiring.clear();
    s.prompt_pending = layers;
    if (s.subset_pending && s.subset_done) {
        if (hipEventSynchronize(s.subset_done) != hipSuccess) return;
        s.subset_pending = false;
        s.subset_stream = nullptr;
    }
    if (s.held == layers && s.staged == layers) return;
    // Cancellation may arrive between chunks. Never recycle a live slot.
    if (hipStreamSynchronize(static_cast<hipStream_t>(stream)) != hipSuccess) return;
    for (auto* slot : {&s.held, &s.staged})
        if (*slot != layers && s.protection.apply(ts_dg_keep, s.ctx.get(), static_cast<int>(*slot), nullptr, 0) == TS_OK) {
            s.warm[*slot].clear();
            *slot = layers;
        }
}
void HipTierSite::hint_window(std::span<const std::uint32_t> tokens) {
    auto& s = *state_;
    if (!s.prior_enabled || tokens.empty() || tokens.size() > TS_DG_MAX_IDS) return;
    std::lock_guard lock(s.boundary);
    // An EP rank with no local routes may not have opened a layer token
    // since the previous hint. Never append a second window to that hint.
    if (s.held != layers || s.hint_pending) return;
    std::array<std::int32_t, TS_DG_MAX_IDS> symbols{};
    std::copy(tokens.begin(), tokens.end(), symbols.begin());
    require_ts(ts_dg_window_hint(s.ctx.get(), symbols.data(), nullptr, static_cast<unsigned>(tokens.size())));
    s.hint_pending = true;
}
spec::ExpertWindow HipTierSite::price() const {
    std::lock_guard lock(state_->boundary);
    // Under the uniform routing model each rank sees top_k / world selections per row.
    const unsigned active = top_k * state_->local_count / experts;
    auto price = spec::ExpertWindow::streamed(state_->local_count, active, 3 * matrix, state_->hits, state_->bandwidth);
    price.retired = state_->retired;
    price.budget_drafts = state_->budget_drafts && state_->retired_files;
    if (state_->min_rows) {
        price.min_verify_rows = state_->min_rows;
        price.cold_wait_per_row = std::accumulate(state_->wait_per_row.begin(), state_->wait_per_row.end(), 0.0);
    }
    return price;
}
std::unique_lock<std::mutex> HipTierSite::prepare_pass(unsigned rows, bool speculative) {
    auto& s = *state_;
    if (!s.mailbox || !rows || rows > s.pass_row_capacity || rows * top_k > s.ids_per_part) return {};
    std::unique_lock lock(s.boundary);
    if (s.held != layers || s.staged != layers || s.prompt_pending != layers || s.loading.valid()) return {};
    for (unsigned l = 0; l < layers; ++l) s.release_warm(l);
    s.pass_rows = rows;
    s.pass_speculative = speculative;
    return lock;
}

void HipTierSite::begin_pass() {
    auto& s = *state_;
    require_ts(ts_stats_dg(s.ctx.get(), &s.before));
    if (s.deferred_admit.enabled() && s.deferred_admit.begin_pass(s.ctx.get(), s.pass_rows, s.pass_speculative))
        s.snapshot_residents(s.deferred_resident);
    require_ts(ts_begin(s.ctx.get(), nullptr, 0));
    s.hint_pending = false;
#ifdef STRIX_HAVE_TIERSTREAM_LANDING_HINT
    if (s.rolling && s.mapped_slots) {
        const ::strix::tier::RouteDirectory directory{s.mapped_slots};
        s.history.suggest(0, [&](unsigned next, const auto& hint) {
            ::strix::tier::StackRouteSet<48> missing;
            for (unsigned j = 0; j < hint.count; ++j) {
                const auto id = hint.ids[j];
                if (id < s.local_count && directory.lookup(next * s.local_count + id) < 0) missing.insert(id);
            }
            if (missing.size) {
                require_ts(ts_dg_landing_hint(s.ctx.get(), next, missing.ids.data(), missing.size));
                ++s.hint_calls;
            }
        });
    }
#endif
}

void HipTierSite::enqueue_begin(void* stream) {
    auto& s = *state_;
    require_hip(hipMemsetAsync(s.mailbox, 0, sizeof(*s.mailbox), static_cast<hipStream_t>(stream)));
    require_ts(ts_dg_enqueue_begin(s.ctx.get(), stream));
}

unsigned HipTierSite::last_misses(unsigned layer) const {
    const auto& s = *state_;
    if (!s.passes) return 0;
    return s.retired_files ? s.retired_files[layer] : s.reply->misses[layer];
}

unsigned HipTierSite::live_probe(unsigned layer, unsigned planned, void* stream) {
    auto& s = *state_;
    if (!s.file_counts || !s.file_tiers) return planned;
    // Only the uncaptured split pass gets here. The export and hit work
    // precede this read, while the service continues demand independently.
    unsigned files = 0;
    const auto queue = static_cast<hipStream_t>(stream);
    require_hip(hipMemcpyAsync(&files, s.file_counts + layer, sizeof(files), hipMemcpyDeviceToHost, queue));
    require_hip(hipStreamSynchronize(queue));
    return std::min(planned, ::strix::tier::ShadowProbePolicy::tier(files));
}

void HipTierSite::predict(unsigned layer, unsigned* ids, const float* weights, unsigned count, void* stream) {
    auto& s = *state_;
    const auto queue = static_cast<hipStream_t>(stream);
    if (!weights) {
        ++s.skipped;
        require_hip(hipMemsetAsync(ids, 0xff, count * sizeof(*ids), queue));
    } else if (s.file_counts && s.file_tiers) {
        ::strix::hip::core::shadow_advice<<<1, count, 0, queue>>>(
            ids, weights, count / top_k, top_k, s.file_tiers + (layer + 1) * s.local_count, s.local_count);
        require_hip(hipGetLastError());
    }
    require_ts(ts_dg_enqueue_predict(s.ctx.get(), static_cast<int>(layer),
                                     reinterpret_cast<const int*>(ids), static_cast<int>(count), stream));
    if (weights) ++s.probes;
}

void HipTierSite::export_routes(unsigned layer, const ds41::BuildRoutesView& routes, void* stream, bool predict) {
    auto& s = *state_;
    const auto view = weights(layer, 0).resident;
    const unsigned n = routes.rows * top_k;
    ds41::enqueue_route_probe(view, s.local_count, routes.experts, n, routes.counts,
                              s.local_ids, s.directory, s.mailbox, false, stream);
    const auto* ids = s.local_ids ? s.local_ids : routes.ids;
    if (s.deferred_ids && s.pass_speculative && s.pass_rows > 1U) {
        const unsigned copy_n = std::min(n, s.pass_row_capacity * top_k);
        require_hip(hipMemcpyAsync(s.deferred_ids + std::size_t{layer} * s.pass_row_capacity * top_k, routes.ids,
                                   copy_n * sizeof(unsigned), hipMemcpyDeviceToHost,
                                   static_cast<hipStream_t>(stream)));
    }
#ifdef STRIX_HAVE_TIERSTREAM_LANDING_HINT
    if (s.early_ids && layer >= 1 && layer <= 2)
        require_hip(hipMemcpyAsync(s.early_ids + (layer - 1) * top_k, ids, top_k * sizeof(unsigned),
                                   hipMemcpyDeviceToHost, static_cast<hipStream_t>(stream)));
#endif
    require_ts(ts_dg_enqueue_export(s.ctx.get(), static_cast<int>(layer),
                                    reinterpret_cast<const int*>(ids), static_cast<int>(n), predict ? static_cast<int>(n) : 0, stream));
}

void HipTierSite::enqueue_end(void* stream) {
    auto& s = *state_;
    if (s.retired_files)
        require_hip(hipMemcpyAsync(s.retired_files, s.file_counts, layers * sizeof(unsigned),
                                   hipMemcpyDeviceToHost, static_cast<hipStream_t>(stream)));
    require_hip(hipMemcpyAsync(s.reply, s.mailbox, sizeof(*s.reply), hipMemcpyDeviceToHost, static_cast<hipStream_t>(stream)));
    require_ts(ts_dg_enqueue_end(s.ctx.get(), stream));
}

void HipTierSite::retire_pass(unsigned rows, bool graphed) {
    auto& s = *state_;
    require_ts(ts_dg_end_rows(s.ctx.get(), rows));
    if (s.deferred_admit.active() && s.deferred_ids) {
        for (unsigned l = 0; l < layers; ++l) {
            const std::size_t res_base = std::size_t{l} * s.local_count;
            s.deferred_admit.record_layer_routes(
                static_cast<std::int32_t>(l),
                s.deferred_ids + std::size_t{l} * s.pass_row_capacity * top_k,
                rows, top_k, s.first_expert, s.local_count,
                [&](std::uint32_t u) { return s.deferred_resident[res_base + u] != 0U; });
        }
    }
#ifdef STRIX_HAVE_TIERSTREAM_LANDING_HINT
    if (s.early_ids) {
        for (unsigned l = 1; l <= 2; ++l) {
            auto& row = s.history.rows[l];
            std::copy_n(s.early_ids + (l - 1) * top_k, top_k, row.ids.begin());
            row.count = top_k;
        }
    }
#endif
    if (s.retired_files) {
        ++s.windows;
        s.replays += graphed;
        s.retired.files = std::accumulate(s.retired_files, s.retired_files + layers, std::uint64_t{0});
        s.files += s.retired.files;
    }
    ++s.passes;
    s.launches += graphed;
    s.cold += s.reply->miss_mask != 0;
    ts_dg_stats after{};
    require_ts(ts_stats_dg(s.ctx.get(), &after));
    s.demand += after.lookups - s.before.lookups;
    s.missed += after.misses - s.before.misses;
    const auto exposed = after.disk_wait_ns + after.landing_wait_ns;
    const auto delta = exposed - s.before.disk_wait_ns - s.before.landing_wait_ns;
    s.bandwidth = native_exposed_gbps(after.disk_read_bytes + after.landing_promoted * (3 * matrix), exposed);
    if (s.retired_files) {
        s.retired.lookups = after.lookups - s.before.lookups;
        s.retired.miss_ms = s.retired.files ? static_cast<double>(delta) * 1e-6 / static_cast<double>(s.retired.files) : 0.0;
    }
    s.wait_per_row.fill(0);
    if (s.reply->miss_mask) s.wait_per_row[s.reply->layer] = static_cast<double>(delta) * 1e-9 / rows;
    for (unsigned l = 0; l < layers; ++l)
        s.hits[l] = 1.0 - static_cast<double>(s.reply->misses[l]) / (rows * top_k);
}

bool HipTierSite::commit_deferred_admit(unsigned accepted_rows) {
    auto& s = *state_;
    if (!s.deferred_admit.enabled()) return false;
    std::lock_guard lock(s.boundary);
    return s.deferred_admit.commit_accepted(s.ctx.get(), accepted_rows);
}

bool HipTierSite::commit_deferred_admit_mask(std::uint64_t accepted_mask) {
    auto& s = *state_;
    if (!s.deferred_admit.enabled()) return false;
    std::lock_guard lock(s.boundary);
    return s.deferred_admit.commit_accepted_mask(s.ctx.get(), accepted_mask);
}

void HipTierSite::discard_deferred_admit() {
    auto& s = *state_;
    std::lock_guard lock(s.boundary);
    s.deferred_admit.discard(s.ctx.get());
}

void HipTierSite::decode(unsigned layer, const std::uint32_t* ids, unsigned rows,
                         ds41::GateUpView gate, ds41::RoutesProductView down, void* stream, bool pass, bool hits_only, bool misses_only) {
    auto& s = *state_;
    std::unique_lock lock(s.boundary, std::defer_lock);
    if (!pass) {
        lock.lock();
        if (s.deferred_admit.is_context_deferred()) s.deferred_admit.disable(s.ctx.get());
    }
    auto* ctx = s.ctx.get();
    const auto queue = static_cast<hipStream_t>(stream);
    const int g = static_cast<int>(layer);
    const auto w = weights(layer, gate.limit);
    if (s.heat && rows && !misses_only) {
        ::strix::tier::record_heat<<<(rows * top_k + 127) / 128, 128, 0, queue>>>(
            ids, rows * top_k, experts, s.heat + layer * experts);
        require_hip(hipGetLastError());
    }
    s.wait_per_row[layer] = 0;
    gate.gate = w.gate;
    gate.up = w.up;
    gate.row_bytes = w.gate_row_bytes;
    gate.expert_stride_bytes = matrix;
    down.weights = w.down;
    down.row_bytes = w.down_row_bytes;
    down.expert_stride_bytes = matrix;
    gate.resident = down.resident = w.resident;
    // A sliced prefill may yield to a decode between MoE chunks. A held
    // layer is complete and cannot be exported as a layer token.
    s.release_warm(layer);
    const bool short_rows = rows && rows <= moe_core::short_b17_rows;
    const auto project = [&] {
        if (s.short_b17 && short_rows) return ds41::enqueue_short_b17(gate, down, stream);
        ds41::enqueue_gate_up(w.gate_up_format, gate, stream);
        ds41::enqueue_routes_product(w.down_format, down, stream);
    };
    if (pass) {
        if (hits_only || misses_only) {
            gate.resident.ready = down.resident.ready = s.ready;
            gate.resident.hits = down.resident.hits = hits_only;
            if (hits_only) {
                ds41::enqueue_resident_snapshot(w.resident, s.local_count, s.ready, stream);
                require_hip(hipMemsetAsync(down.out, 0, rows * top_k * down.outputs * sizeof(float), queue));
                project();
                return;
            }
        }
        // A miss stalls only the dependent projection. Never replay a
        // window write, compressor carry flip or attention update.
        require_ts(ts_dg_enqueue_wait(ctx, g, stream));
        ds41::enqueue_route_probe(w.resident, s.local_count, gate.routes.experts, rows * top_k,
                                  gate.routes.counts, nullptr, s.directory, s.mailbox, true, stream);
        gate.resident.slot_of = down.resident.slot_of = s.directory;
        gate.resident.frozen = down.resident.frozen = true;
        project();
        return;
    }
    const bool eligible = s.graphs && short_rows && queue;
    const auto all_hit = [&] {
        if (eligible) s.graphs->launch(layer * moe_core::short_b17_rows + rows - 1,
                                       moe_core::B17ProjectionKey{gate, down}, queue, project);
        else project();
    };
    if (s.held == layer || s.staged == layer) {
        if (s.partial_hold) throw std::logic_error("decode during unsliced span");
        all_hit();
        require_hip(hipStreamSynchronize(queue));
        if (s.subset_pending && s.subset_stream == queue) {
            s.subset_pending = false;
            s.subset_stream = nullptr;
        }
        s.hits[layer] = 1.0;
        return;
    }
    gate.resident.ready = down.resident.ready = s.ready;
    if (s.subsets) {
        // Snapshot the stationary arena outside a DG layer token. The union
        // is already rank-local, and its begins still address original slots.
        if (s.subset_pending && s.subset_stream != queue) s.drain_subset();
        const auto launch_hits_deferred = [&] {
            try {
                ds41::enqueue_gate_up(w.gate_up_format, gate, stream);
                ds41::enqueue_routes_product(w.down_format, down, stream);
                s.subset_fence(queue);
            } catch (...) {
                (void)hipStreamSynchronize(queue);
                s.subset_pending = false;
                s.subset_stream = nullptr;
                throw;
            }
        };
        if (rows && s.mapped_slots) {
            const ::strix::tier::RouteDirectory directory{s.mapped_slots};
            const unsigned base = layer * s.local_count;
            bool all_resident = true;
            for (unsigned e = 0; e < s.local_count; ++e) {
                if (directory.lookup(base + e) < 0) {
                    all_resident = false;
                    break;
                }
            }
            if (all_resident) {
                gate.resident.ready = down.resident.ready = nullptr;
                launch_hits_deferred();
                s.hits[layer] = 1.0;
                return;
            }
        }
        const auto max_groups = static_cast<unsigned>(std::min<std::size_t>(std::size_t{rows} * top_k, s.local_count));
        auto& stage = *s.subset_stage;
        stage.count = 0;
        if (!s.mapped_slots) ds41::enqueue_resident_snapshot(w.resident, s.local_count, s.ready, stream);
        require_hip(hipMemcpyAsync(&stage.count, gate.routes.counts, sizeof(stage.count), hipMemcpyDeviceToHost, queue));
        if (max_groups)
            require_hip(hipMemcpyAsync(stage.groups, gate.routes.experts, max_groups * sizeof(unsigned), hipMemcpyDeviceToHost, queue));
        if (!s.mapped_slots)
            require_hip(hipMemcpyAsync(stage.ready, s.ready, s.local_count, hipMemcpyDeviceToHost, queue));
        require_hip(hipStreamSynchronize(queue));
        s.subset_pending = false;
        s.subset_stream = nullptr;
        const unsigned n = stage.count;
        if (n > max_groups) throw std::runtime_error("invalid native subset union");
        auto& misses = s.subset_misses;
        misses.clear();
        if (s.mapped_slots) {
            const ::strix::tier::RouteDirectory directory{s.mapped_slots};
            const unsigned base = layer * s.local_count;
            for (unsigned j = 0; j < n; ++j) {
                const unsigned expert = stage.groups[j];
                if (expert >= s.local_count) throw std::out_of_range("invalid native subset expert");
                if (directory.lookup(base + expert) < 0) misses.push_back(j);
            }
        } else {
            for (unsigned j = 0; j < n; ++j) {
                const unsigned expert = stage.groups[j];
                if (expert >= s.local_count) throw std::out_of_range("invalid native subset expert");
                if (!stage.ready[expert]) misses.push_back(j);
            }
        }
        s.demand += n;
        s.missed += misses.size();
        s.hits[layer] = n ? 1.0 - double(misses.size())/n : 1.0;
        if (!n) return;
        if (misses.empty()) {
            gate.resident.ready = down.resident.ready = nullptr;
            launch_hits_deferred();
            return;
        }
        gate.resident.hits = down.resident.hits = true;
        s.subsets->run(s.sources.at(layer), stage.groups, misses, queue,
            [&](unsigned j, const unsigned char* base, bool first) {
                // A zero expert stride selects this single mapped weight slot.
                const auto narrow = [j](auto& v) {
                    v.resident = {};
                    v.expert_stride_bytes = 0;
                    v.routes.begins += j;
                    v.routes.experts += j;
                    v.routes.expert_count = 1;
                    v.routes.counts = nullptr;
                };
                if (first) {
                    auto v = gate;
                    narrow(v);
                    v.gate = base;
                    v.up = base + 2*matrix;
                    ds41::enqueue_gate_up(w.gate_up_format, v, stream);
                } else {
                    auto v = down;
                    narrow(v);
                    v.weights = base + matrix;
                    ds41::enqueue_routes_product(w.down_format, v, stream);
                }
            }, [&] {
                if (misses.size() < n) {
                    if (s.mapped_slots) ds41::enqueue_resident_snapshot(w.resident, s.local_count, s.ready, stream);
                    ds41::enqueue_gate_up(w.gate_up_format, gate, stream);
                    ds41::enqueue_routes_product(w.down_format, down, stream);
                }
            });
        // Every miss retires its own consumer event on queue inside subsets->run,
        // ordered after the hit launches above, so queue is already drained here.
        return;
    }
    unsigned count = rows * top_k;
    if (s.local_count != experts) {
        // BuildRoutesView has already filtered and rebased the union. The
        // export API takes a host count and accepts no padding or empty part.
        unsigned shape[2]{};
        require_hip(hipMemcpyAsync(shape, gate.routes.counts, sizeof(shape), hipMemcpyDeviceToHost, queue));
        require_hip(hipStreamSynchronize(queue));
        count = shape[0];
        if (!count) {
            s.hits[layer] = 1.0;
#ifdef STRIX_HAVE_TIERSTREAM_LANDING_HINT
            s.history.rows[layer].count = 0;
#endif
            return;
        }
        if (count > s.local_count || count > rows * top_k)
            throw std::runtime_error("native expert route count out of range");
        if (s.short_b17 && short_rows && !eligible) {
            if (!shape[1] || shape[1] > rows) throw std::runtime_error("invalid native expert bucket size");
            moe_core::trim_b17_grid(gate, down, count, shape[1]);
        }
        ids = gate.routes.experts;
    }
    const auto ids_per_part = s.ids_per_part;
    const int parts = static_cast<int>((count + ids_per_part - 1) / ids_per_part);
    ts_dg_stats before{}, after{};
    require_ts(ts_stats_dg(ctx, &before));
#if __has_include(<tierstream/dg_matrix.h>)
    tier::EarlyRow<tier::HipEarlySlot> early;
    if (s.early && rows == 1 && gate.routes.max_rows == 1 && gate.routes.counts && gate.routes.outputs &&
        !gate.gate_out && !gate.up_out && gate.inter == 2304) {
        early.begin(*s.early, g, queue, ids, top_k, [gate, format = w.gate_up_format](auto& slot) {
            auto v = gate;
            auto* one = slot.single_route();
            v.routes = {one, one, one, one, 1, 1, one + 1};
            v.resident = {};
            v.expert_stride_bytes = 0;
            v.gate = slot.weights;
            v.up = static_cast<unsigned char*>(slot.weights) + 2*matrix;
            v.act_codes = reinterpret_cast<int8_t*>(slot.payload());
            v.act_deltas = reinterpret_cast<float*>(slot.payload() + v.inter);
            v.act_sums = reinterpret_cast<int32_t*>(slot.payload() + v.inter + v.inter/8);
            ds41::enqueue_gate_up(format, v, slot.stream);
        });
    }
#endif
    require_ts(ts_dg_begin_layer(ctx, g, parts));
#ifdef STRIX_HAVE_TIERSTREAM_LANDING_HINT
    // begin_layer clears queued hints. Submit nearest first on the owner
    // thread, before the first part export, while the layer token is open.
    if (s.rolling) {
        s.history.suggest(layer, [&](unsigned next, const auto& hint) {
            require_ts(ts_dg_landing_hint(ctx, next, hint.ids.data(), hint.count));
            ++s.hint_calls;
        });
    }
#endif
    s.hint_pending = false;
    require_ts(ts_dg_enqueue_begin(ctx, stream));
    for (int p = 0; p < parts; ++p) {
        const unsigned off = static_cast<unsigned>(p) * ids_per_part;
        require_ts(ts_dg_enqueue_export_part(ctx, g, p, reinterpret_cast<const int32_t*>(ids + off),
                                             static_cast<int>(std::min<unsigned>(ids_per_part, count - off)), stream));
    }
    ds41::enqueue_resident_snapshot(w.resident, s.local_count, s.ready, stream, eligible ? ids : nullptr, count);
    std::uint8_t complete = 0;
    if (eligible) {
        // Use the frozen partition. A late landing still belongs to the miss pass.
        require_hip(hipMemcpyAsync(&complete, s.ready + s.local_count, 1, hipMemcpyDeviceToHost, queue));
        require_hip(hipStreamSynchronize(queue));
    }
    gate.resident.hits = down.resident.hits = true;
    if (complete) all_hit();
    else project();
    for (int p = 0; p < parts; ++p) require_ts(ts_dg_enqueue_wait_part(ctx, g, p, stream));
    if (!complete) {
        gate.resident.hits = down.resident.hits = false;
#if __has_include(<tierstream/dg_matrix.h>)
        const bool split = early.project(gate.routes.counts, gate.routes.outputs,
            [&](unsigned j, unsigned output, auto* slot) {
                if (slot) {
                    early.publish_a8(*slot, output, gate.inter, gate.act_codes, gate.act_deltas, gate.act_sums);
                    return;
                }
                auto v = gate;
                v.routes.experts += j;
                v.routes.begins += j;
                v.routes.expert_count = 1;
                v.routes.counts = nullptr;
                ds41::enqueue_gate_up(w.gate_up_format, v, stream);
            });
        if (split) ds41::enqueue_routes_product(w.down_format, down, stream);
        else
#endif
        project();
    }
#ifdef STRIX_HAVE_TIERSTREAM_LANDING_HINT
    // Include the history copy in the token's completion edge.
    auto& history = s.history.rows[layer];
    const unsigned saved = s.rolling ? std::min(count, top_k) : 0U;
    if (saved) require_hip(hipMemcpyAsync(history.ids.data(), ids, saved * sizeof(*ids), hipMemcpyDeviceToHost, queue));
#endif
    // end_rows waits for the end kernel and the service. No stream drain
    // is needed when every reader and the history copy precede that kernel.
    require_ts(ts_dg_enqueue_end_layer(ctx, stream));
    require_ts(ts_dg_end_rows(ctx, rows));
#ifdef STRIX_HAVE_TIERSTREAM_LANDING_HINT
    history.count = saved;
#endif
    require_ts(ts_stats_dg(ctx, &after));
    // Use exposed wall wait, not the summed durations of overlapped reads.
    const auto exposed = [](const ts_dg_stats& stats) {
        return stats.disk_wait_ns + stats.landing_wait_ns;
    };
    if (rows && exposed(after) > exposed(before))
        s.wait_per_row[layer] = static_cast<double>(exposed(after) - exposed(before)) * 1e-9 / rows;
    const auto lookups = after.lookups - before.lookups;
    s.demand += lookups;
    s.missed += after.misses - before.misses;
    if (lookups) s.hits[layer] = 1.0 - static_cast<double>(after.misses - before.misses) / static_cast<double>(lookups);
    // A promoted unit also satisfied a miss. Do not count unused speculative
    // reads toward the effective demand rate.
    s.bandwidth = native_exposed_gbps(after.disk_read_bytes + after.landing_promoted * (3 * matrix), exposed(after));
}
}
#endif
