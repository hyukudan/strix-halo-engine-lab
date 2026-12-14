// DS41 prefill routed experts on the shared integer W4A4 body (STRIX_MOE_EXPERT_GEMM=w4a4; FAST / TURBO only, default off).
// Included inside strix::deepseek41 (anonymous namespace) by hip_deepseek41_prefill.hip. The body, the planner, the streamed GGUF
// encoder and the routed entry are shared (moe_core/routed_iu4a4.hpp, moe_core/grouped_iu4a4_csr.hpp); this file only binds
// DS41's storage (IQ2_XXS gate / up, Q2_K down: hip_ggml block_element), its clamped SwiGLU and its A8 rows. The resident
// step table of a layer is searched on the device from the stored experts (grouped_iu4a4_csr::hip::enqueue_stream_gguf_steps
// under the policy's weight rule per projection: bitwise the host build_matrix steps of the same decoded values; no host
// copy of the experts, no wait), at load for every layer of the load mask (STRIX_DS41_W4A4_STEPS_AT_LOAD, default on:
// Routed::prebuild; resident experts only) or else on the layer's first W4A4 pass. The routed pass writes the raw slot rows into PrefillMoe's own raw buffer (same layout as
// its down products); the existing combine (shared expert + low / high halves, route weights, order) then runs unchanged.
// Rows: a layer runs W4A4 only when its total prompt rows (the run's row plan, the same number on both ranks) reach
// STRIX_DS41_W4A4_MIN_ROWS (default 8192); below that it keeps the A8 route and gets no step table and no encode (the
// cone's decoder layers run a few hundred to a few thousand rows: an encode of the whole held bank costs more there than
// the W4A4 GEMM saves). The layer set therefore depends on the prompt length.
// Memory: the tables of the admitted layers, the layer scratch and the passes' plan / workspace are counted first
// (missing_bytes, against the device's free memory; two ranks: before the vote) and allocated only once admitted
// (allocate; two ranks: after both ranks voted W4A4). A decline for memory releases everything; any other decline keeps the
// step tables (release, keep_steps), so a short prompt does not cost the next long one its tables. A layer with no rows
// on this rank builds and encodes nothing.
// Two ranks (expert parallel, not expert TP): each rank holds experts [first, end) of the bank (192 of 384); its step table,
// codes and passes cover those experts only (routed_iu4a4::enqueue_owned), and its slot rows feed PrefillMoe::half_from_slots,
// the half sum of that rank's half in the half-sum order, so y = (shared + low) + high keeps its canonical form.
// The codes of a layer are encoded once per layer (prepare, on its first pass) and serve every pass of that layer (the
// peer and own pieces, the joint chunks, or the world-1 chunks): the encoder is a pure function of the stored experts and
// the resident steps, so the bits are those of an encode before each pass. The status words (one per layer) are read once,
// after the prompt (settle).
// Resident codes (STRIX_DS41_W4A4_CACHE_LAYERS, default `auto`; 0 off): the first layers of a run's W4A4 set each get a code buffer of
// their own instead of the shared scratch. The first prompt encodes into it with the same encoder; while the layer's key
// (layer and expert tensor pointers, the key of the scratch) and its step table stand, later prompts skip that encode and
// read the same bytes. Only the buffer the passes read changes, so the bits are those of the scratch route. A key encoded
// by a prompt counts for later prompts only after that prompt's settle waited for the stream; a prompt that never settled
// (a failed or aborted run) leaves no key (begin_prompt drops it). The buffers never decline W4A4: an admission short of
// memory evicts them first (evict_cache).

namespace w4a4 {

namespace csr = ::strix::moe_core::grouped_iu4a4_csr;
namespace routed = ::strix::moe_core::routed_iu4a4;

inline constexpr unsigned kExperts = 384U, kTopK = 6U, kHidden = 5120U, kInter = 2304U;
using ::strix::ds41::w4a4_cache::kPolicy;

using ::strix::ds41::w4a4_cache::policy_layer;
// The weight rule of each projection's image: the policy's, or the 16-level rule (STRIX_DS41_W4A4_WEIGHT=mse_s16). The step
// search and the code encode take the same rule (the encode reads only its code range).
[[nodiscard]] inline csr::rot::WeightRule weight_rule(::strix::lowprec::a4::Projection p) {
    return ::strix::ds41::w4a4_cache::weight_s16() ? csr::rot::WeightRule::mse_s16 : csr::weight_rule(kPolicy.of(p).weight);
}
// The summary's name of that rule (gate / up and down share the policy's word).
[[nodiscard]] inline const char* weight_rule_name() {
    if (::strix::ds41::w4a4_cache::weight_s16()) return "mse_s16";
    return kPolicy.gate_up.weight == ::strix::lowprec::a4::WeightRule::mse_clip ? "mse_clip" : "amax";
}
static_assert(csr::supported(kHidden, kInter), "DS41 routed geometry is a W4A4 shape");

// FAST / TURBO class and the explicit opt-in. nullptr: selected; else the decline reason (printed once per reason). Two
// expert-parallel ranks are admitted (each runs its held experts into the half-sum combine); expert TP is not (each rank
// holds half of every expert's intermediate rows, not the W4A4 shape).
[[nodiscard]] inline const char* decline_reason(bool fast_moe, bool fast_i4_on, bool expert_tp) {
    if (::strix::moe_core::expert_gemm::override_from_env() != ::strix::moe_core::expert_gemm::Override::w4a4) return "";
    if (!fast_moe) return "needs the FAST MoE profile (ds41-moe-relaxed-v1)";
    if (fast_i4_on) return "the DS41 iu4 routed lever is on";
    if (expert_tp) return "expert tensor parallel runs a half expert set";
    return nullptr;
}
[[nodiscard]] inline std::optional<::strix::ds41::w4a4_cache::A8Override> extra_a8() {
    const char* text = ::strix::envcfg::text("STRIX_DS41_W4A4_A8_LAYERS");
    return ::strix::ds41::w4a4_cache::a8_layers(text ? text : "");
}
inline constexpr const char* kBadA8 = "invalid STRIX_DS41_W4A4_A8_LAYERS (expected none or comma-separated layers/ranges in 0..39, each optionally :all or :down)";
// Per layer: nullptr = this layer runs on the shared body; "" = the policy keeps it at A8 (not a decline); else the reason.
[[nodiscard]] inline const char* layer_reason(std::uint32_t layer, std::uint32_t top_k, std::uint32_t experts, std::uint32_t hidden,
                                              std::uint32_t inter) {
    if (top_k != kTopK || experts != kExperts || hidden != kHidden || inter != kInter) return "geometry is not the DS41 routed shape";
    if (const char* why = ::strix::ds41::w4a4_cache::policy_reason()) return why;
    return policy_layer(layer) ? nullptr : "";
}
inline void decline_once(const char* reason) {
    if (reason == nullptr || reason[0] == 0) return;
    static std::mutex m;
    static std::set<std::string> seen;
    const std::lock_guard lock(m);
    if (seen.insert(reason).second)
        ::strix::profile::record_decline({"STRIX_MOE_EXPERT_GEMM", "w4a4", "incumbent routed experts",
                                          ::strix::profile::DeclineOrigin::backend, {}, std::string("ds41 prefill: ") + reason},
                                         std::cerr);
}

// DS41's clamped SwiGLU, the FP path's own expression (strix::ds41::swiglu_clamped).
struct Act {
    float limit;
    __device__ __forceinline__ float operator()(float gate, float up) const { return ::strix::ds41::swiglu_clamped(gate, up, limit); }
};

class Routed {
public:
    // What one prompt's W4A4 work cost on this rank (settle; the device time between events on the stream).
    struct Timing {
        unsigned encodes = 0;     // code encodes (prepare) of the prompt
        double encode_ms = 0.0;   // their device time
        double steps_ms = 0.0;    // step table searches of the prompt (first use of a layer only)
        unsigned capacity = 0;    // the widest pass window (MC) of the prompt
        unsigned cache_hits = 0;  // layers of the prompt that read resident codes with no encode
    };
    // The experts this rank holds, [first, end) of the bank of kExperts (world 1: the whole bank), and the layer count
    // (one status word per layer). Nothing is allocated here (allocate).
    Routed(std::uint32_t first, std::uint32_t end, std::uint32_t layers) : owned_{first, end} {
        if (!::strix::moe_core::expert_rows::admits(owned_, kExperts) || layers == 0U)
            throw std::invalid_argument("deepseek41 prefill: W4A4 owned expert range");
        layers_.resize(layers);
        built_.assign(layers, std::uint8_t{0});
        used_.assign(layers, std::uint8_t{0});
        cache_.resize(layers);
        cache_key_.assign(layers, Prepared{});
        cache_on_.assign(layers, std::uint8_t{0});
        unsettled_.assign(layers, std::uint8_t{0});
    }
    ~Routed() {
        for (auto& e : events_)
            for (auto* x : e) (void)hipEventDestroy(x);
    }
    Routed(const Routed&) = delete;
    Routed& operator=(const Routed&) = delete;
    // Device bytes allocate(mask, capacity) still needs: the step tables of the layers in `mask` (layer_mask), the layer
    // scratch of the codes, the status words, and the plan / workspace of passes of up to `capacity` rows. Nothing is
    // allocated (two ranks: this is the check each rank votes with).
    [[nodiscard]] std::size_t missing_bytes(const std::vector<std::uint8_t>& mask, unsigned capacity) const {
        constexpr std::size_t slack = 256U;  // Dev's tail slack per allocation
        std::size_t bytes = 0;
        for (std::size_t l = 0; l < std::min(mask.size(), layers_.size()); ++l)
            if (mask[l] != 0U && layers_[l].n == 0U) bytes += table_floats() * 4U + slack;
        if (scratch_.n == 0U) bytes += scratch_bytes() + 256U + slack;
        if (status_.n == 0U) bytes += layers_.size() * 4U + slack;
        if (capacity > capacity_) {
            using S = routed::Sizes<kExperts, kTopK>;
            bytes += S::plan(capacity) + S::workspace(capacity, kHidden, kInter) + 2U * slack;
        }
        return bytes;
    }
    // Device bytes of one layer's resident codes (the layer scratch's size, with Dev's slack).
    [[nodiscard]] std::size_t cache_bytes() const { return scratch_bytes() + 256U + 256U; }
    // How many of the first `want` layers of `mask` can hold resident codes when `budget` bytes may still be allocated
    // for them (layers that already hold a buffer cost nothing). Nothing is allocated.
    [[nodiscard]] unsigned cache_fit(const std::vector<std::uint8_t>& mask, unsigned want, std::size_t budget) const {
        std::vector<std::uint8_t> held(cache_.size(), std::uint8_t{0});
        for (std::size_t l = 0; l < cache_.size(); ++l) held[l] = cache_[l].n != 0U ? 1U : 0U;
        return ::strix::ds41::w4a4_cache::fit(mask, held, want, cache_bytes(), budget);
    }
    // Frees every resident code buffer (an admission short of memory: the cache never declines W4A4). Waits for the
    // stream first (passes already enqueued may still read them); the step tables, the scratch and the plan / workspace
    // stay. Returns how many buffers were freed (0: none held, no wait).
    unsigned evict_cache(hipStream_t st) {
        unsigned freed = 0;
        for (const auto& codes : cache_) freed += codes.n != 0U ? 1U : 0U;
        if (freed == 0U) return 0U;
        check(hipStreamSynchronize(st), "w4a4 resident codes evict");
        for (auto& codes : cache_) codes = Dev<std::uint8_t>();
        std::fill(cache_key_.begin(), cache_key_.end(), Prepared{});
        std::fill(cache_on_.begin(), cache_on_.end(), std::uint8_t{0});
        std::fill(unsettled_.begin(), unsettled_.end(), std::uint8_t{0});
        return freed;
    }
    // The layers of `mask` whose passes read resident codes (after allocate).
    [[nodiscard]] unsigned cached_layers(const std::vector<std::uint8_t>& mask) const {
        unsigned n = 0;
        for (std::size_t l = 0; l < std::min(mask.size(), layers_.size()); ++l)
            if (mask[l] != 0U && cache_on_[l] != 0U) ++n;
        return n;
    }
    // Allocates what missing_bytes counts (throws on a failed allocation; the caller releases on a decline), then the
    // resident codes of the first `cache_layers` layers of `mask` (cache_fit; two ranks: the smaller count of the pair).
    // At most `cache_limit` layers hold a buffer: a buffer of a layer outside this set is kept (still valid for a later
    // prompt) unless a layer of the set needs its place. A failed buffer allocation only ends the set early (those
    // layers use the scratch). cache_layers = 0 keeps every pass on the scratch.
    void allocate(const std::vector<std::uint8_t>& mask, unsigned capacity, unsigned cache_layers, unsigned cache_limit, hipStream_t st) {
        if (scratch_.n == 0U) scratch_ = Dev<std::uint8_t>(scratch_bytes() + 256U);
        if (status_.n == 0U) {
            status_ = Dev<unsigned>(layers_.size());
            check(hipMemset(status_.p, 0, layers_.size() * 4U), "w4a4 status init");
        }
        for (std::size_t l = 0; l < std::min(mask.size(), layers_.size()); ++l)
            if (mask[l] != 0U && layers_[l].n == 0U) layers_[l] = Dev<float>(table_floats());
        reserve(capacity, st);
        window_ = capacity;
        place_cache(mask, cache_layers, std::max(cache_layers, cache_limit), st);
    }
    // Frees the W4A4 allocations of a declined admission. keep_steps = false (memory short: a memory decline or a failed
    // allocation, ds41::w4a4_cache::memory_short): everything; the next admission starts from nothing and searches the
    // step tables again (the same bits). keep_steps = true (any other decline, e.g. a prompt whose layers stay below the
    // row threshold): the step tables (and their built flags) stay, the codes, scratch, plan and workspace go. Waits for
    // the stream first.
    void release(hipStream_t st, bool keep_steps = false) {
        check(hipStreamSynchronize(st), "w4a4 release");
        if (!keep_steps) {
            for (auto& t : layers_) t = Dev<float>();
            std::fill(built_.begin(), built_.end(), std::uint8_t{0});
        }
        for (auto& codes : cache_) codes = Dev<std::uint8_t>();
        std::fill(cache_key_.begin(), cache_key_.end(), Prepared{});
        std::fill(cache_on_.begin(), cache_on_.end(), std::uint8_t{0});
        std::fill(unsettled_.begin(), unsettled_.end(), std::uint8_t{0});
        scratch_ = Dev<std::uint8_t>();
        workspace_ = Dev<std::uint8_t>();
        plan_ = Dev<unsigned>();
        status_ = Dev<unsigned>();
        std::fill(used_.begin(), used_.end(), std::uint8_t{0});
        prepared_ = {};
        capacity_ = window_ = 0;
    }
    // STRIX_DS41_W4A4_STEPS_AT_LOAD: the step tables of the layers of `mask` (Impl::prebuild_w4a4_steps, after check_w4a4
    // counted them), searched now with the call and inputs of prepare's first-use search (the held experts' resident
    // tensors, tensor(layer, "gate" / "up" / "down"); full table, the run's weight rules): the same bytes, and the layer's
    // first pass finds built_ set. A layer that already holds its table is skipped. Waits for the stream once and prints
    // the layer count, the bytes and the device time. Throws on a failed allocation (the caller releases).
    template <class Tensor>
    void prebuild(const std::vector<std::uint8_t>& mask, const Tensor& tensor, hipStream_t st) {
        std::array<hipEvent_t, 2> e{};
        for (auto& x : e) check(hipEventCreate(&x), "w4a4 step tables at load");
        check(hipEventRecord(e[0], st), "w4a4 step tables at load");
        unsigned built = 0;
        for (std::size_t l = 0; l < std::min(mask.size(), layers_.size()); ++l) {
            if (mask[l] == 0U || built_[l] != 0U) continue;
            const auto layer = static_cast<std::uint32_t>(l);
            if (layers_[l].n == 0U) layers_[l] = Dev<float>(table_floats());
            const csr::hip::StoredExperts w = stored(tensor(layer, "gate"), tensor(layer, "up"), tensor(layer, "down"));
            check(csr::hip::enqueue_stream_gguf_steps(w, owned_.count(), kHidden, kInter, true, weight_rule(::strix::lowprec::a4::Projection::gate_up),
                                                      weight_rule(::strix::lowprec::a4::Projection::down), layers_[l].p, st),
                  "w4a4 step table at load");
            built_[l] = 1U;
            ++built;
        }
        check(hipEventRecord(e[1], st), "w4a4 step tables at load");
        check(hipStreamSynchronize(st), "w4a4 step tables at load");
        float ms = 0.0F;
        if (hipEventElapsedTime(&ms, e[0], e[1]) != hipSuccess) ms = 0.0F;
        for (auto* x : e) (void)hipEventDestroy(x);
        const double bytes = static_cast<double>(table_floats() * 4U);
        std::fprintf(stderr, "ds41 prefill: W4A4 step tables of %u layer(s) built at load (experts [%u, %u), %.0f MiB each, %.2f GiB, %.1f ms)\n",
                     built, owned_.first, owned_.end, bytes / 1048576.0, bytes * built / 1073741824.0, static_cast<double>(ms));
    }
    [[nodiscard]] unsigned window() const noexcept { return window_; }
    // The layer's step table is allocated (admitted): a run takes W4A4 at a layer only then, so nothing is allocated
    // mid-prompt and, on two ranks, both ranks hold the same layers (the same voted admissions).
    [[nodiscard]] bool holds(std::uint32_t layer) const noexcept { return layer < layers_.size() && layers_[layer].n != 0U; }

    // One routed pass, split at window_ rows, into `slots` (raw slot rows [row * K + slot][hidden]; two
    // ranks: the slots of held experts only). The layer's step table is searched on its first pass (once per process) and
    // its codes are encoded before the layer's first pass of the prompt (prepare); a later pass of the layer reuses them,
    // and if another layer (or other expert tensors) was prepared since, this layer's codes are encoded again first (the
    // same bytes). A layer with resident codes (allocate) is encoded into its own buffer the first time and reads it with
    // no encode while its key stands; the first pass of the prompt still clears its status word.
    // A layer with no rows on this rank never gets past the first line: no table, no encode.
    // full = false (route kRouteGateUp, a ":down" A8 fallback): gate / up only. `slots` takes the activated rows h
    // ([row * K + slot][kInter] FP32, held experts only) for the engine's incumbent A8 down (PrefillMoe::down_from_slots);
    // only the gate / up codes are encoded (the key carries the form, so a later full pass of the layer encodes again).
    void run(std::uint32_t layer, const std::uint8_t* gate, const std::uint8_t* up, const std::uint8_t* down, const std::uint32_t* ids,
             unsigned rows, const std::int8_t* codes, const float* deltas, float limit, float* slots, hipStream_t st, bool full = true) {
        if (rows == 0U) return;
        if (window_ == 0U || !holds(layer)) throw std::logic_error("deepseek41 prefill: W4A4 pass before allocate");
        mc_ = window_;
        const Prepared key{layer, gate, up, down, full};
        const bool resident = cache_on_[layer] != 0U;
        if (!resident) {
            if (!(prepared_ == key)) prepare(key, scratch_.p, st);
        } else if (!(cache_key_[layer] == key)) {
            cache_key_[layer] = {};
            prepare(key, cache_[layer].p, st);
        } else if (used_[layer] == 0U) {  // resident codes of an earlier prompt: no encode, a clean status word
            check(hipMemsetAsync(status_.p + layer, 0, 4U, st), "w4a4 status clear");
            used_[layer] = 1U;
            ++hits_;
        }
        std::uint8_t* const codes_image = resident ? cache_[layer].p : scratch_.p;
        // The full layout in both forms: the gate / up codes sit at the same offset, the down part is unused when !full.
        const csr::Image image = csr::stream_image(codes_image, layers_[layer].p, owned_.count(), kHidden, kInter, full);
        const std::size_t unit = full ? kHidden : kInter;  // floats per slot row: down outputs, or h
        // A retained A8 slot buffer can be wider than this admission. Reuse the
        // bounded CSR workspace in stream order, preserving every raw slot offset.
        for (std::size_t row = 0; row < rows; row += window_) {
            const auto n = std::min(window_, rows - static_cast<unsigned>(row));
            const routed::Buffers b{plan_.p, workspace_.p, slots + row * kTopK * unit, status_.p + layer};
            const routed::A8Rows input{codes + row * kHidden, deltas + row * (kHidden / 32U), kHidden};
            if (full)
                check(routed::enqueue_owned<kExperts, kTopK>(ids + row * kTopK, n, window_, owned_, input, Act{limit}, image, b, st),
                      "w4a4 owned routed pass");
            else
                check(routed::enqueue_owned_gate_up<kExperts, kTopK>(ids + row * kTopK, n, window_, owned_, input, Act{limit}, image, b, st),
                      "w4a4 owned gate/up pass");
        }
    }
    // A new prompt: settle reads the status words of the layers this prompt prepares. Resident codes an earlier prompt
    // encoded but never settled (a failed or aborted run) lose their key: this prompt encodes them again.
    void begin_prompt() noexcept {
        for (std::size_t l = 0; l < unsettled_.size(); ++l)
            if (unsettled_[l] != 0U) cache_key_[l] = {};
        std::fill(unsettled_.begin(), unsettled_.end(), std::uint8_t{0});
        std::fill(used_.begin(), used_.end(), std::uint8_t{0});
        prepared_ = {};
        built_now_ = 0;
        timed_ = 0;
        mc_ = 0;
        hits_ = 0;
    }
    // After the prompt's work, before the run's state is published: a failed plan left slot rows unwritten (refuse), a
    // non-finite row is reported. One read of the status words for the whole prompt (no wait per layer). Returns the
    // prompt's encode / search time (read after that wait).
    Timing settle(hipStream_t st) {
        Timing timing;
        timing.capacity = mc_;
        timing.cache_hits = hits_;
        if (built_now_ != 0U)
            std::fprintf(stderr, "ds41 prefill: W4A4 step tables of %u layer(s) searched on the device (experts [%u, %u), %.0f MiB each)\n",
                         built_now_, owned_.first, owned_.end, static_cast<double>(table_floats() * 4U) / 1048576.0);
        built_now_ = 0;
        if (std::find(used_.begin(), used_.end(), std::uint8_t{1}) == used_.end()) return timing;
        std::vector<unsigned> words(used_.size(), 0U);
        check(hipMemcpyAsync(words.data(), status_.p, words.size() * 4U, hipMemcpyDeviceToHost, st), "w4a4 status read");
        check(hipStreamSynchronize(st), "w4a4 status wait");
        std::fill(unsettled_.begin(), unsettled_.end(), std::uint8_t{0});  // the prompt's encodes are complete: keys stand
        timing.encodes = timed_;
        for (unsigned i = 0; i < timed_; ++i) {
            float steps = 0.0F, encode = 0.0F;
            if (hipEventElapsedTime(&steps, events_[i][0], events_[i][1]) == hipSuccess) timing.steps_ms += static_cast<double>(steps);
            if (hipEventElapsedTime(&encode, events_[i][1], events_[i][2]) == hipSuccess) timing.encode_ms += static_cast<double>(encode);
        }
        timed_ = 0;
        std::string failed;
        for (std::size_t layer = 0; layer < used_.size(); ++layer) {
            if (used_[layer] == 0U) continue;
            if ((words[layer] & routed::kPlanFailed) != 0U) failed += (failed.empty() ? "" : ", ") + std::to_string(layer);
            if ((words[layer] & routed::kNonFinite) != 0U)
                std::fprintf(stderr, "ds41 prefill: W4A4 routed pass saw a non-finite value at layer %zu\n", layer);
        }
        std::fill(used_.begin(), used_.end(), std::uint8_t{0});
        if (!failed.empty())
            throw std::runtime_error("deepseek41 prefill: W4A4 routed plan failed (expert id out of range) at layer(s) " + failed);
        return timing;
    }

private:
    struct Prepared {
        std::uint32_t layer = 0xFFFFFFFFU;
        const std::uint8_t* gate = nullptr;
        const std::uint8_t* up = nullptr;
        const std::uint8_t* down = nullptr;
        bool full = true;  // down codes encoded too (false: gate / up only, route kRouteGateUp)
        bool operator==(const Prepared&) const = default;
    };
    [[nodiscard]] std::size_t table_floats() const { return csr::step_table_floats(owned_.count(), kHidden, kInter, true); }
    static_assert(::strix::ds41::w4a4_cache::step_table_bytes(1U, kHidden, kInter) == csr::step_table_floats(1U, kHidden, kInter, true) * 4U,
                  "the admission's step-table bytes are the table's");
    [[nodiscard]] std::size_t scratch_bytes() const { return csr::stream_layout(owned_.count(), kHidden, kInter, true).bytes; }
    static csr::hip::StoredExperts stored(const std::uint8_t* gate, const std::uint8_t* up, const std::uint8_t* down) {
        const std::size_t gate_row = ds41::block_bytes(ds41::WeightFormat::iq2_xxs) * (kHidden / ds41::super_block_elements);
        const std::size_t down_row = ds41::block_bytes(ds41::WeightFormat::q2_k) * (kInter / ds41::super_block_elements);
        csr::hip::StoredExperts w{};
        w.gate = {gate, std::size_t{kInter} * gate_row, gate_row};
        w.up = {up, std::size_t{kInter} * gate_row, gate_row};
        w.down = {down, std::size_t{kHidden} * down_row, down_row};
        w.gate_up_type = ::strix::hip_ggml::type_iq2_xxs;
        w.down_type = ::strix::hip_ggml::type_q2_k;
        return w;
    }
    // The layer's step table (searched on the device on the layer's first pass; the expert tensors are device pointers,
    // resident or this layer's streamed slot, of the held experts, local expert 0 first), then its codes into the layer
    // scratch or into the layer's resident buffer (`codes`); clears the layer's status word. Every pass of the layer reads
    // these codes.
    void prepare(const Prepared& key, std::uint8_t* codes, hipStream_t st) {
        const std::uint32_t layer = key.layer;
        if (layer >= layers_.size() || scratch_.n == 0U || status_.n == 0U || codes == nullptr)
            throw std::logic_error("deepseek41 prefill: W4A4 pass before allocate");
        if (layers_[layer].n == 0U) throw std::logic_error("deepseek41 prefill: W4A4 pass at a layer the admission did not allocate");
        const csr::hip::StoredExperts w = stored(key.gate, key.up, key.down);
        if (timed_ == events_.size()) {
            std::array<hipEvent_t, 3> e{};
            for (auto& x : e) check(hipEventCreate(&x), "w4a4 timing event");
            events_.push_back(e);
        }
        const auto& ev = events_[timed_++];
        check(hipEventRecord(ev[0], st), "w4a4 timing");
        if (built_[layer] == 0U) {
            check(csr::hip::enqueue_stream_gguf_steps(w, owned_.count(), kHidden, kInter, true, weight_rule(::strix::lowprec::a4::Projection::gate_up),
                                                      weight_rule(::strix::lowprec::a4::Projection::down), layers_[layer].p, st),
                  "w4a4 step table");
            built_[layer] = 1U;
            ++built_now_;
        }
        check(hipEventRecord(ev[1], st), "w4a4 timing");
        check(hipMemsetAsync(status_.p + layer, 0, 4U, st), "w4a4 status clear");
        check(csr::hip::enqueue_stream_gguf(w, owned_.count(), kHidden, kInter, key.full, layers_[layer].p, codes, st,
                                            weight_rule(::strix::lowprec::a4::Projection::gate_up),
                                            weight_rule(::strix::lowprec::a4::Projection::down)),
              "w4a4 stream codes");
        check(hipEventRecord(ev[2], st), "w4a4 timing");
        if (codes == scratch_.p) prepared_ = key;
        else {
            cache_key_[layer] = key;  // serves this prompt's later passes; later prompts only after settle
            unsettled_[layer] = 1U;
        }
        used_[layer] = 1U;
    }
    // The resident code buffers of the first `count` layers of `mask`, at most `limit` buffers held (allocate).
    void place_cache(const std::vector<std::uint8_t>& mask, unsigned count, unsigned limit, hipStream_t st) {
        std::fill(cache_on_.begin(), cache_on_.end(), std::uint8_t{0});
        std::vector<std::uint8_t> target(layers_.size(), std::uint8_t{0});
        unsigned chosen = 0, held = 0;
        for (std::size_t l = 0; l < layers_.size(); ++l) {
            if (l < mask.size() && mask[l] != 0U && chosen < count) {
                target[l] = 1U;
                ++chosen;
            }
            if (cache_[l].n != 0U) ++held;
        }
        bool waited = false;
        const auto evict = [&]() {  // the last layer outside the set: passes already enqueued may still read it
            for (std::size_t l = layers_.size(); l-- > 0U;) {
                if (cache_[l].n == 0U || target[l] != 0U) continue;
                if (!waited) check(hipStreamSynchronize(st), "w4a4 resident codes");
                waited = true;
                cache_[l] = Dev<std::uint8_t>();
                cache_key_[l] = {};
                unsettled_[l] = 0U;
                --held;
                return true;
            }
            return false;
        };
        while (held > limit)
            if (!evict()) break;
        for (std::size_t l = 0; l < layers_.size(); ++l) {
            if (target[l] == 0U) continue;
            if (cache_[l].n == 0U) {
                if (held >= limit && !evict()) break;
                try {
                    cache_[l] = Dev<std::uint8_t>(scratch_bytes() + 256U);
                } catch (const std::runtime_error&) {
                    clear_allocation_error();
                    break;  // the remaining layers of the set keep the scratch
                }
                cache_key_[l] = {};
                ++held;
            }
            cache_on_[l] = 1U;
        }
    }
    // The plan and workspace of passes of up to `capacity` rows (the plan table is the bank's in both forms). Growing waits
    // for the stream first: passes already enqueued may still read the old buffers.
    void reserve(unsigned capacity, hipStream_t st) {
        if (capacity <= capacity_) return;
        if (capacity_ != 0U) check(hipStreamSynchronize(st), "w4a4 workspace grow");
        using S = routed::Sizes<kExperts, kTopK>;
        plan_ = Dev<unsigned>(S::plan(capacity) / 4U);
        workspace_ = Dev<std::uint8_t>(S::workspace(capacity, kHidden, kInter));
        capacity_ = capacity;
    }
    routed::Owned owned_;
    std::vector<Dev<float>> layers_;
    Dev<std::uint8_t> scratch_, workspace_;
    Dev<unsigned> plan_, status_;
    std::vector<std::uint8_t> built_, used_;
    Prepared prepared_{};
    // Resident codes: per layer its buffer (empty: none), the key its bytes were encoded from (default: not encoded),
    // whether this admission's passes read it and whether that key was encoded by a prompt that has not settled yet.
    std::vector<Dev<std::uint8_t>> cache_;
    std::vector<Prepared> cache_key_;
    std::vector<std::uint8_t> cache_on_, unsettled_;
    unsigned hits_ = 0;
    std::vector<std::array<hipEvent_t, 3>> events_;  // per encode of a prompt: before the search, before the encode, after
    unsigned capacity_ = 0, window_ = 0, built_now_ = 0, timed_ = 0, mc_ = 0;
};

}  // namespace w4a4
