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
// The plan and workspace overlay PrefillMoe's routes and A8 activations on the same stream. Under pressure the last
// physical step table serves the remaining layers in order, rebuilt with the same search before each layer's encode.
// A layer with no rows on this rank builds and encodes nothing.
// A decline for memory releases everything; any other decline keeps the step tables and their layout (release,
// keep_steps), so a short prompt does not cost the next long one its tables.
// Two ranks: in expert parallel each rank holds experts [first, end) of the bank (192 of 384); in expert TP each rank holds
// all 384 experts at half intermediate width (1152 rows, dup 420 B Q2_K down rows, STRIX_DS41_EXPERT_TP_LAYOUT=dup). Either
// way its step table, codes and passes cover its held bank (routed_iu4a4::enqueue_owned), and its slot rows feed
// PrefillMoe::half_from_slots in the canonical half-sum order, so y = (shared + low) + high keeps its canonical form.
// A full code image is encoded once and shared by all pieces of a layer. Under
// pressure, a split run lends the inactive residual to the first range and
// keeps the rest in a smaller allocation if possible. With no room for that
// tail, each piece starts with the previous piece's last range. Each
// encode uses the same stored experts and steps. One status word per layer
// covers all ranges and pieces, read once after the prompt (settle).
// Resident codes (STRIX_DS41_W4A4_CACHE_LAYERS, default `auto`; 0 off): the first layers of a run's W4A4 set each get a code buffer of
// their own instead of the shared scratch. The first prompt encodes into it with the same encoder; while the layer's key
// (layer and expert tensor pointers, the key of the scratch) and its step table stand, later prompts skip that encode and
// read the same bytes. Only the buffer the passes read changes, so the bits are those of the scratch route. A key encoded
// by a prompt counts for later prompts only after that prompt's settle waited for the stream; a prompt that never settled
// (a failed or aborted run) leaves no key (begin_prompt drops it). The buffers never decline W4A4: an admission short of
// memory evicts them first (evict_cache).

namespace w4a4 {

namespace csr = ::strix::moe_core::grouped_iu4a4_csr;
namespace wc = ::strix::ds41::w4a4_cache;
namespace routed = ::strix::moe_core::routed_iu4a4;

inline constexpr unsigned kExperts = 384U, kTopK = 6U, kHidden = 5120U, kInter = 2304U, kTpInter = 1152U;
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
static_assert(csr::supported(5120U, 1152U), "DS41 expert-TP routed geometry is a W4A4 shape");
using Sizes = routed::Sizes<kExperts, kTopK>;
[[nodiscard]] constexpr std::size_t pass_bytes(unsigned rows, unsigned inter = kInter) {
    return Sizes::plan(rows) + Sizes::workspace(rows, kHidden, inter);
}

// FAST / TURBO class and the explicit opt-in. nullptr: selected; else the decline reason (printed once per reason). Two
// expert-parallel ranks are admitted (each runs its held experts into the half-sum combine); expert TP is admitted with the
// dup layout (whole Q2_K blocks, 420 B per down row, 1152 intermediate rows per rank).
[[nodiscard]] inline const char* decline_reason(bool fast_moe, bool fast_i4_on, bool expert_tp) {
    if (::strix::moe_core::expert_gemm::override_from_env() != ::strix::moe_core::expert_gemm::Override::w4a4) return "";
    if (!fast_moe) return "needs the FAST MoE profile (ds41-moe-relaxed-v1)";
    if (fast_i4_on) return "the DS41 iu4 routed lever is on";
    if (expert_tp && ::strix::ds41::expert_tp::packed_from_env())
        return "expert tensor parallel W4A4 needs the dup layout (STRIX_DS41_EXPERT_TP_LAYOUT=dup)";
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
    if (top_k != kTopK || experts != kExperts || hidden != kHidden || (inter != kInter && inter != kTpInter))
        return "geometry is not the DS41 routed shape";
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
        unsigned encodes = 0;     // full or striped image encodes of the prompt
        double encode_ms = 0.0;   // their device time
        double steps_ms = 0.0;    // step searches, including shared-table rebuilds
        unsigned capacity = 0;    // agreed pass window for this prompt
        unsigned cache_hits = 0;  // layers of the prompt that read resident codes with no encode
    };
    // The experts this rank holds, [first, end) of the bank of kExperts (world 1: the whole bank), and the layer count
    // (one status word per layer). Nothing is allocated here (allocate).
    Routed(std::uint32_t first, std::uint32_t end, std::uint32_t layers, unsigned inter = kInter)
        : owned_{first, end},
          inter_(inter),
          down_row_bytes_(ds41::block_bytes(ds41::WeightFormat::q2_k) *
                          ((std::size_t{inter} + ds41::super_block_elements - 1U) / ds41::super_block_elements)) {
        if (!::strix::moe_core::expert_rows::admits(owned_, kExperts) || layers == 0U ||
            (inter_ != kInter && inter_ != kTpInter))
            throw std::invalid_argument("deepseek41 prefill: W4A4 owned expert range");
        layers_.resize(layers);
        built_.assign(layers, std::uint8_t{0});
        used_.assign(layers, std::uint8_t{0});
        cache_.resize(layers);
        cache_key_.assign(layers, Prepared{});
        unsettled_.assign(layers, std::uint8_t{0});
    }
    [[nodiscard]] unsigned inter() const noexcept { return inter_; }
    [[nodiscard]] std::size_t down_row_bytes() const noexcept { return down_row_bytes_; }
    ~Routed() {
        for (auto& e : events_)
            for (auto* x : e) (void)hipEventDestroy(x);
    }
    Routed(const Routed&) = delete;
    Routed& operator=(const Routed&) = delete;
    // The mask defines the order of the private tables and of any shared tail.
    // Release a different set before sampling memory, including newly excluded layers.
    void select(std::uint64_t mask, std::uint64_t down_a8, hipStream_t st) {
        if (mask_ && (mask_ != mask || down_a8_ != down_a8)) release(st);
        mask_ = mask;
        down_a8_ = down_a8;
    }
    [[nodiscard]] wc::StepTables steps() const {
        const auto charge = [&](bool full) { return wc::allocation_charge(table_floats(full) * sizeof(float) + 256U); };
        return {static_cast<unsigned>(std::popcount(mask_)), tables_, charge(true),
                static_cast<unsigned>(std::popcount(down_a8_)), charge(false)};
    }
    // A pressure-only image in the inactive residual. A whole expert's codes
    // are 256-aligned for these dimensions. Keep the same trailing slack.
    [[nodiscard]] unsigned stripe_width(std::size_t spare) const {
        const auto bytes = csr::stream_layout(1U, kHidden, inter_, mask_ != down_a8_).bytes;
        return spare > 256U ? static_cast<unsigned>(std::min<std::size_t>((spare - 256U) / bytes, owned_.count())) : 0U;
    }
    [[nodiscard]] std::size_t missing_bytes(unsigned stripe = 0, bool keep_tail = false) const {
        const auto n = scratch_count(stripe, keep_tail);
        return (scratch_.n < n ? wc::allocation_charge(n + 256U) : 0U) +
               (status_.n == 0U ? wc::allocation_charge(layers_.size() * sizeof(unsigned) + 256U) : 0U);
    }
    // A gate/up-only image has no down codes. Include the same slack as Dev.
    [[nodiscard]] std::size_t cache_bytes(bool full = true) const {
        return wc::allocation_charge(image_count(owned_.count(), full) + 256U);
    }
    // How many of the first `want` layers of `mask` can hold resident codes when `budget` bytes may still be allocated
    // for them (layers that already hold a buffer cost nothing). Nothing is allocated.
    [[nodiscard]] unsigned cache_fit(const std::vector<std::uint8_t>& mask, unsigned want, std::size_t budget) const {
        std::vector<std::uint8_t> held(cache_.size(), std::uint8_t{0});
        for (std::size_t l = 0; l < cache_.size(); ++l) held[l] = cache_[l].n != 0U ? 1U : 0U;
        return wc::fit(mask, held, want, cache_bytes(), budget, cache_bytes(false));
    }
    // Frees every resident code buffer (an admission short of memory: the cache never declines W4A4). Waits for the
    // stream first (passes already enqueued may still read them); the step tables and the scratch
    // stay. Returns how many buffers were freed (0: none held, no wait).
    unsigned evict_cache(hipStream_t st) {
        unsigned freed = 0;
        for (const auto& codes : cache_) freed += codes.n != 0U ? 1U : 0U;
        if (freed == 0U) return 0U;
        check(hipStreamSynchronize(st), "w4a4 resident codes evict");
        for (auto& codes : cache_) codes = Dev<std::uint8_t>();
        std::fill(cache_key_.begin(), cache_key_.end(), Prepared{});
        std::fill(unsettled_.begin(), unsettled_.end(), std::uint8_t{0});
        return freed;
    }
    // After code eviction, a longer prompt can still need more Engram
    // storage. Retire a suffix of private tables, keeping at least one.
    // The new last table becomes shared and must be searched again even
    // for the layer that previously held it exclusively.
    bool trim_steps(std::uint64_t needed, hipStream_t st) {
        auto keep = tables_;
        std::uint64_t freed = 0;
        while (keep > 1U && freed < needed) freed += layers_[--keep].n * sizeof(float) + 256U;
        if (freed < needed || keep == tables_) return false;
        check(hipStreamSynchronize(st), "w4a4 release step tables");
        for (auto i = keep; i < tables_; ++i) layers_[i] = Dev<float>();
        tables_ = keep;
        for (unsigned l = 0; l < built_.size(); ++l)
            if (holds(l) && wc::step_index(mask_, down_a8_, l) >= keep - 1U) built_[l] = 0U;
        prepared_ = {};
        return true;
    }
    // The layers of `mask` whose passes read resident codes (after allocate).
    [[nodiscard]] unsigned cached_layers(const std::vector<std::uint8_t>& mask) const {
        unsigned n = 0;
        for (std::size_t l = 0; l < std::min(mask.size(), layers_.size()); ++l)
            if (mask[l] != 0U && cache_[l].n != 0U) ++n;
        return n;
    }
    // All allocations precede dispatch. Larger tables come first so the
    // shared tail can hold either projection layout when necessary.
    template<class Fits>
    void allocate(wc::Window window, Fits fits) {
        const auto tables = window.tables, stripe = window.stripe;
        const auto plan = steps();
        if (!tables || tables < tables_ || tables > plan.selected || !window.rows || stripe > owned_.count() ||
            (window.keep_tail && (!stripe || stripe == owned_.count())))
            throw std::logic_error("deepseek41 prefill: invalid W4A4 allocation plan");
        if (stripe != stripe_ || window.keep_tail != keep_tail_) {
            // Gate/up steps precede down steps within each image, so changing
            // the expert grouping invalidates the stored layout.
            std::fill(built_.begin(), built_.end(), std::uint8_t{0});
            prepared_ = {};
            stripe_ = stripe;
            keep_tail_ = window.keep_tail;
        }
        const auto n = scratch_count(stripe, keep_tail_);
        if (scratch_.n < n) scratch_ = Dev<std::uint8_t>(n);
        if (status_.n == 0U) {
            if (!fits(missing_bytes(stripe, keep_tail_))) throw std::runtime_error("memory changed before W4A4 status");
            status_ = Dev<unsigned>(layers_.size());
            check(hipMemset(status_.p, 0, layers_.size() * 4U), "w4a4 status init");
        }
        for (auto i = tables_; i < tables; ++i) {
            if (!fits(plan.cost(i))) throw std::runtime_error("memory changed during W4A4 step allocation");
            layers_[i] = Dev<float>(table_floats(plan.full(i)));
        }
        tables_ = tables;
        window_ = window.rows;
    }
    // select() removes other masks. Keep exactly the agreed prefix of
    // this mask and never cache codes whose step table will be overwritten.
    template<class Fits>
    void place_cache(const std::vector<std::uint8_t>& mask, unsigned count, hipStream_t st, Fits fits) {
        if (stripe_ || tables_ != steps().selected) count = 0U;
        bool waited = false;
        for (std::size_t l = 0; l < cache_.size(); ++l) {
            if (l < mask.size() && mask[l] && count) {
                if (!cache_[l].n) {
                    // A code image is a whole expert bank. Recheck both
                    // counters between images even after the capacity vote.
                    const bool full = mask[l] == wc::kRouteFull;
                    if (!fits(cache_bytes(full))) {
                        count = 0U;
                        continue;
                    }
                    try {
                        cache_[l] = Dev<std::uint8_t>(image_count(owned_.count(), full));
                    } catch (const std::runtime_error&) {
                        clear_allocation_error();
                        count = 0U;  // remaining layers use the shared code scratch
                        continue;
                    }
                }
                --count;
            } else if (cache_[l].n) {
                if (!waited) check(hipStreamSynchronize(st), "w4a4 resident codes");
                waited = true;
                cache_[l] = Dev<std::uint8_t>();
                cache_key_[l] = {};
                unsettled_[l] = 0U;
            }
        }
    }
    // Frees the W4A4 allocations of a declined admission. keep_steps = false (memory short: a memory decline or a failed
    // allocation, ds41::w4a4_cache::memory_short): everything; the next admission starts from nothing and searches the
    // step tables again (the same bits). keep_steps = true (any other decline, e.g. a prompt whose layers stay below the
    // row threshold): the step tables (and their built flags) stay, the codes, scratch, plan and workspace go. Waits for
    // the stream first.
    // The kept tables keep their mask, count and expert grouping (mask_, tables_, stripe_, keep_tail_): the physical index
    // and the step offsets within a table depend on them, and select() / allocate() drop the built flags when they change.
    void release(hipStream_t st, bool keep_steps = false) {
        check(hipStreamSynchronize(st), "w4a4 release");
        if (!keep_steps) {
            for (auto& t : layers_) t = Dev<float>();
            std::fill(built_.begin(), built_.end(), std::uint8_t{0});
            mask_ = down_a8_ = 0;
            tables_ = stripe_ = 0;
            keep_tail_ = false;
        }
        for (auto& codes : cache_) codes = Dev<std::uint8_t>();
        std::fill(cache_key_.begin(), cache_key_.end(), Prepared{});
        std::fill(unsettled_.begin(), unsettled_.end(), std::uint8_t{0});
        scratch_ = Dev<std::uint8_t>();
        status_ = Dev<unsigned>();
        std::fill(used_.begin(), used_.end(), std::uint8_t{0});
        prepared_ = {};
        window_ = 0;
    }
    // STRIX_DS41_W4A4_STEPS_AT_LOAD: the step tables of the layers of `mask` (Impl::prebuild_w4a4_steps, after check_w4a4
    // selected the mask and counted every private table), searched now with the call and inputs of run's first-use search
    // (the held experts' resident tensors, tensor(layer, "gate" / "up" / "down"); the full-image layout, no expert stripe;
    // each layer's projection set; the run's weight rules): the same bytes, and the layer's first pass finds built_ set.
    // Every selected layer gets its private physical table (step_index), allocated only while fits(bytes) holds. A layer
    // that already holds its table is skipped. Waits for the stream once and prints the layer count, the bytes and the
    // device time. Throws on a failed allocation (the caller releases).
    template <class Tensor, class Fits>
    void prebuild(const std::vector<std::uint8_t>& mask, const Tensor& tensor, Fits fits, hipStream_t st) {
        if (wc::layer_bits(mask) != mask_ || wc::down_a8_bits(mask) != down_a8_)
            throw std::logic_error("deepseek41 prefill: W4A4 step tables at load before select");
        const auto plan = steps();
        if (stripe_ || keep_tail_) {  // another expert grouping: its stored steps are another layout
            std::fill(built_.begin(), built_.end(), std::uint8_t{0});
            prepared_ = {};
            stripe_ = 0;
            keep_tail_ = false;
        }
        if (tables_ != 0U && tables_ < plan.selected) {  // a shared last table becomes private: search it again
            for (unsigned l = 0; l < built_.size(); ++l)
                if (holds(l) && wc::step_index(mask_, down_a8_, l) >= tables_ - 1U) built_[l] = 0U;
        }
        for (auto i = tables_; i < plan.selected; ++i) {
            if (!fits(plan.cost(i))) throw std::runtime_error("memory changed during W4A4 step tables at load");
            layers_[i] = Dev<float>(table_floats(plan.full(i)));
            tables_ = i + 1U;
        }
        std::array<hipEvent_t, 2> e{};
        for (auto& x : e) check(hipEventCreate(&x), "w4a4 step tables at load");
        check(hipEventRecord(e[0], st), "w4a4 step tables at load");
        unsigned built = 0;
        double bytes = 0.0;
        for (std::size_t l = 0; l < std::min(mask.size(), layers_.size()); ++l) {
            if (mask[l] == 0U || built_[l] != 0U) continue;
            const auto layer = static_cast<std::uint32_t>(l);
            const bool full = mask[l] == wc::kRouteFull;
            const csr::hip::StoredExperts w = stored(tensor(layer, "gate"), tensor(layer, "up"), tensor(layer, "down"));
            check(csr::hip::enqueue_stream_gguf_steps(w, owned_.count(), kHidden, inter_, full, weight_rule(::strix::lowprec::a4::Projection::gate_up),
                                                      weight_rule(::strix::lowprec::a4::Projection::down),
                                                      layers_[wc::step_index(mask_, down_a8_, layer)].p, st),
                  "w4a4 step table at load");
            built_[l] = 1U;
            ++built;
            bytes += static_cast<double>(table_floats(full) * 4U);
        }
        check(hipEventRecord(e[1], st), "w4a4 step tables at load");
        check(hipStreamSynchronize(st), "w4a4 step tables at load");
        float ms = 0.0F;
        if (hipEventElapsedTime(&ms, e[0], e[1]) != hipSuccess) ms = 0.0F;
        for (auto* x : e) (void)hipEventDestroy(x);
        std::fprintf(stderr, "ds41 prefill: W4A4 step tables of %u layer(s) built at load (experts [%u, %u), up to %.0f MiB each, %.2f GiB, %.1f ms)\n",
                     built, owned_.first, owned_.end, static_cast<double>(table_floats(true) * 4U) / 1048576.0, bytes / 1073741824.0,
                     static_cast<double>(ms));
    }
    [[nodiscard]] unsigned window() const noexcept { return window_; }
    [[nodiscard]] bool holds(std::uint32_t layer) const noexcept {
        return tables_ && layer < layers_.size() && (mask_ & (std::uint64_t{1} << layer));
    }

    // Dispatch the owned experts over bounded row slices. The first pass
    // searches missing steps. Each later piece reuses the full image or
    // the last stripe. Resident hits skip encoding across prompts.
    // In the gate/up form only these two projections have codes and steps.
    // Commit every packed SwiGLU row before the caller runs A8 down.
    void run(std::uint32_t layer, const std::uint8_t* gate, const std::uint8_t* up, const std::uint8_t* down, const std::uint32_t* ids,
             unsigned rows, const std::int8_t* codes, const float* deltas, float limit, ds41::PrefillMoe& moe, hipStream_t st, std::span<float> spare = {}, bool full = true) {
        if (rows == 0U) return;
        if (window_ == 0U || !holds(layer)) throw std::logic_error("deepseek41 prefill: W4A4 pass before allocate");
        if (rows > moe.chunk_rows() || moe.slot_workspace_bytes() < pass_bytes(window_, inter_))
            throw std::logic_error("deepseek41 prefill: W4A4 pass exceeds shared MoE storage");
        mc_ = window_;
        if (full != ((down_a8_ & (std::uint64_t{1} << layer)) == 0U))
            throw std::logic_error("deepseek41 prefill: W4A4 projection differs from admitted layout");
        const Prepared key{layer, gate, up, down, full};
        const auto index = std::min(wc::step_index(mask_, down_a8_, layer), tables_ - 1U);
        const std::size_t unit = full ? kHidden : inter_;  // A8 down consumes packed SwiGLU rows
        const bool resident = cache_[layer].n != 0U;
        auto* const plan = reinterpret_cast<unsigned*>(moe.slot_workspace());
        auto* const workspace = moe.slot_workspace() + Sizes::plan(window_);
        auto* const slots = moe.raw_slots();
        if (stripe_ && (resident || stripe_width(spare.size_bytes()) < stripe_))
            throw std::logic_error("deepseek41 prefill: W4A4 expert stripe exceeds inactive stream");
        auto* const image_codes = stripe_ ? reinterpret_cast<std::uint8_t*>(spare.data())
                                          : (resident ? cache_[layer].p : scratch_.p);
        const auto width = stripe_ ? stripe_ : owned_.count();
        const auto stripes = keep_tail_ ? 2U : (owned_.count() + width - 1U) / width;
        const bool hit = resident ? cache_key_[layer] == key : prepared_ == key && last_image_ == image_codes;
        const bool search = !hit && !built_[layer];
        if (!used_[layer]) {
            check(hipMemsetAsync(status_.p + layer, 0, 4U, st), "w4a4 status clear");
            used_[layer] = 1U;
            if (resident && hit) ++hits_;
        }
        if (resident && !hit) cache_key_[layer] = {};
        // An owned pass touches only the raw slots for its expert range. Cover
        // the bank once before the ordinary half sum. With a dedicated tail
        // both parts survive every piece of the layer. With just one image
        // visit 0, N-1, ..., 1 then 1, ..., N-1, 0 so a short tail stays in
        // the middle and the next piece can reuse a full-width range.
        const bool reverse = !hit || last_stripe_ == 0U;
        for (unsigned i = 0; i < stripes; ++i) {
            const auto part = keep_tail_ ? i : (reverse ? stripes - i : 1U + i) % stripes;
            const auto first = part * width;
            const bool tail = keep_tail_ && part == 1U;
            const auto count = tail ? owned_.count() - first : std::min(width, owned_.count() - first);
            const routed::Owned owned{owned_.first + first, owned_.first + first + count};
            auto* steps = layers_[index].p + csr::step_table_floats(first, kHidden, inter_, full);
            auto* bytes = tail ? scratch_.p : image_codes;
            if (!hit || (!keep_tail_ && i != 0U)) encode(key, first, count, steps, bytes, search, st);
            const auto image = csr::stream_image(bytes, steps, count, kHidden, inter_, full);
            // A retained A8 slot buffer can be wider than this admission.
            for (std::size_t row = 0; row < rows; row += window_) {
                const auto n = std::min(window_, rows - static_cast<unsigned>(row));
                const routed::Buffers b{plan, workspace, slots + row * kTopK * unit, status_.p + layer};
                const routed::A8Rows input{codes + row * kHidden, deltas + row * (kHidden / 32U), kHidden};
                if (full)
                    check(routed::enqueue_owned<kExperts, kTopK>(ids + row * kTopK, n, window_, owned, input, Act{limit}, image, b, st),
                          "w4a4 owned routed pass");
                else
                    check(routed::enqueue_owned_gate_up<kExperts, kTopK>(ids + row * kTopK, n, window_, owned, input, Act{limit}, image, b, st),
                          "w4a4 owned gate/up pass");
            }
            if (!resident) last_stripe_ = part;
        }
        if (search) {
            built_[layer] = index + 1U < tables_ || tables_ == steps().selected ? 1U : 0U;
            ++built_now_;
        }
        if (!resident) {
            prepared_ = key;
            last_image_ = image_codes;
        } else if (!hit) {
            cache_key_[layer] = key;
            unsettled_[layer] = 1U;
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
            std::fprintf(stderr, "ds41 prefill: W4A4 step tables of %u layer(s) searched on the device (experts [%u, %u), up to %.1f MiB each)\n",
                         built_now_, owned_.first, owned_.end, static_cast<double>(table_floats(mask_ != down_a8_) * 4U) / 1048576.0);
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
    [[nodiscard]] std::size_t table_floats(bool full) const {
        return csr::step_table_floats(owned_.count(), kHidden, inter_, full);
    }
    [[nodiscard]] std::size_t image_count(unsigned experts, bool full) const {
        return csr::stream_layout(experts, kHidden, inter_, full).bytes + 256U;
    }
    [[nodiscard]] std::size_t scratch_count(unsigned stripe, bool keep_tail) const {
        if (stripe && !keep_tail) return 0U;
        return image_count(owned_.count() - stripe, mask_ != down_a8_);
    }
    static_assert(::strix::ds41::w4a4_cache::step_table_bytes(1U, kHidden, kInter) == csr::step_table_floats(1U, kHidden, kInter, true) * 4U,
                  "the admission's step-table bytes are the table's");
    static_assert(::strix::ds41::w4a4_cache::step_table_bytes(1U, kHidden, kTpInter) == csr::step_table_floats(1U, kHidden, kTpInter, true) * 4U,
                  "the expert-TP admission's step-table bytes are the table's");
    static_assert(ds41::block_bytes(ds41::WeightFormat::q2_k) * ((kTpInter + ds41::super_block_elements - 1U) / ds41::super_block_elements) == 420U,
                  "expert-TP dup down row stride is 5 Q2_K blocks (420 B)");
    csr::hip::StoredExperts stored(const std::uint8_t* gate, const std::uint8_t* up, const std::uint8_t* down) const {
        const std::size_t gate_row = ds41::block_bytes(ds41::WeightFormat::iq2_xxs) * (kHidden / ds41::super_block_elements);
        const std::size_t down_row = down_row_bytes_;
        csr::hip::StoredExperts w{};
        w.gate = {gate, std::size_t{inter_} * gate_row, gate_row};
        w.up = {up, std::size_t{inter_} * gate_row, gate_row};
        w.down = {down, std::size_t{kHidden} * down_row, down_row};
        w.gate_up_type = ::strix::hip_ggml::type_iq2_xxs;
        w.down_type = ::strix::hip_ggml::type_q2_k;
        return w;
    }
    // Weights start at local expert zero on both ranks. A stripe has its
    // own gate/up then down steps in a disjoint slice of the layer table.
    void encode(const Prepared& key, unsigned first, unsigned count, float* steps, std::uint8_t* codes,
                bool search, hipStream_t st) {
        auto w = stored(key.gate, key.up, key.down);
        w.gate.base += first * w.gate.expert_bytes;
        w.up.base += first * w.up.expert_bytes;
        w.down.base += first * w.down.expert_bytes;
        if (timed_ == events_.size()) {
            std::array<hipEvent_t, 3> e{};
            for (auto& x : e) check(hipEventCreate(&x), "w4a4 timing event");
            events_.push_back(e);
        }
        const auto& ev = events_[timed_++];
        check(hipEventRecord(ev[0], st), "w4a4 timing");
        if (search)
            check(csr::hip::enqueue_stream_gguf_steps(w, count, kHidden, inter_, key.full, weight_rule(::strix::lowprec::a4::Projection::gate_up),
                                                      weight_rule(::strix::lowprec::a4::Projection::down), steps, st),
                  "w4a4 step table");
        check(hipEventRecord(ev[1], st), "w4a4 timing");
        check(csr::hip::enqueue_stream_gguf(w, count, kHidden, inter_, key.full, steps, codes, st,
                                            weight_rule(::strix::lowprec::a4::Projection::gate_up),
                                            weight_rule(::strix::lowprec::a4::Projection::down)),
              "w4a4 stream codes");
        check(hipEventRecord(ev[2], st), "w4a4 timing");
    }
    unsigned stripe_ = 0, last_stripe_ = 0;
    bool keep_tail_ = false;
    const std::uint8_t* last_image_ = nullptr;
    routed::Owned owned_;
    unsigned inter_ = kInter;
    std::size_t down_row_bytes_ = 0U;
    std::vector<Dev<float>> layers_;
    Dev<std::uint8_t> scratch_;
    Dev<unsigned> status_;
    std::uint64_t mask_ = 0, down_a8_ = 0;
    std::vector<std::uint8_t> built_, used_;
    Prepared prepared_{};
    // Resident codes: per layer its buffer (empty: none), the key its bytes were encoded from (default: not encoded),
    // and whether that key was encoded by a prompt that has not settled yet.
    std::vector<Dev<std::uint8_t>> cache_;
    std::vector<Prepared> cache_key_;
    std::vector<std::uint8_t> unsettled_;
    unsigned hits_ = 0;
    std::vector<std::array<hipEvent_t, 3>> events_;  // per encode of a prompt: before the search, before the encode, after
    unsigned tables_ = 0, window_ = 0, built_now_ = 0, timed_ = 0, mc_ = 0;
};

}  // namespace w4a4
