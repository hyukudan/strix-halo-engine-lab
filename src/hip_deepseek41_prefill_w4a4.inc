// DS41 prefill routed experts on the shared integer W4A4 body (STRIX_MOE_EXPERT_GEMM=w4a4; FAST / TURBO only, default off).
// Included inside strix::deepseek41 (anonymous namespace) by hip_deepseek41_prefill.hip. The body, the planner, the streamed GGUF
// encoder and the routed entry are shared (moe_core/routed_iu4a4.hpp, moe_core/grouped_iu4a4_csr.hpp); this file only binds
// DS41's storage (IQ2_XXS gate / up, Q2_K down: hip_ggml block_element), its clamped SwiGLU and its A8 rows. The resident
// step table of a layer is searched on the device from the stored experts (grouped_iu4a4_csr::hip::enqueue_stream_gguf_steps
// under the policy's weight rule per projection: bitwise the host build_matrix steps of the same decoded values; no host
// copy of the experts, no wait). The routed pass writes the raw slot rows into PrefillMoe's own raw buffer (same layout as
// its down products); the existing combine (shared expert + low / high halves, route weights, order) then runs unchanged.
// Memory: the tables of the A4 layers, the layer scratch and the passes' plan / workspace are allocated at admission
// (allocate), after missing_bytes is checked against the device's free memory. A layer with no rows on this rank builds
// and encodes nothing.
// Two ranks (expert parallel, not expert TP): each rank holds experts [first, end) of the bank (192 of 384); its step table,
// codes and passes cover those experts only (routed_iu4a4::enqueue_owned), and its slot rows feed PrefillMoe::half_from_slots,
// the half sum of that rank's half in the half-sum order, so y = (shared + low) + high keeps its canonical form.
// The codes of a layer are encoded once per layer (prepare, on its first pass) and serve every pass of that layer (the
// peer and own pieces, the joint chunks, or the world-1 chunks): the encoder is a pure function of the stored experts and
// the resident steps, so the bits are those of an encode before each pass. The status words (one per layer) are read once,
// after the prompt (settle).

namespace w4a4 {

namespace csr = ::strix::moe_core::grouped_iu4a4_csr;
namespace routed = ::strix::moe_core::routed_iu4a4;

inline constexpr unsigned kExperts = 384U, kTopK = 6U, kHidden = 5120U, kInter = 2304U;
inline constexpr auto kPolicy = STRIX_A4_POLICY(::strix::model_data::deepseek_v4_1_flash::moe);

// The model's own switches (policy per layer: both projections at A4, no calibrated smoothing; this binding has no fold).
[[nodiscard]] constexpr bool policy_layer(std::uint32_t layer) noexcept {
    namespace a4 = ::strix::lowprec::a4;
    return kPolicy.act_class(layer, a4::Projection::gate_up) == a4::ActClass::a4 &&
           kPolicy.act_class(layer, a4::Projection::down) == a4::ActClass::a4 && kPolicy.gate_up.smooth == a4::Smooth::off &&
           kPolicy.down.smooth == a4::Smooth::off && kPolicy.gate_up.rotation == 128U && kPolicy.down.rotation == 128U &&
           kPolicy.gate_up.group == 32U && kPolicy.down.group == 32U;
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
// Per layer: nullptr = this layer runs on the shared body; "" = the policy keeps it at A8 (not a decline); else the reason.
[[nodiscard]] inline const char* layer_reason(std::uint32_t layer, std::uint32_t top_k, std::uint32_t experts, std::uint32_t hidden,
                                              std::uint32_t inter) {
    if (top_k != kTopK || experts != kExperts || hidden != kHidden || inter != kInter) return "geometry is not the DS41 routed shape";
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
    // The experts this rank holds, [first, end) of the bank of kExperts (world 1: the whole bank), and the layer count
    // (one status word per layer). Nothing is allocated here (allocate).
    Routed(std::uint32_t first, std::uint32_t end, std::uint32_t layers) : owned_{first, end} {
        if (!::strix::moe_core::expert_rows::admits(owned_, kExperts) || layers == 0U)
            throw std::invalid_argument("deepseek41 prefill: W4A4 owned expert range");
        layers_.resize(layers);
        built_.assign(layers, std::uint8_t{0});
        used_.assign(layers, std::uint8_t{0});
    }
    // Device bytes allocate(run_layers, capacity) still needs: the step tables of the policy's A4 layers among the first
    // `run_layers`, the layer scratch of the codes, the status words, and the plan / workspace of passes of up to
    // `capacity` rows.
    [[nodiscard]] std::size_t missing_bytes(std::uint32_t run_layers, unsigned capacity) const {
        constexpr std::size_t slack = 256U;  // Dev's tail slack per allocation
        std::size_t bytes = 0;
        for (std::size_t l = 0; l < std::min<std::size_t>(run_layers, layers_.size()); ++l)
            if (policy_layer(static_cast<std::uint32_t>(l)) && layers_[l].n == 0U) bytes += table_floats() * 4U + slack;
        if (scratch_.n == 0U) bytes += scratch_bytes() + 256U + slack;
        if (status_.n == 0U) bytes += layers_.size() * 4U + slack;
        if (capacity > capacity_) {
            using S = routed::Sizes<kExperts, kTopK>;
            bytes += S::plan(capacity) + S::workspace(capacity, kHidden, kInter) + 2U * slack;
        }
        return bytes;
    }
    // Allocates what missing_bytes counts (throws on a failed allocation; what was allocated stays allocated).
    void allocate(std::uint32_t run_layers, unsigned capacity, hipStream_t st) {
        if (scratch_.n == 0U) scratch_ = Dev<std::uint8_t>(scratch_bytes() + 256U);
        if (status_.n == 0U) {
            status_ = Dev<unsigned>(layers_.size());
            check(hipMemset(status_.p, 0, layers_.size() * 4U), "w4a4 status init");
        }
        for (std::size_t l = 0; l < std::min<std::size_t>(run_layers, layers_.size()); ++l)
            if (policy_layer(static_cast<std::uint32_t>(l)) && layers_[l].n == 0U) layers_[l] = Dev<float>(table_floats());
        reserve(capacity, st);
    }

    // One routed pass over `rows` <= capacity rows of this layer into `slots` (raw slot rows [row * K + slot][hidden]; two
    // ranks: the slots of held experts only). The layer's step table is searched on its first pass (once per process) and
    // its codes are encoded before the layer's first pass of the prompt (prepare); a later pass of the layer reuses them,
    // and if another layer (or other expert tensors) was prepared since, this layer's codes are encoded again first (the
    // same bytes). A layer with no rows on this rank never gets past the first line: no table, no encode.
    void run(std::uint32_t layer, const std::uint8_t* gate, const std::uint8_t* up, const std::uint8_t* down, const std::uint32_t* ids,
             unsigned rows, unsigned capacity, const std::int8_t* codes, const float* deltas, float limit, float* slots, hipStream_t st) {
        if (rows == 0U) return;
        reserve(capacity, st);
        if (!(prepared_ == Prepared{layer, gate, up, down})) prepare(layer, gate, up, down, st);
        const csr::Image image = csr::stream_image(scratch_.p, layers_[layer].p, owned_.count(), kHidden, kInter, true);
        const routed::Buffers b{plan_.p, workspace_.p, slots, status_.p + layer};
        const routed::A8Rows input{codes, deltas, kHidden};
        if (owned_.whole(kExperts))
            check(routed::enqueue<kExperts, kTopK>(ids, rows, capacity, input, Act{limit}, image, b, st), "w4a4 routed pass");
        else
            check(routed::enqueue_owned<kExperts, kTopK>(ids, rows, capacity, owned_, input, Act{limit}, image, b, st),
                  "w4a4 owned routed pass");
    }
    // A new prompt: settle reads the status words of the layers this prompt prepares.
    void begin_prompt() noexcept {
        std::fill(used_.begin(), used_.end(), std::uint8_t{0});
        prepared_ = {};
        built_now_ = 0;
    }
    // After the prompt's work, before the run's state is published: a failed plan left slot rows unwritten (refuse), a
    // non-finite row is reported. One read of the status words for the whole prompt (no wait per layer).
    void settle(hipStream_t st) {
        if (built_now_ != 0U)
            std::fprintf(stderr, "ds41 prefill: W4A4 step tables of %u layer(s) searched on the device (experts [%u, %u), %.0f MiB each)\n",
                         built_now_, owned_.first, owned_.end, static_cast<double>(table_floats() * 4U) / 1048576.0);
        built_now_ = 0;
        if (std::find(used_.begin(), used_.end(), std::uint8_t{1}) == used_.end()) return;
        std::vector<unsigned> words(used_.size(), 0U);
        check(hipMemcpyAsync(words.data(), status_.p, words.size() * 4U, hipMemcpyDeviceToHost, st), "w4a4 status read");
        check(hipStreamSynchronize(st), "w4a4 status wait");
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
    }

private:
    struct Prepared {
        std::uint32_t layer = 0xFFFFFFFFU;
        const std::uint8_t* gate = nullptr;
        const std::uint8_t* up = nullptr;
        const std::uint8_t* down = nullptr;
        bool operator==(const Prepared&) const = default;
    };
    [[nodiscard]] std::size_t table_floats() const { return csr::step_table_floats(owned_.count(), kHidden, kInter, true); }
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
    // scratch; clears the layer's status word. Every pass of the layer reads these codes.
    void prepare(std::uint32_t layer, const std::uint8_t* gate, const std::uint8_t* up, const std::uint8_t* down, hipStream_t st) {
        if (layer >= layers_.size() || scratch_.n == 0U || status_.n == 0U)
            throw std::logic_error("deepseek41 prefill: W4A4 pass before allocate");
        const csr::hip::StoredExperts w = stored(gate, up, down);
        if (built_[layer] == 0U) {
            if (layers_[layer].n == 0U) layers_[layer] = Dev<float>(table_floats());  // a layer allocate did not count
            check(csr::hip::enqueue_stream_gguf_steps(w, owned_.count(), kHidden, kInter, true, csr::weight_rule(kPolicy.gate_up.weight),
                                                      csr::weight_rule(kPolicy.down.weight), layers_[layer].p, st),
                  "w4a4 step table");
            built_[layer] = 1U;
            ++built_now_;
        }
        check(hipMemsetAsync(status_.p + layer, 0, 4U, st), "w4a4 status clear");
        check(csr::hip::enqueue_stream_gguf(w, owned_.count(), kHidden, kInter, true, layers_[layer].p, scratch_.p, st), "w4a4 stream codes");
        prepared_ = {layer, gate, up, down};
        used_[layer] = 1U;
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
    unsigned capacity_ = 0, built_now_ = 0;
};

}  // namespace w4a4
