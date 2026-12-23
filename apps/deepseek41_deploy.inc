// Included in the serve app's anonymous namespace, after its options and host sizing helpers.
// Needs strix/deploy/binding.hpp and strix/serve/deployment.hpp included before this file (outside any namespace).
// No device allocation or weight loading is permitted in this provider.
class Ds41FootprintProvider final : public strix::deploy::FootprintProvider {
public:
    explicit Ds41FootprintProvider(const Args& a) : a_(a) {}
    std::string model() const override { return a_.model_id; }
    // --transport single (world 1): one node holds every expert; otherwise the pair's tensor-parallel split
    std::vector<std::string> topologies() const override { return {a_.single() ? "single" : "tp2"}; }
    std::vector<strix::deploy::Format> formats(const std::string&) const override { return {{"native", "native"}}; }
    std::uint32_t max_slots() const override { return max_serve_slots(a_); }
    BatchForward::Footprint native_footprint(std::uint32_t context, std::uint32_t slots, std::uint32_t rank,
                                             std::uint32_t world = 2) const {
        Args selected = a_;
        selected.context = context; selected.slots = slots;
        auto options = forward_options(selected, nullptr, rank);
        options.world = world;
        if (world == 1) options.tp_attention = false;
        return BatchForward::footprint(a_.model, options);
    }
    strix::deploy::Footprint footprint(const strix::deploy::Spec& spec, const strix::deploy::Candidate& c,
                                     std::uint32_t rank) const override {
        require_admissible(spec);
        return footprint_for(c.context, c.slots, rank, c.topology == "single" ? 1U : 2U);
    }
    // The manifest's refusals (profile pin, routes without a header-only census): every mode the pair selector sizes
    // passes them too, so inspection and execution refuse the same manifests.
    void require_admissible(const strix::deploy::Spec& spec) const {
        const auto profile = strix::profile::name(strix::deepseek41::pair_defaults::profile_resolution().profile);
        if (spec.profile != "auto" && spec.profile != profile)
            throw std::invalid_argument("profile pin differs from active --profile; select it explicitly at launch");
        // These routes need header-only sizing before they can be admitted by deployment.
        // Existing launches without --deploy retain their established runtime admission.
        if (!a_.dspark.empty()) throw std::invalid_argument("DSpark: header-only peak footprint not implemented");
        if (!a_.hetero_listen.empty()) throw std::invalid_argument("heterogeneous stage: footprint not implemented");
        if (a_.prefix_cache_mb || a_.session_ram_bytes)
            throw std::invalid_argument("prefix/session cache: peak footprint not implemented; use --cache-profile off and no session RAM");
    }
    strix::deploy::Footprint footprint_for(std::uint32_t context, std::uint32_t slots, std::uint32_t rank,
                                           std::uint32_t world) const {
        if (world == 1) rank = 0;
        // These modes need a complete header-only census before startup admission.
        if (!a_.dspark.empty() || !a_.hetero_listen.empty() || a_.prefix_cache_mb || a_.session_ram_bytes)
            throw std::invalid_argument("pair mode: drafter, heterogeneous stage and cache peaks require an admitted footprint");
        const auto f = native_footprint(context, slots, rank, world);
        if (f.trellis) throw std::invalid_argument("trellis: pre-load library workspace sizing unavailable");
        strix::deploy::Footprint out;
        out.weights = strix::deploy::checked_add(f.weights, f.hybrid);
        // BatchForward's state includes KV rings/carries. Charge the complete state to
        // KV first (never a linear extrapolation across compressed-cache boundaries).
        out.kv_total = strix::deploy::checked_add(strix::deploy::checked_mul(f.state_per_slot, slots), f.pool);
        out.workspace = f.workspace;
        if (a_.device_prefill) {
            namespace sc = strix::deepseek41::sched;
            if (!sc::auto_wide_pieces([](const char* key) {
                    const char* value = strix::envcfg::lookup_unrecorded(key); return value ? std::string(value) : std::string();
                })) throw std::invalid_argument("prefill workspace estimate unqualified for these prefill options; use --prefill-path rows");
            strix::deepseek41::PrefillOptions po;
            po.layers = a_.layers; po.max_positions = context; po.rank = rank; po.world = world;
            po.engram_direct_io = a_.engram_direct;
            po.expert_tp = world == 2 && strix::ds41::expert_tp::enabled_from_env();
            po.max_rows = a_.prefill_rows_auto ? std::min(sc::kAutoPrefillRows[0], context) : std::min(a_.prefill_rows, context);
            if (po.max_rows > sc::kAutoPrefillRows[0]) throw std::invalid_argument("prefill rows exceed measured workspace estimate range");
            if (a_.vision_peak) out.extra.emplace_back("vision", a_.vision_peak(rank, po.max_rows));
            po.row_split = world == 2;  // world 1: every row's residual streams on this rank
            const auto scratch = sc::prefill_piece_bytes(po.max_rows, context, po.row_split);
            out.workspace = strix::deploy::checked_add(out.workspace, scratch);
            // The live serve passes BatchForward::file_form_weights() as shared_weights: the
            // prefill reads those in place and loads only the rest (the same rule, host-side).
            Args selected = a_;
            selected.context = context; selected.slots = slots;
            auto options = forward_options(selected, nullptr, rank);
            options.world = world;
            if (world == 1) options.tp_attention = false;
            std::set<std::string> trellis_replaced;  // STRIX_DS41_TRELLIS_PREFILL=1: no Q8_0 copy, nothing for the prefill to load
            for (const auto& [name, bytes] : BatchForward::file_form_weight_sizes(a_.model, options, &po.hybrid_layers, &po.hybrid_overlay,
                                                                                  &trellis_replaced))
                po.shared_weights.emplace(name, strix::weight::BorrowedShard{nullptr, bytes,
                    strix::ds41::expert_tp::shard_layout(name, world, rank, po.expert_tp, false)});
            if (!trellis_replaced.empty()) {
                auto statement = std::make_shared<strix::ds41::PrefillTrellis>();
                statement->replaced = std::move(trellis_replaced);
                po.trellis = std::move(statement);
            }
            std::uint64_t hybrid_scratch = 0;
            const auto weights = strix::deepseek41::DevicePrefill::owned_weight_bytes(a_.model, po, &hybrid_scratch);
            out.extra.emplace_back("prefill_own_weights", strix::deploy::checked_add(weights, hybrid_scratch));
        }
        return out;
    }
private:
    const Args& a_;
};

// plan: the resolved deployment plan when --deploy is given (a refused plan refuses every mode).
// Replica executor: the split program with both ranks in one process on the node (run_in_process_pair), so a node
// is charged both ranks' owners and a replica answers with the split pair's tokens.
strix::pair::ModeDecision deepseek_pair_mode(const Args& a, std::span<const strix::deploy::DeviceFacts> devices,
                                             const strix::deploy::Plan* plan = nullptr) {
    if (plan && plan->refused) return strix::pair::plan_refused_mode(*a.pair_mode, *plan);
    const Ds41FootprintProvider provider(a);
    if (a.deploy_spec) {
        try {
            provider.require_admissible(*a.deploy_spec);
        } catch (const std::exception& e) {
            return strix::pair::refused_mode(*a.pair_mode, a.context, a.slots, std::string("deployment manifest refused: ") + e.what());
        }
    }
    const strix::pair::ModeInventory inventory{
        [&](unsigned) {
            return strix::pair::co_resident_footprint(provider.footprint_for(a.context, a.slots, 0, 2),
                                                      provider.footprint_for(a.context, a.slots, 1, 2), a.context, a.slots);
        },
        [&](unsigned rank) { return provider.footprint_for(a.context, a.slots, rank, 2); },
        true, a.tp ? "ep2-tp" : "ep2", false};
    const auto margin = strix::pair::mode_margin(a.deploy_spec ? *a.deploy_spec : strix::deploy::Spec{});
    return strix::pair::resolve_mode(*a.pair_mode, devices, a.context, a.slots, margin, inventory);
}

std::string deployment_link(const std::string& transport) {
    // Never put TCP addresses or ports into a public plan.
    if (transport.starts_with("tcp-")) return "tcp";
    return transport;
}
void prepare_deployment(Args& a) {
    if (a.transport == "emulate") throw std::invalid_argument("deployment: emulated ranks do not provide two measured nodes");
    auto spec = strix::deploy::load_spec(a.deploy);
    if (!strix::deploy::pinned(spec, "context")) spec.context = a.context;
    if (!strix::deploy::pinned(spec, "slots")) spec.slots = a.slots;
    if (!spec.nodes) spec.nodes = a.single() ? 1U : 2U;
    if (a.single() && spec.nodes != 1U) throw std::invalid_argument("deployment: --transport single is one node");
    if (spec.link == "auto") spec.link = deployment_link(a.transport);
    else if (spec.link != deployment_link(a.transport))
        throw std::invalid_argument("deployment link pin differs from --transport");
    if (spec.model.empty()) spec.model = a.model_id;
    a.context = spec.context; a.slots = spec.slots;
    a.deploy_spec = std::make_shared<const strix::deploy::Spec>(std::move(spec));
}

void resolve_live_deployment(Args& a, std::uint32_t rank, strix::dist::Transport* transport) {
    // Host transport exchange before Communicator/BatchForward construction. Both ranks
    // resolve the same rank-ordered, freshly measured inventory, including mixed memory sizes.
    // world 1 (--transport single): this node's measured facts alone, topology "single".
    auto plan = a.single() || transport == nullptr
        ? strix::deploy::resolve(*a.deploy_spec, {strix::deploy::probe_device()}, Ds41FootprintProvider(a))
        : strix::deploy::resolve_pair(*a.deploy_spec, Ds41FootprintProvider(a), rank, strix::deploy::probe_device(),
                                      [&](auto out, auto in) { transport->exchange(out, in); });
    strix::deploy::require_plan(plan);
    const auto id = plan.hash();
    a.context = plan.chosen.context; a.slots = plan.chosen.slots;
    a.deployment_plan = std::make_shared<const strix::deploy::Plan>(std::move(plan));
    std::fprintf(stderr, "deploy: id=%s topology=%s context=%u slots=%u\n", id.c_str(), a.single() ? "single" : "tp2", a.context, a.slots);
}

// The worker status a replica router admits on, one binding for every serve route (legacy lead/follow and the shared
// cohort): the agreed --deploy plan, the execution identity and the capacity. Equal launches publish equal identities
// whichever route serves, so a strict --pair router admits the default (cohort) worker as it admits the legacy one.
// capacity runs on HTTP threads and must be thread-safe.
void bind_worker_status(strix::serve::DeploymentCallbacks& d, const Args& a, std::string identity,
                        std::function<strix::serve::ServeCapacity()> capacity) {
    if (identity.empty()) throw std::invalid_argument("worker status: empty execution identity");
    if (!capacity) throw std::invalid_argument("worker status: no capacity provider");
    if (a.deployment_plan) {  // --deploy: the agreed plan, immutable for the life of the process
        d.deployment_json = [plan = a.deployment_plan] { return plan->to_json(); };
        d.deployment_id = [plan = a.deployment_plan] { return plan->hash(); };
    }
    d.execution_identity = [id = std::move(identity)] { return id; };
    d.capacity_provider = std::move(capacity);
}
