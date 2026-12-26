// ---- DFly2 block drafter (Forward::dfly_block; host oracle hy4/ref/hy4_dfly_ref.cpp draft, cand=256) ------------------
// Included inside Forward::Impl after the verify rows (hy4_hip_rows.inc): the draft layers ARE target DSA layers, so draft
// layer i runs as block df.first + i through the target's own rows forms (attention_vrows: gate, q_a, sinks, post norm;
// norm_rows; the q8 / dense rows), with its latent rows aliasing the target cache of the KV-share layer (df.policy
// target_layers): the block's own kv rows land at positions p .. p + R - 1 of that cache (the verify pass rewrites them
// before any read; the drafter never writes the target's indexer keys). The sparse route retains the predecessor's
// selected positions and appends the draft block's own causal suffix via the shared MLA flash policy.
// Both v4.0 (slot0 + hidden_correction + block=6) and v4.1 (fuse012 + sample_from_anchor + logit_correction + LC
// confidence + block=7) execute through the shared BlockChainTraits / block_chain_hip primitives in src/spec/block/.
// Model numerics: BF16-rounded Linear / norm / residual rows as the target's rows forms; the drafter's bits change which
// tokens are proposed, never an emitted id (the target verifies greedily).
struct Dfly {
    bool on = false, sparse = false, device_chain = false, confidence = false, has_own_lm_head = false, full_lc = false,
         tp = false;
    spec::BlockPolicy policy = spec::hy4_dfly2();
    spec::block_chain::BlockChainTraits traits{};
    std::uint32_t first = 0, layers = 0, ff = 0, fill = 0, cand = 256, budget = 0, selection_slots = 0;
    // Only the predecessor and the selection ring survive between calls. Scratch
    // and weights are shared even when the singleton moves to another slot.
    struct History {
        float* hidden = nullptr;
        std::uint32_t predecessor = ~0U;
        std::uint32_t *lists = nullptr, *counts = nullptr;
        std::vector<std::uint32_t> selected;
    };
    std::vector<History> history;
    std::array<std::uint32_t, spec::max_draft_layers> share{};
    float *x = nullptr, *y = nullptr, *cat = nullptr, *eh = nullptr;  // [rows][h] residual, [k][h] final rows, [2h], [h]
    float *g = nullptr, *up = nullptr, *act = nullptr;                // [rows][max(ff, h, lc_ff)]
    float *e = nullptr, *hc = nullptr;                                // [h] E(prev), v4.0 corrected row
    float *lc_lat = nullptr, *conf_in = nullptr;                      // v4.1 [lc_rank], [hidden + lc_rank]
    float *lc_gh = nullptr, *lc_uh = nullptr;                         // v4.1 [max_k][lc_ff] precomputed W_h @ lc_hnorm(y)
    std::vector<float> lc_slot_scale;                                 // v4.1 [lc_slots] per-slot logit correction scales
    std::uint16_t* cand_rows = nullptr;                               // [cand][gather_width] BF16 gathered candidate rows
    const std::uint8_t* rank_head = nullptr;                          // Q8_0 source for ranking and optional IU4 copy
    float* scores = nullptr;                                          // [cand]
    PinnedRows logits_pin, scores_pin, ids_pin, picks_pin, anchor_pin;
    PinnedRows confidence_pin;
    float *confidence_device = nullptr, *confidence_host = nullptr;
    float confidence_bias = 0.0F;
    std::uint32_t *ids_device = nullptr, *ids_host = nullptr;
    std::uint32_t *anchor_device = nullptr, *anchor_host = nullptr;
    HipGreedyRowsReply *picks_device = nullptr, *picks_host = nullptr;
    strix::argmax::Partial* lc_partials = nullptr;                    // v4.1 full-vocab LC argmax block partials
    float *logits_host = nullptr, *scores_host = nullptr;             // [max_k][vocab], [cand]
    std::vector<std::uint32_t> cand_ids;
    struct DflyGraphKey {
        std::uint32_t k = 0;
        std::uint32_t n = 0;
        bool confidence = false;
        bool shard_lc = false;
        std::uint32_t world = 1U;
        std::uint64_t epoch = 0U;
        bool operator==(const DflyGraphKey&) const = default;
    };
    using DflyGraphs = strix::serve::ForwardGraphs<DflyGraphKey, 32U>;
    std::optional<DflyGraphs> graphs;
    std::vector<std::pair<const void*, void*>> q6_copies;
    std::vector<std::pair<const void*, std::shared_ptr<const void>>> iu4_copies;
    std::uint64_t bytes = 0, blocks = 0;
    double ms = 0.0;
    int iu4_device = -1;  // disabled unless admitted at load
    bool private_rank_head = false;
    bool rank_iu4_pending = false;
} df;

void allocate_dfly_slot() {
    auto& history = df.history.emplace_back();
    history.hidden = alloc<float>(c.hidden);
    const auto count = std::size_t{df.selection_slots} * df.layers;
    if (count) {
        history.lists = alloc<std::uint32_t>(count * kIndexListStride);
        history.counts = alloc<std::uint32_t>(count);
        history.selected.assign(count, ~0U);
    }
    if (df.history.size() > 1U)
        slot_cache_bytes += c.hidden * sizeof(float) + count * (kIndexListStride + 1U) * sizeof(std::uint32_t);
}

void dfly_hidden(const float* device_row, std::uint32_t position) {
    auto& history = df.history[bound];
    check(hipMemcpyAsync(history.hidden, device_row, c.hidden * sizeof(float), hipMemcpyDeviceToDevice, s),
          "dfly retain predecessor");
    history.predecessor = position;
}

bool register_dfly_iu4(const std::string& name, const std::uint8_t* dev_src,
                       std::uint32_t rows, std::uint32_t cols) {
    if (df.iu4_device < 0 || cols % 64U != 0U ||
        !strix::core::iu4_rows::supports_groups(cols / 64U))
        return false;
    // Keep the original LM head and rank bottlenecks out of the IU4 registry.
    if (name == "dfly.lm_head" || name == "dfly.eh_proj" || name.starts_with("dfly.lc_") ||
        name.ends_with(".attn_q_a.weight") || name.ends_with(".attn_kv_a_mqa.weight"))
        return false;
    const auto bytes = strix::core::onfly::copy_bytes(rows, cols);
    void* d_iu4 = nullptr;
    check(hipMalloc(&d_iu4, bytes), "dfly iu4 copy allocation");
    auto lease = strix::lowbit_iu4::device_copy_backing(d_iu4, df.iu4_device);
    auto* base = static_cast<std::uint8_t*>(d_iu4);
    check(strix::core::convert_q8_0_iu4(
              dev_src, static_cast<int>(cols), static_cast<int>(rows), base,
              reinterpret_cast<std::uint16_t*>(base + strix::core::onfly::packed_bytes(
                                                          strix::core::onfly::padded_outputs(rows), cols)),
              s, strix::core::iu4_scale_rule_mse),
          "dfly iu4 copy");
    strix::q6p::iu4::register_tensor(dev_src, {base, rows, cols, lease});
    df.iu4_copies.emplace_back(dev_src, std::move(lease));
    iu4.sources.insert(dev_src);
    return true;
}

void prepare_dfly_rank_head() {
    if (!df.rank_iu4_pending || tp.world != 1U) return;
    hipStreamCaptureStatus status{};
    check(hipStreamIsCapturing(s, &status), "dfly rank head capture status");
    if (status != hipStreamCaptureStatusNone)
        throw std::logic_error("hy4 dfly: prepare local rank head before graph capture");
    // Registration is address-wide. Keep a private Q8 fallback when ranking aliases a live head.
    if (!df.private_rank_head) {
        const auto bytes = row_bytes(8U, c.hidden) * c.vocab;
        auto* copy = alloc<std::uint8_t>(bytes);
        check(hipMemcpyAsync(copy, df.rank_head, bytes, hipMemcpyDeviceToDevice, s), "dfly private rank head");
        df.rank_head = copy;
        df.private_rank_head = true;
        df.bytes += bytes;
    }
    register_dfly_iu4("df.rank_head", df.rank_head, c.vocab, c.hidden);
    check(hipStreamSynchronize(s), "dfly rank head iu4 sync");
    df.rank_iu4_pending = false;
}

// Load (after allocate_verify): the shard packed as blocks df.first + i (hy4/ref/hy4_dfly_pack.hpp), uploaded once.
void allocate_dfly(const std::filesystem::path& shard, const std::string& format) {
    namespace dp = strix::hy4::dfly;
    namespace bc = spec::block_chain;
    if (first != 0U || last != c.layers) throw std::invalid_argument("hy4 hip forward: the DFly2 drafter runs on a whole-model rank");
    if (vr.max < 2U) throw std::invalid_argument("hy4 hip forward: the DFly2 drafter needs verify rows >= 2 (its block rows)");
    auto geo = dp::Geometry::from_shard(shard);
    // P1-2: Honor sibling config.json for lm_head sharing. If config.json explicitly disables dfly own lm_head
    // or declares dfly_lm_head_provenance.source == "base" (e.g. RTN FP8 duplicate of trunk BF16 lm_head in
    // hy4.1-flash-int4), reuse the target's resident BF16->Q8_0 head_q8 instead of uploading a lossy 394 MB copy.
    bool shared_base_head = false;
    if (geo.has_own_lm_head && strix::envcfg::flag("STRIX_HY4_DFLY_SHARE_BASE_HEAD", true)) {
        std::error_code cfg_ec;
        const auto cfg_path = shard.parent_path() / "config.json";
        if (std::filesystem::is_regular_file(cfg_path, cfg_ec)) {
            const auto cfg_geo = dp::Geometry::from_config_json(cfg_path);
            if (!cfg_geo.has_own_lm_head || cfg_geo.lm_head_from_base) {
                geo.has_own_lm_head = false;
                shared_base_head = true;
            }
        }
    }
    if (!geo.attn_causal || !geo.attn_post_proj_norm)
        throw std::runtime_error("hy4 hip forward: DFly2 requires causal attention and post_proj_norm");
    if (!geo.has_hidden_correction && !geo.has_logit_correction)
        throw std::runtime_error("hy4 hip forward: DFly2 shard has neither hidden_correction nor logit_correction");
    if ((geo.has_logit_correction || geo.has_own_lm_head) && geo.vocab != c.vocab)
        throw std::runtime_error("hy4 hip forward: DFly2 vocab does not match this pack");

    auto policy = geo.is_v41() ? spec::hy4_dfly2_v41() : spec::hy4_dfly2();
    policy.block = geo.block;
    policy.fill_token = geo.mask_id;
    policy.share_budget = geo.target_index_topk;
    policy.mask = geo.attn_causal ? spec::BlockMask::causal : spec::BlockMask::bidirectional;
    policy.fusion = geo.fuse012 ? spec::Fusion::fuse012 : spec::Fusion::slot0;
    policy.correction = geo.has_hidden_correction;
    policy.logit_correction = geo.has_logit_correction;
    policy.anchor_proposes = geo.sample_from_anchor;
    policy.prefix_in_block = policy.prefix_in_block && policy.mask == spec::BlockMask::causal;
    policy.draft_layers = geo.layers;
    policy.target_layer_count = geo.layers;
    if (geo.layers == 0U || geo.layers > spec::max_draft_layers || geo.target_kv_layers.size() < geo.layers)
        throw std::runtime_error("hy4 hip forward: DFly2 draft layer count or KV-share map is invalid");
    policy.target_layers = {};
    for (std::uint32_t i = 0; i < geo.layers; ++i)
        policy.target_layers[i] = static_cast<std::uint16_t>(geo.target_kv_layers[i]);
    spec::validate(policy);

    if (geo.hidden != c.hidden || geo.heads != 32U || geo.kv_lora != c.kv_lora || geo.nope != c.qk_nope || geo.rope != c.qk_rope ||
        geo.v_head != c.v_head || geo.q_lora != c.q_lora)
        throw std::runtime_error("hy4 hip forward: the DFly2 geometry is not this pack's DSA layer");

    const bool use_lc = !geo.has_hidden_correction && geo.has_logit_correction;
    const bool full_lc = use_lc && strix::envcfg::flag("STRIX_HY4_DFLY_FULL_LC", true);
    bc::BlockChainTraits traits{};
    traits.fusion = policy.fusion;
    traits.correction = use_lc ? bc::ChainCorrection::logit_low_rank : bc::ChainCorrection::hidden_residual;
    traits.anchor_proposes = geo.sample_from_anchor;
    traits.confidence_with_lc = geo.confidence_with_lc;
    traits.hidden = geo.hidden;
    traits.vocab = c.vocab;
    traits.candidates = full_lc ? 0U : std::min(df.cand, c.vocab);
    traits.lc_ff = geo.lc_ff;
    traits.lc_rank = geo.lc_rank;
    traits.lc_slots = geo.lc_slots;
    bc::validate(traits);

    const bool trunk_has_int4 = [&] {
        for (const auto& [name, tensor] : w)
            if (tensor.type == strix::hy4::kTensorTypeInt4G128) return true;
        return false;
    }();
    const bool default_confidence = geo.is_v41()
        ? (trunk_has_int4 ? ::strix::model_data::hy4_1_flash_int4::drafter::policy::block_confidence
                          : ::strix::model_data::hy4_1_flash::drafter::policy::block_confidence)
        : draft_data::block_confidence;

    df.policy = policy;
    df.traits = traits;
    df.has_own_lm_head = geo.has_own_lm_head;
    df.full_lc = full_lc;
    df.first = c.layers + 1U;
    df.layers = geo.layers;
    df.ff = geo.ff;
    df.fill = policy.fill_token;
    df.budget = policy.share_budget;
    df.sparse = strix::envcfg::flag("STRIX_HY4_DFLY_SPARSE", draft_data::block_sparse);
    df.device_chain = strix::envcfg::flag("STRIX_HY4_DFLY_DEVICE_CHAIN", draft_data::block_device_chain);
    df.confidence = strix::envcfg::flag("STRIX_HY4_DFLY_CONFIDENCE", default_confidence);
    if (df.sparse && kIndexListStride > df.budget)
        throw std::invalid_argument("hy4 dfly: target selection exceeds the draft share budget");
    df.share = {};
    for (std::uint32_t i = 0; i < geo.layers; ++i) {
        df.share[i] = policy.target_layers[i];
        if (df.share[i] >= c.layers || !indexed_of(df.share[i]) || heads_of(df.share[i]) != 32U)
            throw std::runtime_error("hy4 hip forward: DFly2 KV-share layer is not an indexed 32-head layer of this pack");
    }
    const int dfly_iu4_mode = format == "q8" ? strix::envcfg::integer("STRIX_HY4_DFLY_IU4", 1) : 0;
    if (dfly_iu4_mode > 0) check(hipGetDevice(&df.iu4_device), "dfly iu4 device");
    {
        auto weights = dp::shard_weights(shard);
        const auto pack_fmt = dp::parse_pack_format(format);
        const bool native_lc_int4 = df.full_lc && pack_fmt == dp::PackFormat::q8_0;
        const auto pack = dp::build_pack(geo, *weights, df.first, pack_fmt, df.confidence, native_lc_int4);
        if (df.confidence)
            std::memcpy(&df.confidence_bias, pack.at("dfly.confidence.bias").bytes.data(), sizeof(float));
        if (use_lc) {
            const auto& ss = pack.at("dfly.lc_slot_scale");
            if (ss.bytes.size() != std::size_t{df.traits.lc_slots} * sizeof(float))
                throw std::runtime_error("hy4 hip forward: dfly.lc_slot_scale byte size mismatch");
            df.lc_slot_scale.resize(df.traits.lc_slots);
            std::memcpy(df.lc_slot_scale.data(), ss.bytes.data(), ss.bytes.size());
        }
        const bool dfly_q6 = format == "q8" && strix::q6p::kernels_enabled() &&
                             strix::envcfg::flag("STRIX_HY4_DFLY_Q6", true);
        const auto register_dfly_q6 = [&](const std::uint8_t* dev_src, const std::uint8_t* host_q8,
                                          std::uint32_t rows, std::uint32_t cols) {
            if (!dfly_q6 || cols % 32U != 0U) return;
            std::vector<unsigned char> copy(strix::q6p::q6p32_bytes(rows, cols));
            static_cast<void>(strix::q6p::requantize_q8_0_q6p32(host_q8, rows, cols, copy.data()));
            void* dq6 = nullptr;
            check(hipMalloc(&dq6, copy.size()), "dfly q6 copy allocation");
            df.q6_copies.emplace_back(dev_src, dq6);
            check(hipMemcpy(dq6, copy.data(), copy.size(), hipMemcpyHostToDevice), "dfly q6 copy upload");
            strix::q6p::register_tensor(dev_src, {static_cast<const unsigned char*>(dq6), rows, cols,
                                                  strix::q6p::Kind::q6p32, true, true});
            q6.sources.insert(dev_src);
        };
        const auto lowbit_admits_dfly = [](const std::string& name) -> bool {
            if (name == "dfly.lc_out") return false;
            if (name.ends_with(".attn_k_b.weight") || name.ends_with(".attn_v_b.weight")) return false;
            return true;
        };
        for (const auto& pt : pack.tensors) {
            if (use_lc && (pt.name == "dfly.lc_gate" || pt.name == "dfly.lc_up")) {
                if (pt.dims.size() != 2U || pt.dims[0] != 2U * c.hidden || pt.dims[1] != df.traits.lc_ff)
                    throw std::runtime_error("hy4 hip forward: unexpected shape for " + pt.name);
                const std::uint64_t half_row = row_bytes(pt.ggml_type, c.hidden);
                const std::uint64_t full_row = row_bytes(pt.ggml_type, 2U * c.hidden);
                if (full_row != 2U * half_row || pt.bytes.size() != full_row * df.traits.lc_ff)
                    throw std::runtime_error("hy4 hip forward: misaligned half-row bytes for " + pt.name);
                const std::size_t half_bytes = static_cast<std::size_t>(half_row * df.traits.lc_ff);
                std::vector<std::uint8_t> h_host(half_bytes), e_host(half_bytes);
                for (std::uint64_t row_i = 0; row_i < df.traits.lc_ff; ++row_i) {
                    const std::uint8_t* src = pt.bytes.data() + row_i * full_row;
                    std::memcpy(h_host.data() + row_i * half_row, src, half_row);
                    std::memcpy(e_host.data() + row_i * half_row, src + half_row, half_row);
                }
                auto* dh = alloc<std::uint8_t>(half_bytes);
                auto* de = alloc<std::uint8_t>(half_bytes);
                check(hipMemcpy(dh, h_host.data(), half_bytes, hipMemcpyHostToDevice), "dfly lc_h weights upload");
                check(hipMemcpy(de, e_host.data(), half_bytes, hipMemcpyHostToDevice), "dfly lc_e weights upload");
                const std::vector<std::uint64_t> half_dims{c.hidden, df.traits.lc_ff};
                w[pt.name + "_h"] = Tensor{dh, pt.ggml_type, half_dims, half_bytes};
                w[pt.name + "_e"] = Tensor{de, pt.ggml_type, half_dims, half_bytes};
                if (pt.ggml_type == 8U) {
                    register_dfly_q6(dh, h_host.data(), df.traits.lc_ff, c.hidden);
                    register_dfly_q6(de, e_host.data(), df.traits.lc_ff, c.hidden);
                }
                continue;
            }
            auto* d = alloc<std::uint8_t>(pt.bytes.size());
            check(hipMemcpy(d, pt.bytes.data(), pt.bytes.size(), hipMemcpyHostToDevice), "dfly weights upload");
            w[pt.name] = Tensor{d, pt.ggml_type, pt.dims, pt.bytes.size()};
            if (pt.ggml_type == 8U && pt.dims.size() == 2U && lowbit_admits_dfly(pt.name)) {
                const auto rows_n = static_cast<std::uint32_t>(pt.dims[1]);
                const auto cols_k = static_cast<std::uint32_t>(pt.dims[0]);
                if (!register_dfly_iu4(pt.name, d, rows_n, cols_k))
                    register_dfly_q6(d, pt.bytes.data(), rows_n, cols_k);
            }
        }
        if (!df.iu4_copies.empty()) check(hipStreamSynchronize(s), "dfly iu4 copies sync");
        df.bytes = pack.total_bytes();
    }
    // the blocks' per-layer entries: latent rows alias the KV-share layer's cache (no own cache, no indexer keys)
    while (latent.size() < df.first) {  // no next-token block: an empty slot at c.layers
        latent_rows.push_back({});
        latent.push_back(nullptr);
        tk_rows.push_back({});
        tkeys.push_back(nullptr);
        gkeys.push_back(nullptr);
    }
    for (std::uint32_t i = 0; i < geo.layers; ++i) {
        latent_rows.push_back(latent_rows[df.share[i]]);
        latent.push_back(latent[df.share[i]]);
        tk_rows.push_back({});
        tkeys.push_back(nullptr);
        gkeys.push_back(nullptr);
    }
    const std::size_t R = std::min(vr.max, rows::kMaxVerifyRows), h = c.hidden;
    const std::size_t max_k = bc::max_proposals_for_rows(df.traits, static_cast<std::uint32_t>(R));
    const std::size_t ffw = std::max<std::size_t>({std::size_t{df.ff}, h, std::size_t{df.traits.lc_ff}});
    const std::uint32_t eff_cand = bc::effective_candidates(df.traits);
    const std::uint32_t gwidth = bc::gather_width(df.traits);
    if (df.sparse) df.selection_slots = strix::attn::mla::shared_prefix_slots(vr.max);
    allocate_dfly_slot();
    df.x = alloc<float>(R * h); df.y = alloc<float>(max_k * h); df.cat = alloc<float>(2U * h); df.eh = alloc<float>(h);
    df.g = alloc<float>(R * ffw); df.up = alloc<float>(R * ffw); df.act = alloc<float>(R * ffw);
    df.e = alloc<float>(h);
    if (use_lc) {
        df.lc_lat = alloc<float>(df.traits.lc_rank);
        df.lc_gh = alloc<float>(max_k * df.traits.lc_ff);
        df.lc_uh = alloc<float>(max_k * df.traits.lc_ff);
        if (df.confidence && df.traits.confidence_with_lc)
            df.conf_in = alloc<float>(bc::confidence_width(df.traits));
    } else {
        df.hc = alloc<float>(h);
    }
    if (!df.full_lc) {
        df.cand_rows = alloc<std::uint16_t>(std::size_t{eff_cand} * gwidth);
        df.scores = alloc<float>(eff_cand);
    } else {
        df.lc_partials = alloc<strix::argmax::Partial>(bc::kFullLogitCorrMaxBlocks);
    }
    if (df.confidence) {
        df.confidence_device = alloc<float>(max_k);
        df.confidence_host = static_cast<float*>(df.confidence_pin.get(max_k * sizeof(float), hipHostMallocDefault));
    }
    if (df.device_chain || df.full_lc) {
        if (!df.full_lc) {
            const auto id_count = max_k * eff_cand;
            df.ids_device = alloc<std::uint32_t>(id_count);
        }
        if (df.device_chain) {
            df.anchor_device = alloc<std::uint32_t>(1U);
            df.anchor_host = static_cast<std::uint32_t*>(df.anchor_pin.get(sizeof(std::uint32_t), hipHostMallocDefault));
        }
        df.picks_device = alloc<HipGreedyRowsReply>(max_k);
        df.picks_host = static_cast<HipGreedyRowsReply*>(
            df.picks_pin.get(max_k * sizeof(HipGreedyRowsReply), hipHostMallocDefault));
    } else {
        df.logits_host = static_cast<float*>(df.logits_pin.get(max_k * std::size_t{c.vocab} * sizeof(float), hipHostMallocDefault));
        df.scores_host = static_cast<float*>(df.scores_pin.get(std::size_t{eff_cand} * sizeof(float), hipHostMallocDefault));
    }
    if (vrows_graphs) df.graphs.emplace(3U * std::size_t{df.layers} + max_k + 1U);
    // The uncorrected ranking only chooses the candidate shortlist (and supplies base logits for v4.1 logit correction):
    // Start from the FAST Q8_0 head when present, else use the shared ggml Q8_0 transcode.
    // Drafter numerics change acceptance only. EXACT keeps its BF16 decode head.
    if (!df.has_own_lm_head && head_q8 != nullptr) df.rank_head = head_q8;
    else {
        const auto& tw = df.has_own_lm_head ? t("dfly.lm_head") : t("output.weight");
        if (tw.type == 8U) {
            df.rank_head = tw.p;
            df.private_rank_head = df.has_own_lm_head;
        }
        else {
            if (tw.type != 30U || tw.dims.size() != 2U || tw.dims[0] % 32U) throw std::runtime_error("hy4 dfly: BF16 [K % 32] head");
            const auto K = static_cast<std::uint32_t>(tw.dims[0]), N = static_cast<std::uint32_t>(tw.dims[1]);
            const std::uint64_t q8_bytes = row_bytes(8U, K) * N;
            auto* d = alloc<std::uint8_t>(q8_bytes);
            check(strix::core::convert_bf16_q8_0(reinterpret_cast<const std::uint16_t*>(tw.p), static_cast<int>(K), static_cast<int>(N), d, s),
                  "dfly rank head q8 convert");
            check(hipStreamSynchronize(s), "dfly rank head q8 convert sync");
            df.rank_head = d;
            df.private_rank_head = true;
            df.bytes += q8_bytes;
            // For v4.1 logit correction, ranking uses the Q8_0 copy and gather uses dfly.lc_out:
            // the BF16 upload of dfly.lm_head is unused after conversion, so free it.
            if (df.has_own_lm_head && use_lc) {
                const void* bf16_ptr = tw.p;
                const std::uint64_t bf16_bytes = tw.bytes;
                w.erase("dfly.lm_head");
                if (free_device(bf16_ptr) && df.bytes >= bf16_bytes) df.bytes -= bf16_bytes;
            }
        }
    }
    // enable_tp and the per-decode DFly shard selection happen after construction.
    df.rank_iu4_pending = df.iu4_device >= 0 && c.hidden % 64U == 0U &&
                          strix::core::iu4_rows::supports_groups(c.hidden / 64U);
    df.on = true;
    const char* lc_out_tag = "";
    if (use_lc) {
        const auto lct = t("dfly.lc_out").type;
        lc_out_tag = lct == dp::kGgmlInt4G128 ? " lc-out=int4" : (lct == 8U ? " lc-out=q8" : " lc-out=bf16");
    }
    report.queue_line += "dfly2" + std::string(geo.is_v41() ? " v4.1" : " v4.0") + " drafter " + format +
                         (df.traits.fusion == spec::Fusion::fuse012 ? " fuse012" : " slot0") +
                         (use_lc ? (df.full_lc ? " full-lc" : " lc-cand256") : " hc") + lc_out_tag +
                         (df.has_own_lm_head ? " own-head" : (shared_base_head ? " shared-base-head" : "")) +
                         (df.sparse ? " sparse" : " dense") +
                         (df.device_chain ? " device-chain" : " host-chain") + (df.confidence ? " confidence" : "") +
                         (df.policy.prefix_in_block ? " hybrid" : "") +
                         " block=" + std::to_string(df.policy.block) + " blocks " + std::to_string(df.first) + ".." +
                         std::to_string(df.first + df.layers - 1U) + " GiB=" +
                         std::to_string(static_cast<double>(df.bytes) / 1073741824.0) + "\n";
}
[[nodiscard]] bool dfly_block_id(std::uint32_t l) const noexcept { return df.on && l >= df.first && l < df.first + df.layers; }

[[nodiscard]] std::pair<std::uint32_t*, std::uint32_t*> dfly_capture_output(std::uint32_t layer, std::uint32_t position) {
    if (!df.sparse) return {ilist, list_n};
    const auto end = df.share.begin() + df.layers;
    const auto it = std::find(df.share.begin(), end, layer);
    if (it == end) return {ilist, list_n};
    const auto i = static_cast<std::size_t>(it - df.share.begin());
    const auto slot = position % df.selection_slots;
    const auto row = i * df.selection_slots + slot;
    auto& history = df.history[bound];
    history.selected[row] = position;
    return {history.lists + row * kIndexListStride, history.counts + row};
}

void dfly_capture_prompt_tail(std::uint32_t layer, std::uint32_t position, std::uint32_t tail) {
    const auto [list, count] = dfly_capture_output(layer, position);
    if (list == ilist) return;
    check(hipMemcpyAsync(list, pr.ilist + std::size_t{tail} * kIndexListStride, kIndexListStride * sizeof(*list),
                         hipMemcpyDeviceToDevice, s), "dfly retain prompt selection");
    check(hipMemcpyAsync(count, pr.list_n + tail, sizeof(*count), hipMemcpyDeviceToDevice, s), "dfly retain prompt count");
}

[[nodiscard]] std::size_t dfly_selection(std::uint32_t layer, std::uint32_t position) const {
    const auto slot = position % df.selection_slots;
    const auto row = std::size_t{layer} * df.selection_slots + slot;
    if (df.history[bound].selected[row] != position) throw std::logic_error("hy4 dfly: missing predecessor selection");
    return row;
}

// One block: rows r = 0 .. R - 1 at positions p .. p + R - 1 (row 0 = the anchor, the others = the fill id), using the
// target hidden (output_norm) of position p - 1. Writes the k proposals (tokens p + 1 .. p + k). Synchronises.
// dfly_block's position guards as a query for the shared arm selector.
bool dfly_room(std::uint64_t p, std::uint32_t R) const noexcept {
    const std::uint32_t min_rows = spec::block_chain::min_block_rows(df.traits);
    if (!df.on || R < min_rows || R > std::min(vr.max, rows::kMaxVerifyRows) || p == 0U || R > context || p > context - R)
        return false;
    const auto& history = df.history[bound];
    if (!seqs.empty() && history.predecessor != p - 1U) return false;
    if (!df.sparse) return p + R <= df.budget && index_dense_rows(static_cast<std::uint32_t>(p), R) == R;
    const auto prev = static_cast<std::uint32_t>(p - 1U);
    if (gi::dense(preset::indexer, prev)) return true;
    const auto slot = prev % df.selection_slots;
    for (std::size_t i = 0; i < df.layers; ++i)
        if (history.selected[i * df.selection_slots + slot] != prev) return false;
    return true;
}
void dfly_block(std::uint32_t anchor, std::uint32_t p, std::uint32_t k, std::uint32_t* out, float* confidence,
                std::span<const std::uint32_t> prefix = {}) {
    namespace bc = spec::block_chain;
    if (!df.on) throw std::logic_error("hy4 hip forward: dfly_block needs ForwardOptions::dfly");
    if (confidence && !df.confidence) throw std::logic_error("hy4 dfly: confidence head not loaded");
    const auto n = static_cast<std::uint32_t>(prefix.size());
    if (n != 0U && !df.policy.prefix_in_block)
        throw std::invalid_argument("hy4 hip forward: DFly2 policy does not accept prefix rows");
    const std::uint32_t R = k == 0U ? 0U : spec::rows_needed(df.policy, n, k), h = c.hidden;
    const std::uint32_t max_rows = std::min(vr.max, rows::kMaxVerifyRows);
    if (k == 0U || k > spec::max_drafts(df.policy, n) || R > max_rows)
        throw std::invalid_argument("hy4 hip forward: DFly2 block rows outside verify rows");
    const bool logit_corr = df.traits.correction == bc::ChainCorrection::logit_low_rank;
    if (logit_corr && k > df.traits.lc_slots)
        throw std::invalid_argument("hy4 hip forward: DFly2 proposals exceed logit_correction slots");
    if (!dfly_room(p, R) || df.history[bound].predecessor != p - 1U)
        throw std::invalid_argument("hy4 hip forward: DFly2 block position or predecessor");
    // The block owner has selected the effective world. Finish setup before any stage capture.
    prepare_dfly_rank_head();
    const auto t0 = std::chrono::steady_clock::now();
    const std::size_t nh = std::size_t{R} * h;
    vr.p0 = p;
    std::array<std::uint32_t, rows::kMaxVerifyRows> block{};
    block[0] = anchor;
    for (std::uint32_t r = 0; r < n; ++r) block[1U + r] = prefix[r];
    for (std::uint32_t r = 1U + n; r < R; ++r) block[r] = df.fill;
    const auto& te = t("token_embd.weight");
    launch_hip_embedding_rows({te.p, te.type, c.hidden, c.vocab}, HipActivationStorage::fp32, std::span<const std::uint32_t>(block.data(), R),
                              df.x, c.hidden, s);
    glu::launch_epilogue<glu::Round::bf16>(df.x, nullptr, nh, nh, df.x, s);  // e: BF16 values
    splice_image_embeddings_range(slot_image(bound), &anchor, p, 1U, 1U, df.x);
    // Input fusion: eh0 = eh_proj(cat(enorm(e0), hnorm(h))).
    // v4.0 (slot0): gate was folded into eh_proj rows at pack time -> x0 = bf(x0 + eh0).
    // v4.1 gates the anchor and first two masks. Lexical prefix rows consume no gates.
    norm(df.x, t("dfly.enorm").f(), h, c.rms_eps, df.cat);
    norm(df.history[bound].hidden, t("dfly.hnorm").f(), h, c.rms_eps, df.cat + h);
    linear("dfly.eh_proj", df.cat, 2U * h, h, df.eh);
    if (df.traits.fusion == spec::Fusion::fuse012) {
        const std::uint32_t fslots = bc::fusion_slots(df.traits, R - n);
        const auto* gate0 = t("dfly.fusion_gate0").f();
        const auto* gate1 = t("dfly.fusion_gate1").f();
        const auto* gate2 = t("dfly.fusion_gate2").f();
        bc::launch_fuse_slots_bf16(df.x, df.eh, gate0, gate1, gate2, h, n == 0U ? fslots : 1U, s);
        if (n != 0U && fslots > 1U) {
            check(hipGetLastError(), "dfly anchor fusion launch");
            bc::launch_fuse_slots_bf16(df.x + std::size_t{n + 1U} * h, df.eh, gate1, gate2, nullptr,
                                       h, fslots - 1U, s);
        }
        check(hipGetLastError(), "dfly fuse012 launch");
    } else {
        glu::launch_epilogue<glu::Round::bf16>(df.x, df.eh, h, h, df.x, s);
    }
    const auto* img = slot_image(bound);
    const bool has_image = img && p < img->override_until;
    const bool use_full_lc = logit_corr && df.full_lc;
    const bool shard_lc = tp.world == 2U && df.tp && use_full_lc && df.device_chain && (c.vocab % 2U == 0U);
    Dfly::DflyGraphs::Programs* df_programs =
        (df.graphs && df.device_chain && !has_image && (!shard_lc || tp.width_graphs))
            ? df.graphs->programs({k, n, confidence != nullptr, shard_lc, tp.world, tp.ownership_epoch})
            : nullptr;
    const auto run_df_stage = [&](std::size_t stage_index, auto&& work) {
        if (!df_programs) work();
        else df.graphs->run(df_programs, stage_index, s, work);
    };
    const auto run_df_ffn = [&](std::uint32_t l) {
        norm_rows(df.x, t(blk(l, "ffn_norm.weight")).f(), h, R, vr.xn);
        const bool vopd_ffn_group = (R >= 3U || !q6.sources.empty()) && try_linear_group_vrows(vr.xn, h, R, {
            {blk(l, "ffn_gate.weight"), df.ff, {0U, df.ff}, df.g},
            {blk(l, "ffn_up.weight"), df.ff, {0U, df.ff}, df.up},
        });
        if (vopd_ffn_group) {
            glu::launch_swiglu<glu::DeclaredExp, glu::Round::bf16>(df.g, df.up, std::size_t{R} * df.ff, glu::no_clamp, df.act, s);
        } else if (!q8_vrows_glu(l, "ffn_gate.weight", "ffn_up.weight", df.ff, 0U, df.ff, R, df.act)) {
            linear_vrows(blk(l, "ffn_gate.weight"), vr.xn, h, df.ff, R, df.g);
            linear_vrows(blk(l, "ffn_up.weight"), vr.xn, h, df.ff, R, df.up);
            glu::launch_swiglu<glu::DeclaredExp, glu::Round::bf16>(df.g, df.up, std::size_t{R} * df.ff, glu::no_clamp, df.act, s);
        }
        linear_vrows(blk(l, "ffn_down.weight"), df.act, df.ff, h, R, vr.f);     // dense SwiGLU, no post-FFN norm
        glu::launch_epilogue<glu::Round::bf16>(df.x, vr.f, nh, nh, df.x, s);     // x = bf(x + ffn)
    };
    for (std::uint32_t i = 0; i < df.layers; ++i) {
        const std::uint32_t l = df.first + i;
        if (!df_programs || vr.ng > 1U) {
            norm_rows(df.x, t(blk(l, "attn_norm.weight")).f(), h, R, vr.xn);
            attention_vrows(l, R);                                                    // vr.xn -> vr.f (post_proj_norm)
            glu::launch_epilogue<glu::Round::bf16>(df.x, vr.f, nh, nh, df.x, s);     // x = bf(x + attn)
            run_df_stage(3U * std::size_t{i} + 2U, [&] { run_df_ffn(l); });
            continue;
        }
        // Graphed draft layer: split only around the position-dependent RoPE/cache-store (3 launches) and Flash
        // attention (1 launch), capturing pre-RoPE, K_b/qt prep, and post-Flash+FFN into persistent HIP graphs.
        namespace rp = strix::ops::rope;
        namespace dcr = strix::attn_core::cache_rows;
        const std::uint32_t H = 32U, qk = c.qk_head(), kl = c.kv_lora, rope = c.qk_rope, vd = c.v_head, row = kl + rope;
        const std::size_t qrow = std::size_t{H} * qk, orow = std::size_t{H} * vd, frow = std::size_t{H} * row, lrow = std::size_t{H} * kl;
        run_df_stage(3U * std::size_t{i} + 0U, [&] {
            norm_rows(df.x, t(blk(l, "attn_norm.weight")).f(), h, R, vr.xn);
            const GroupPart gate_part{blk(l, "attn_gate.weight"), H * vd, {0U, orow}, vr.gate};
            const GroupPart qa_part{blk(l, "attn_q_a.weight"), c.q_lora, {0U, c.q_lora}, vr.qa};
            const GroupPart kv_part{blk(l, "attn_kv_a_mqa.weight"), row, {0U, row}, vr.ckv};
            if (!try_linear_group_vrows(vr.xn, h, R, {gate_part, qa_part, kv_part})) {
                linear_vrows(blk(l, "attn_gate.weight"), vr.xn, h, H * vd, R, vr.gate);
                linear_vrows(blk(l, "attn_q_a.weight"), vr.xn, h, c.q_lora, R, vr.qa);
                linear_vrows(blk(l, "attn_kv_a_mqa.weight"), vr.xn, h, row, R, vr.ckv);
            }
            norm_rows(vr.qa, t(blk(l, "attn_q_a_norm.weight")).f(), c.q_lora, R, vr.qa);
            linear_vrows(blk(l, "attn_q_b.weight"), vr.qa, c.q_lora, H * qk, R, vr.qv);
            const float* kvn = t(blk(l, "attn_kv_a_norm.weight")).f();
            STRIX_HIP_LAUNCH_GGL(Rdna3Layout, HIP_KERNEL_NAME(strix::ops::norm::rmsnorm_strided_kernel<NormTraits, 256>),
                                 dim3(R), dim3(256), 0, s, vr.ckv, std::size_t{row}, kvn, 0, kl, c.rms_eps, vr.ckv, std::size_t{row});
            check(hipGetLastError(), "dfly kv rmsnorm launch");
        });
        const std::uint32_t* positions = iota + vr.p0;
        rp::launch<rp::Round::bf16>({vr.qv, R, H, H * qk, qk, c.qk_nope, rope / 2U, cos_idx, sin_idx, positions, false}, s);
        rp::launch<rp::Round::bf16>({vr.ckv, R, 1U, row, row, kl, rope / 2U, cos_idx, sin_idx, positions, false}, s);
        check(dcr::store_rows({vr.ckv, row, positions, 0U, R, latent_rows[l], latent[l], flag}, s), "dfly latent store");
        run_df_stage(3U * std::size_t{i} + 1U, [&] {
            const auto& kb = t(blk(l, "attn_k_b.weight"));
            if (kb.type == 8U) absorb_vrows(kb.p, H, c.qk_nope, kl, vr.qv, qk, qrow, vr.qfull, row, frow, R);
            else {
                const auto kb_head = row_bytes(kb.type, c.qk_nope) * kl;
                for (std::uint32_t r = 0; r < R; ++r)
                    linear_groups(kb.p, kb.type, kb_head, H, nullptr, H, vr.qv + r * qrow, qk, c.qk_nope, kl, vr.qfull + r * frow, row);
            }
            check(hipMemcpy2DAsync(vr.qfull + kl, row * 4U, vr.qv + c.qk_nope, qk * 4U, rope * 4U, std::size_t{H} * R,
                                   hipMemcpyDeviceToDevice, s), "dfly q rope copy rows");
            check(dcr::store_rows({vr.qfull, row, nullptr, 0U, H * R, {row, 0U}, vr.qt, flag}, s), "dfly query operand images");
        });
        const float* sinks = t(blk(l, "attn_sinks.weight")).f();
        if (!gi::dense(preset::indexer, vr.p0 - 1U)) {
            const auto offset = dfly_selection(i, vr.p0 - 1U);
            const auto& history = df.history[bound];
            DsaDraftPolicy::Args a{latent[l], history.lists + offset * kIndexListStride, history.counts + offset,
                                   0U, vr.p0, 0U, 0U, vr.qt, sinks, vr.olat};
            strix::attn_core::sparse::launch_flash_rows<DsaDraftPolicy, 32U>(a, R * DsaSpec::kGroups, s, kIndexListStride + R);
        } else {
            DsaPolicy::Args a{latent[l], iota, iota + vr.p0 + 1U, 0U, 0U, 0U, 0U, vr.qt, sinks, vr.olat};
            strix::attn_core::sparse::launch_flash_rows<DsaPolicy, 32U>(a, R * DsaSpec::kGroups, s, vr.p0 + R);
        }
        check(hipGetLastError(), "dfly flash rows launch");
        run_df_stage(3U * std::size_t{i} + 2U, [&] {
            const auto& vb = t(blk(l, "attn_v_b.weight"));
            if (vb.type == 8U) absorb_vrows(vb.p, H, kl, vd, vr.olat, kl, lrow, vr.o, vd, orow, R);
            else {
                const auto vb_head = row_bytes(vb.type, kl) * vd;
                for (std::uint32_t r = 0; r < R; ++r)
                    linear_groups(vb.p, vb.type, vb_head, H, nullptr, H, vr.olat + r * lrow, kl, kl, vd, vr.o + r * orow, vd);
            }
            glu::launch_epilogue<glu::Round::bf16>(vr.o, nullptr, H * vd, R * orow, vr.o, s);
            glu::launch_sigmoid_gate<glu::DeclaredExp, glu::Round::bf16>(vr.o, vr.gate, R * orow, vr.o, s);
            linear_vrows(blk(l, "attn_output.weight"), vr.o, H * vd, h, R, vr.f);
            norm_rows(vr.f, t(blk(l, "post_attention_norm.weight")).f(), h, R, vr.f);
            glu::launch_epilogue<glu::Round::bf16>(df.x, vr.f, nh, nh, df.x, s);
            run_df_ffn(l);
        });
    }
    // Proposal rows: n .. n + k - 1 (v4.1 sample_from_anchor) or n + 1 .. n + k (v4.0).
    const std::size_t row0_off = std::size_t{bc::proposal_row_offset(df.traits) + n} * h;
    const std::uint32_t eff_cand = bc::effective_candidates(df.traits);
    const HipEmbeddingTable gather_table = use_full_lc
        ? HipEmbeddingTable{}
        : (logit_corr
               ? [&] {
                     const auto& lc_out = t("dfly.lc_out");
                     return HipEmbeddingTable{lc_out.p, lc_out.type, df.traits.lc_rank, c.vocab};
                 }()
               : [&] {
                     const auto& head = df.has_own_lm_head ? t("dfly.lm_head") : t("output.weight");
                     return (!df.has_own_lm_head && head_q8 != nullptr)
                         ? HipEmbeddingTable{head_q8, 8U, c.hidden, c.vocab}
                         : HipEmbeddingTable{head.p, head.type, c.hidden, c.vocab};
                 }());
    const Tensor* const lc_out_tensor = use_full_lc ? &t("dfly.lc_out") : nullptr;
    const bc::LogitCorrWeightFormat lc_out_fmt = [&] {
        if (!use_full_lc) return bc::LogitCorrWeightFormat::bf16;
        if (lc_out_tensor->type == strix::hy4::dfly::kGgmlInt4G128) return bc::LogitCorrWeightFormat::int4_g128;
        if (lc_out_tensor->type == 8U) return bc::LogitCorrWeightFormat::q8_0;
        if (lc_out_tensor->type == 30U) return bc::LogitCorrWeightFormat::bf16;
        throw std::runtime_error("hy4 dfly: unsupported dfly.lc_out tensor type for full-vocab LC");
    }();
    const std::uint32_t gwidth = bc::gather_width(df.traits);
    const HipEmbeddingTable embeddings{te.p, te.type, c.hidden, c.vocab};
    std::uint32_t prev = n != 0U ? prefix[n - 1U] : anchor;
    if (df.device_chain && !has_image) {
        *df.anchor_host = prev;
        check(hipMemcpyAsync(df.anchor_device, df.anchor_host, sizeof(std::uint32_t), hipMemcpyHostToDevice, s),
              "dfly anchor upload");
    }
    const auto run_lc_hidden_precompute = [&](const Tensor*& lc_ge, const Tensor*& lc_ue) {
        norm_rows(df.y, t("dfly.lc_hnorm").f(), h, k, vr.xn);
        const auto& lc_gh_w = t("dfly.lc_gate_h");
        const auto& lc_uh_w = t("dfly.lc_up_h");
        lc_ge = &t("dfly.lc_gate_e");
        lc_ue = &t("dfly.lc_up_e");
        if (lc_gh_w.type == 8U && lc_uh_w.type == 8U && h % 32U == 0U && df.traits.lc_ff % 4U == 0U &&
            iu4.sources.count(lc_gh_w.p) == 0U && iu4.sources.count(lc_uh_w.p) == 0U) {
            const std::array<strix::q8_rows::LinearGroupSegment, 2> segs{{
                {lc_gh_w.p, df.traits.lc_ff, df.lc_gh, df.traits.lc_ff, nullptr, false},
                {lc_uh_w.p, df.traits.lc_ff, df.lc_uh, df.traits.lc_ff, nullptr, false},
            }};
            strix::q8_rows::launch_linear_group_rows_f32(segs, h, vr.xn, k, s);
            check(hipGetLastError(), "dfly lc hidden-half group launch");
        } else {
            linear_vrows("dfly.lc_gate_h", vr.xn, h, df.traits.lc_ff, k, df.lc_gh, false);
            linear_vrows("dfly.lc_up_h", vr.xn, h, df.traits.lc_ff, k, df.lc_uh, false);
        }
    };
    const auto run_lc_slot_embed_and_lat = [&](std::uint32_t j, const Tensor* lc_ge, const Tensor* lc_ue) -> float {
        const float* yj = df.y + std::size_t{j} * h;
        if (df.device_chain && (j != 0U || !has_image)) {
            const std::uint32_t* tok_dev = j == 0U ? df.anchor_device : &df.picks_device[j - 1U].token;
            launch_hip_embedding_device_row(embeddings, HipActivationStorage::fp32, tok_dev, df.e, s);
        } else {
            launch_hip_embedding_rows(embeddings, HipActivationStorage::fp32, std::span<const std::uint32_t>(&prev, 1),
                                      df.e, c.hidden, s);
        }
        glu::launch_epilogue<glu::Round::bf16>(df.e, nullptr, h, h, df.e, s);
        if (j == 0U && has_image) splice_image_embeddings_range(img, &prev, p + n, 1U, 1U, df.e);
        const float slot_scale = df.lc_slot_scale.at(j);
        norm(df.e, t("dfly.lc_enorm").f(), h, c.rms_eps, df.cat);
        const float* gh_bias = df.lc_gh + std::size_t{j} * df.traits.lc_ff;
        const float* uh_bias = df.lc_uh + std::size_t{j} * df.traits.lc_ff;
        if (lc_ge->type == 8U && lc_ue->type == 8U && h % 32U == 0U && df.traits.lc_ff % 4U == 0U && store_epilogue &&
            iu4.sources.count(lc_ge->p) == 0U && iu4.sources.count(lc_ue->p) == 0U) {
            const std::array<strix::q8_rows::LinearGroupSegment, 2> segs{{
                {lc_ge->p, df.traits.lc_ff, df.g, df.traits.lc_ff, gh_bias, true},
                {lc_ue->p, df.traits.lc_ff, df.up, df.traits.lc_ff, uh_bias, true},
            }};
            strix::q8_rows::launch_linear_group_rows_f32(segs, h, df.cat, 1U, s);
            check(hipGetLastError(), "dfly lc embed-half group launch");
        } else {
            linear("dfly.lc_gate_e", df.cat, h, df.traits.lc_ff, df.g, true, gh_bias);
            linear("dfly.lc_up_e", df.cat, h, df.traits.lc_ff, df.up, true, uh_bias);
        }
        glu::launch_swiglu<glu::DeclaredExp, glu::Round::bf16>(df.g, df.up, df.traits.lc_ff, glu::no_clamp, df.act, s);
        linear("dfly.lc_down", df.act, df.traits.lc_ff, df.traits.lc_rank, df.lc_lat);
        if (confidence) {
            if (df.traits.confidence_with_lc) {
                bc::launch_concat_scaled_bf16(yj, df.lc_lat, slot_scale, h, df.traits.lc_rank, df.conf_in, s);
                check(hipGetLastError(), "dfly confidence concat launch");
                linear("dfly.confidence.weight", df.conf_in, bc::confidence_width(df.traits), 1U,
                       df.confidence_device + j, false);
            } else {
                linear("dfly.confidence.weight", yj, h, 1U, df.confidence_device + j, false);
            }
        }
        return slot_scale;
    };
    if (shard_lc) {
        // TP2 sharded DFly2 (STRIX_HY4_TP_DFLY_SHARD=1): split rank_head and lc_out across vocab halves
        // [0, vocab/2) on Rank 0 and [vocab/2, vocab) on Rank 1; exchange an 8 B FinitePick per slot so
        // both ranks obtain bitwise-identical full-vocab LC proposals with half the head/LC memory traffic.
        const htp::Range vocab_rows = share(c.vocab);
        const auto local_vocab = static_cast<std::uint32_t>(vocab_rows.count);
        const auto vocab_offset = static_cast<std::uint32_t>(vocab_rows.first);
        const std::uint8_t* const rank_head_ptr = df.rank_head + row_bytes(8U, h) * vocab_rows.first;
        const std::size_t lc_row_bytes = bc::lc_out_row_bytes(lc_out_fmt, df.traits.lc_rank);
        if (lc_out_tensor->bytes != lc_row_bytes * c.vocab)
            throw std::runtime_error("hy4 dfly: unexpected dfly.lc_out byte size for sharded full-vocab LC");
        const std::uint8_t* const lc_out_ptr = lc_out_tensor->p + lc_row_bytes * vocab_rows.first;
        const Tensor* lc_ge = &t("dfly.lc_gate_e");
        const Tensor* lc_ue = &t("dfly.lc_up_e");
        const std::size_t post_stage = 3U * std::size_t{df.layers};
        const auto launch_slot_pick = [&](std::uint32_t j) {
            const float slot_scale = run_lc_slot_embed_and_lat(j, lc_ge, lc_ue);
            bc::launch_full_vocab_logit_correction_pick(
                vr.logits + std::size_t{j} * local_vocab, lc_out_ptr, lc_out_fmt, df.lc_lat, slot_scale, local_vocab,
                vocab_offset, df.traits.lc_rank, df.lc_partials, tp.pick + std::size_t{tp.rank} * 2U, s);
            check(hipGetLastError(), "dfly sharded full-vocab logit correction pick");
        };
        run_df_stage(post_stage, [&] {
            norm_rows(df.x + row0_off, t("dfly.final_norm").f(), h, k, df.y);
            linear_vrows_w(rank_head_ptr, 8U, df.y, h, local_vocab, k, vr.logits, false, nullptr);
            run_lc_hidden_precompute(lc_ge, lc_ue);
            launch_slot_pick(0U);
        });
        strix::xport::tp_join_exec::swap(tp.gather, s, tp.pick, 2U * sizeof(float), 2U * sizeof(float), tp.calls,
                                         k > 1U ? 2U * sizeof(float) : 0U);
        for (std::uint32_t j = 1U; j < k; ++j) {
            run_df_stage(post_stage + std::size_t{j}, [&] {
                hipLaunchKernelGGL(
                    HIP_KERNEL_NAME(strix::core::tp_join::tp_pick_join_rows_finite_kernel<strix::HipGreedyRowsReply>),
                    dim3(1U), dim3(64U), 0U, s, tp.pick, 2U, 2U, 1U, df.picks_device + (j - 1U));
                check(hipGetLastError(), "dfly sharded full-lc pick join");
                launch_slot_pick(j);
            });
            strix::xport::tp_join_exec::swap(tp.gather, s, tp.pick, 2U * sizeof(float), 2U * sizeof(float), tp.calls,
                                             (j + 1U < k) ? 2U * sizeof(float) : 0U);
        }
        run_df_stage(post_stage + std::size_t{k}, [&] {
            hipLaunchKernelGGL(
                HIP_KERNEL_NAME(strix::core::tp_join::tp_pick_join_rows_finite_kernel<strix::HipGreedyRowsReply>),
                dim3(1U), dim3(64U), 0U, s, tp.pick, 2U, 2U, 1U, df.picks_device + (k - 1U));
            check(hipGetLastError(), "dfly sharded full-lc pick join");
        });
    } else {
    const auto run_post_trunk_and_chain = [&] {
        norm_rows(df.x + row0_off, t("dfly.final_norm").f(), h, k, df.y);
        linear_vrows_w(df.rank_head, 8U, df.y, h, c.vocab, k, vr.logits, false, nullptr);  // base logits once (1..k rows)
        if (!use_full_lc) {
            if (df.device_chain) {
                // Select top-K candidates per slot directly on GPU (eliminates D2H logits copy, mid-block sync, and CPU heap).
                strix::core::enqueue_topk_candidates_f32(vr.logits, k, c.vocab, eff_cand, df.ids_device, s);
                check(hipGetLastError(), "dfly device topk candidates");
            } else {
                check(hipMemcpyAsync(df.logits_host, vr.logits, std::size_t{k} * c.vocab * sizeof(float), hipMemcpyDeviceToHost, s), "dfly logits");
                check(hipStreamSynchronize(s), "dfly logits sync");
            }
        }
        // Precompute the hidden-half projections W_h @ lc_hnorm(y_0..y_{k-1}) ONCE for all k slots in FP32, so the
        // per-slot autoregressive loop only streams the embedding half W_e (resident in the 32 MB MALL).
        const Tensor* lc_ge = nullptr;
        const Tensor* lc_ue = nullptr;
        if (logit_corr) run_lc_hidden_precompute(lc_ge, lc_ue);
        // Per-slot autoregressive correction chain driven by df.traits:
        //   - hidden_residual (v4.0): y_j' = bf(y_j + C(y_j, E(prev))), gather full LM head [cand][h], score head . y_j'
        //   - logit_low_rank (v4.1, full_lc): fused full-vocab argmax_i(base[i] + slot_scale[j] * bf(lc_out[i] . r_j))
        //   - logit_low_rank (v4.1, rollback STRIX_HY4_DFLY_FULL_LC=0): cand=256 gather + combine + indexed greedy
        for (std::uint32_t j = 0; j < k; ++j) {
            const float* score_vec = nullptr;
            float slot_scale = 1.0F;
            if (logit_corr) {
                slot_scale = run_lc_slot_embed_and_lat(j, lc_ge, lc_ue);
                score_vec = df.lc_lat;
            } else {
                const float* yj = df.y + std::size_t{j} * h;
                if (df.device_chain && (j != 0U || !has_image)) {
                    const std::uint32_t* tok_dev = j == 0U ? df.anchor_device : &df.picks_device[j - 1U].token;
                    launch_hip_embedding_device_row(embeddings, HipActivationStorage::fp32, tok_dev, df.e, s);
                } else {
                    launch_hip_embedding_rows(embeddings, HipActivationStorage::fp32, std::span<const std::uint32_t>(&prev, 1),
                                              df.e, c.hidden, s);
                }
                glu::launch_epilogue<glu::Round::bf16>(df.e, nullptr, h, h, df.e, s);
                if (j == 0U && has_image) splice_image_embeddings_range(img, &prev, p + n, 1U, 1U, df.e);
                norm(yj, t("dfly.hc_hnorm").f(), h, c.rms_eps, df.cat);
                norm(df.e, t("dfly.hc_enorm").f(), h, c.rms_eps, df.cat + h);
                linear("dfly.hc_gate", df.cat, 2U * h, h, df.g);
                linear("dfly.hc_up", df.cat, 2U * h, h, df.up);
                glu::launch_swiglu<glu::DeclaredExp, glu::Round::bf16>(df.g, df.up, h, glu::no_clamp, df.act, s);
                linear("dfly.hc_down", df.act, h, h, df.hc);
                glu::launch_epilogue<glu::Round::bf16>(df.hc, yj, h, h, df.hc, s);       // y_j' = bf(y_j + C)
                score_vec = df.hc;
                if (confidence) linear("dfly.confidence.weight", df.hc, h, 1U, df.confidence_device + j, false);
            }

            if (use_full_lc) {
                bc::launch_full_vocab_logit_correction_argmax(
                    vr.logits + std::size_t{j} * c.vocab, lc_out_tensor->p, lc_out_fmt, df.lc_lat, slot_scale, c.vocab,
                    df.traits.lc_rank, df.lc_partials, df.picks_device + j, s);
                check(hipGetLastError(), "dfly full-vocab logit correction argmax");
                if (df.device_chain) continue;
                check(hipMemcpyAsync(df.picks_host + j, df.picks_device + j, sizeof(HipGreedyRowsReply),
                                     hipMemcpyDeviceToHost, s), "dfly full-lc pick");
                check(hipStreamSynchronize(s), "dfly full-lc pick sync");
                if (df.picks_host[j].status != 0U) throw std::runtime_error("hy4 dfly: non-finite full-vocab LC scores");
                prev = df.picks_host[j].token;
                out[j] = prev;
                continue;
            }

            const auto offset = std::size_t{j} * eff_cand;
            if (df.device_chain) {
                launch_hip_embedding_device_rows(gather_table, HipActivationStorage::bf16, df.ids_device + offset, eff_cand,
                                                 df.cand_rows, gwidth, s);
            } else {
                const std::span<const float> base_row(df.logits_host + std::size_t{j} * c.vocab, c.vocab);
                bc::select_top_candidates(base_row, eff_cand, df.cand_ids);
                launch_hip_embedding_rows(gather_table, HipActivationStorage::bf16, df.cand_ids, df.cand_rows, gwidth, s);
            }
            HipDenseRowsView v;
            v.x = score_vec;
            v.input = HipActivationStorage::fp32;
            v.weights = df.cand_rows;
            v.ggml_type = 30U;
            v.width = gwidth;
            v.outputs = eff_cand;
            v.out = df.scores;
            launch_hip_dense_rows(v, s);
            if (df.device_chain) {
                if (logit_corr) {
                    bc::launch_logit_correction_combine_bf16(vr.logits + std::size_t{j} * c.vocab, df.ids_device + offset,
                                                             df.scores, slot_scale, c.vocab, eff_cand, df.scores, s);
                    check(hipGetLastError(), "dfly logit correction combine");
                }
                enqueue_hip_indexed_greedy(df.scores, df.ids_device + offset, eff_cand, df.picks_device + j, s);
                continue;
            }
            check(hipMemcpyAsync(df.scores_host, df.scores, std::size_t{eff_cand} * sizeof(float), hipMemcpyDeviceToHost, s), "dfly scores");
            check(hipStreamSynchronize(s), "dfly scores sync");
            if (logit_corr) {
                const std::span<const float> base_row(df.logits_host + std::size_t{j} * c.vocab, c.vocab);
                prev = bc::pick_logit_corrected_candidate(df.cand_ids, base_row, std::span<const float>(df.scores_host, eff_cand),
                                                          slot_scale);
            } else {
                prev = bc::pick_best_candidate(df.cand_ids, std::span<const float>(df.scores_host, eff_cand));
            }
            out[j] = prev;
        }
    };
    run_df_stage(3U * std::size_t{df.layers}, run_post_trunk_and_chain);
    }
    if (confidence) {
        check(hipMemcpyAsync(df.confidence_host, df.confidence_device, std::size_t{k} * sizeof(float),
                             hipMemcpyDeviceToHost, s), "dfly confidence");
        if (!df.device_chain) check(hipStreamSynchronize(s), "dfly confidence sync");
    }
    if (df.device_chain) {
        check(hipMemcpyAsync(df.picks_host, df.picks_device, std::size_t{k} * sizeof(HipGreedyRowsReply),
                             hipMemcpyDeviceToHost, s), "dfly picks");
        check(hipStreamSynchronize(s), "dfly picks sync");
        for (std::uint32_t j = 0; j < k; ++j) {
            if (df.picks_host[j].status != 0U) throw std::runtime_error("hy4 dfly: non-finite candidate scores");
            out[j] = df.picks_host[j].token;
        }
    }
    if (confidence) {
        for (std::uint32_t j = 0; j < k; ++j)
            confidence[j] = bc::confidence_probability(df.confidence_host[j], df.confidence_bias);
    }
    ++df.blocks;
    df.ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}
