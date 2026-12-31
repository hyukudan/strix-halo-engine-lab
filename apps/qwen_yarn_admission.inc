// Included inside strix::decode_cli after the native resolver helpers.
// Classify code paths, not default values or environment provenance. New items
// fail closed until their rotary sites have been audited against the B3 inventory.
enum class YarnEnvironmentPath { no_rotary, b3_rotary, uncovered_rotary };
inline YarnEnvironmentPath yarn_environment_path(qpf2k::Item item) {
    using enum qpf2k::Item;
    switch (item) {
    case qsa: case qsa_mask: case norm_group:
        // hip_indexed_attention_launcher.hip:5768-5825,5885-5890,5993-6020;
        // hip_qsa_prefill_batch.inc:193-220 (batched table/norm/pool).
        return YarnEnvironmentPath::b3_rotary;
    case sched: case dense: case gdn: case gdn_gates_batch:
    case hc: case hc_mask: case hc_output3: case hc_output3_band: case hc_lowband:
    case moe_da16: case moe_route: case ple_reclaim: case dense_rows: case pipe:
    case attend_batch: case score_park: case index_rows: case cohort_lean:
    case rows_lean: case dispatch_fuse:
    // Audited at the 86e169e1 merge: score_rows re-tiles the stage-batch scorer over
    // already-rotated pooled keys (hip_qsa_prefill_flash.inc:25-43); ple_batch, shared_pre,
    // moe_mc, moe_hdr and moe_xor64 are PLE, shared-expert and MoE projections. None adds rotary work.
    case score_rows: case ple_batch: case shared_pre: case moe_mc: case moe_hdr: case moe_xor64:
        return YarnEnvironmentPath::no_rotary;
    }
    return YarnEnvironmentPath::uncovered_rotary;
}
// Explicit controls outside the qpf2k items, one row per variable. nonrotary rows were audited when
// admitted (comments below); off_switch rows select an existing exact alternative that adds no rotary
// site; diagnostic rows only time or print on the host; refused rows change arithmetic or are not
// audited for YaRN and refuse with their reason. Unlisted variables refuse by name.
enum class YarnEnvironmentClass { nonrotary, off_switch, diagnostic, refused };
struct YarnEnvironmentRule {
    std::string_view name;
    YarnEnvironmentClass kind;
    std::string_view values; // accepted values separated by '|'; empty accepts any value
    std::string_view why = {};
};
inline constexpr std::array yarn_environment_rules{
    // The TURBO namespace separates cache keys without changing rotary work.
    YarnEnvironmentRule{::strix::profile::turbo::kCacheNamespaceEnv, YarnEnvironmentClass::nonrotary, ""},
    // Bundle scheduling and projection controls add no rotary work.
    // Route validation separately excludes unqualified MTP arithmetic.
    YarnEnvironmentRule{"STRIX_QPF2K_T16K", YarnEnvironmentClass::nonrotary, ""},
    YarnEnvironmentRule{"STRIX_QPF2K_T16K_SINGLE_PASS", YarnEnvironmentClass::nonrotary, "0|1"},
    YarnEnvironmentRule{"STRIX_PROMPT_TILE_MAX", YarnEnvironmentClass::off_switch, "0"},
    YarnEnvironmentRule{"STRIX_QPF2K_INDEX_BATCH", YarnEnvironmentClass::nonrotary, ""},
    YarnEnvironmentRule{"STRIX_QPF2K_EARLY_SETUP", YarnEnvironmentClass::nonrotary, ""},
    YarnEnvironmentRule{"STRIX_EAGER_CODE_LOAD", YarnEnvironmentClass::nonrotary, ""},
    YarnEnvironmentRule{"HIP_ENABLE_DEFERRED_LOADING", YarnEnvironmentClass::nonrotary, ""},
    YarnEnvironmentRule{"STRIX_PREFILL_INDEX_PROJ_WMMA", YarnEnvironmentClass::nonrotary, ""},
    YarnEnvironmentRule{"STRIX_PREFILL_INDEX_SCORE_WMMA", YarnEnvironmentClass::nonrotary, ""},
    // Paired index-score schedule: same score bits as the single schedule (docs/engine/prefill/index-score-wmma.md).
    YarnEnvironmentRule{"STRIX_QSA_INDEX_PAIRED", YarnEnvironmentClass::nonrotary, "0|1"},
    // Block-tiled attend KV image with BF16 V: the staged K and V tiles of the row source
    // (docs/engine/prefill/qsa-attend-kv-tiled.md). The stored keys are read after rotation, as the row source reads them.
    YarnEnvironmentRule{"STRIX_QSA_ATTEND_KV_TILED", YarnEnvironmentClass::nonrotary, "0|1"},
    // Candidate ON paths have not been audited for YaRN; OFF preserves existing arithmetic.
    YarnEnvironmentRule{"STRIX_PREFILL_PLE_ROWS_F16", YarnEnvironmentClass::off_switch, "0"},
    YarnEnvironmentRule{"STRIX_PREFILL_GDN_GATES_F16", YarnEnvironmentClass::off_switch, "0"},
    // STRIX_QWEN_ALLON (include/strix/qwen_allon.hpp) only fills the per-lever variables that are still unset, before
    // main; it has no execution effect of its own. Each variable it exports is classified by its own row, so a lever
    // this table refuses is named in the refusal instead of the profile switch.
    YarnEnvironmentRule{"STRIX_HIP_CATALOGUE_STEP", YarnEnvironmentClass::nonrotary, "0|1"},
    YarnEnvironmentRule{"STRIX_HC_LOADS_AHEAD", YarnEnvironmentClass::nonrotary, "0|1"},
    YarnEnvironmentRule{"STRIX_MOE_WAVE_AHEAD", YarnEnvironmentClass::nonrotary, "0|1"},
    YarnEnvironmentRule{"STRIX_QWEN_ALLON", YarnEnvironmentClass::nonrotary, "0|1|exact|fast"},
    // ---- levers admitted after a rotary-site audit (qwen/yarn-levers) ----
    // Q4_K routed MoE direct-B fragments (STRIX_QPF2K_MOE_DIRECT_B): prepared planes from the mapped file and a different B-operand read (src/hip_moe_direct_b.inc);
    // routed experts hold no rotary work. Its route policy admits plain YaRN prefill only (apps/qwen_moe_direct_b.hpp), never the MTP verifier windows.
    YarnEnvironmentRule{"STRIX_QPF2K_MOE_DIRECT_B", YarnEnvironmentClass::nonrotary, "0|1"},
    YarnEnvironmentRule{"STRIX_QPF2K_GLU_PAIR", YarnEnvironmentClass::nonrotary, "0|1|2"},
    // OFF arms of levers this route does not admit, so a leave-one-out arm of the composition profile (STRIX_QWEN_ALLON=1 STRIX_X=0) is not itself refused.
    // STRIX_PREFILL_MOE_ROUTE_I8: FAST storage that needs the BF16 route; not qualified for YaRN.
    // STRIX_QPF2K_QSA_UNION_CAP: FAST pruning of the selected set (changes attention). STRIX_QPF2K_QSA_UNION_STATS: device-side counters not audited for YaRN.
    YarnEnvironmentRule{"STRIX_PREFILL_MOE_ROUTE_I8", YarnEnvironmentClass::off_switch, "0"},
    YarnEnvironmentRule{"STRIX_QPF2K_QSA_UNION_CAP", YarnEnvironmentClass::off_switch, "0"},
    YarnEnvironmentRule{"STRIX_QPF2K_QSA_UNION_STATS", YarnEnvironmentClass::off_switch, "0"},
    // MTP device handoff (STRIX_MTP_DEVICE_HANDOFF) is read by the MTP cycle only (src/hip_mtp_greedy_runtime.hip:26), so on the plain serial route it is
    // inert and admitted; yarn_mtp_environment_refusal refuses "1" with --mtp until the YaRN reader-ticket lifetime across its deferred completion is audited.
    YarnEnvironmentRule{"STRIX_MTP_DEVICE_HANDOFF", YarnEnvironmentClass::nonrotary, "0|1"},
    YarnEnvironmentRule{"STRIX_MTP_WINDOW_GRAPH", YarnEnvironmentClass::nonrotary, "0|1"},
    // --no-graph exports these two with the window graph switch above (apps/hip_decode_options.cpp). OFF keeps the
    // eager launches of the cohort acceptance and of the block drafter; neither graph was audited for YaRN, so only
    // the restoration is admitted.
    YarnEnvironmentRule{"STRIX_MTP_COHORT_ACCEPT_GRAPH", YarnEnvironmentClass::off_switch, "0"},
    YarnEnvironmentRule{"STRIX_DFLASH_GRAPH", YarnEnvironmentClass::off_switch, "0"},
    // Sliding draft windows and bounded prefix reuse require their own rotary state qualification.
    YarnEnvironmentRule{"STRIX_DFLASH_TAP_RING", YarnEnvironmentClass::off_switch, "0"},
    YarnEnvironmentRule{"STRIX_DFLASH_TAP_BATCH", YarnEnvironmentClass::off_switch, "0"},
    YarnEnvironmentRule{"STRIX_DFLASH_TAP_TAIL", YarnEnvironmentClass::off_switch, "0"},
    YarnEnvironmentRule{"STRIX_DFLASH_SURVIVAL_FEEDBACK", YarnEnvironmentClass::off_switch, "0"},
    YarnEnvironmentRule{"STRIX_MTP_SURVIVAL_FEEDBACK", YarnEnvironmentClass::off_switch, "0"},
    YarnEnvironmentRule{"STRIX_PREFIX_CACHE_REPLAY_TAIL", YarnEnvironmentClass::off_switch, "0"},
    YarnEnvironmentRule{"STRIX_MTP_RESIDENT_WINDOW", YarnEnvironmentClass::nonrotary, "0|1"},
    YarnEnvironmentRule{"STRIX_MTP_DEVICE_ACCEPT", YarnEnvironmentClass::nonrotary, "0|1"},
    YarnEnvironmentRule{"STRIX_MTP_CONTINUATION", YarnEnvironmentClass::nonrotary, "0|1"},
    YarnEnvironmentRule{"STRIX_MTP_HISTORY_COPY", YarnEnvironmentClass::nonrotary, "off|gpu"},
    // Serving prompt-group size by load (STRIX_PROMPT_BATCH_AUTO) and sampled MTP acceptance (STRIX_MTP_SAMPLED_ACCEPT): both are inert on this route.
    // yarn_route_refusal refuses HTTP serving and MTP sampling before either reader runs, so the variables choose nothing and the composition profile
    // can export them (the sampled reader accepts rejection or coupled, src/token_sampling.cpp:68).
    YarnEnvironmentRule{"STRIX_PROMPT_BATCH_AUTO", YarnEnvironmentClass::nonrotary, "0|1"},
    YarnEnvironmentRule{"STRIX_MTP_SAMPLED_ACCEPT", YarnEnvironmentClass::nonrotary, "rejection|coupled"},
    // QSA KV pair loader (STRIX_QSA_FAST_KV_PAIR): the fused union attend loads two adjacent tiles' key/value images once
    // (src/hip_qsa_fast_prefill_kv_pair.inc, src/hip_indexed_attention_launcher.hip:6087). It reads keys and queries that the table-bound norm/RoPE
    // launches already rotated (the rotary sites of the QSA group are listed in yarn_environment_path); the attend files carry no rotary token.
    YarnEnvironmentRule{"STRIX_QSA_FAST_KV_PAIR", YarnEnvironmentClass::nonrotary, "0|1"},
    // One softmax per wave pair in the occ attend (STRIX_QSA_ATTEND_SHARED_SOFTMAX, src/attn_core/selected_flash_prefill.hpp): it reads the same
    // rotated keys and queries as the default attend and changes no value (bitwise); no rotary token.
    YarnEnvironmentRule{"STRIX_QSA_ATTEND_SHARED_SOFTMAX", YarnEnvironmentClass::nonrotary, "0|1"},
    // MoE 64x64 register tile (STRIX_QPF2K_MOE_TILE64, its own arm: declined while the tier split is active, src/hip_moe_prefill_tile64.inc:332);
    // routed experts hold no rotary work.
    YarnEnvironmentRule{"STRIX_QPF2K_MOE_TILE64", YarnEnvironmentClass::nonrotary, "0|1"},
    // MoE down LDS epilogue (STRIX_QPF2K_MOE_DOWN_LDS_EPI): LDS-backed vector stores of the routed down projection (src/hip_moe_prefill_tiers.inc:37);
    // no rotary work.
    YarnEnvironmentRule{"STRIX_QPF2K_MOE_DOWN_LDS_EPI", YarnEnvironmentClass::nonrotary, "0|1"},
    // MoE narrow tiers (STRIX_QPF2K_MOE_TIERS, 1 = split, 2 = compact XOR): routed MoE tile selection inside the 3-CTA LDS budget
    // (src/hip_moe_prefill_tiers.inc:22); routed experts hold no rotary work.
    YarnEnvironmentRule{"STRIX_QPF2K_MOE_TIERS", YarnEnvironmentClass::nonrotary, "0|1|2"},
    // HC inverse reuse (STRIX_QPF2K_HC_OUT16_INVERSE_REUSE, needs the recompute and OUT16): only the epilogue visit order and the inverse fetch differ
    // (src/hip_qpf2k_hc_inverse_reuse.inc); matrix and prefetch are unchanged and the file has no rotary site.
    YarnEnvironmentRule{"STRIX_QPF2K_HC_OUT16_INVERSE_REUSE", YarnEnvironmentClass::nonrotary, "0|1"},
    // HC normalized recompute (STRIX_QPF2K_HC_RECOMPUTE_NORM): the consumers of the HC output recompute the normalized rows from stored inverses
    // (src/hip_qpf2k_hc.inc:36); byte-identical to the stored rows and no rotary work in the HC fold kernels.
    YarnEnvironmentRule{"STRIX_QPF2K_HC_RECOMPUTE_NORM", YarnEnvironmentClass::nonrotary, "0|1"},
    // PLE shared input panel (STRIX_QPF2K_PLE_TILE): one packed input panel feeds the key and value projections; the sites and weight packs
    // are those of the original transaction (src/hip_ple_rows_site.inc, include/strix/ple_projection_tile.hpp). PLE projections hold no rotary work.
    YarnEnvironmentRule{"STRIX_QPF2K_PLE_TILE", YarnEnvironmentClass::nonrotary, "0|1"},
    // Operational policies add no rotary work. Prefix policy uses the
    // shared parser (validates the value and applies CLI precedence);
    // serving tile/unit controls cannot execute here because the route
    // guard separately bounds explicit MTP and refuses caching and HTTP.
    YarnEnvironmentRule{"STRIX_PREFIX_BATCH_CERT", YarnEnvironmentClass::nonrotary, ""},
    YarnEnvironmentRule{"STRIX_SERVE_PREFILL", YarnEnvironmentClass::nonrotary, ""},
    YarnEnvironmentRule{"STRIX_SERVE_ROUTE", YarnEnvironmentClass::nonrotary, ""},
    YarnEnvironmentRule{"STRIX_SERVE_PREFILL_ORG", YarnEnvironmentClass::nonrotary, ""},
    YarnEnvironmentRule{"STRIX_SERVE_T16K", YarnEnvironmentClass::nonrotary, ""},
    YarnEnvironmentRule{"STRIX_SERVE_FP16_MTP", YarnEnvironmentClass::nonrotary, ""},
    YarnEnvironmentRule{"STRIX_BATCH_PROMPT_SMALL", YarnEnvironmentClass::nonrotary, ""},
    YarnEnvironmentRule{"STRIX_PREFIX_CACHE_INFLIGHT", YarnEnvironmentClass::nonrotary, ""},
    YarnEnvironmentRule{"STRIX_PREFIX_CACHE_DISK", YarnEnvironmentClass::nonrotary, ""},
    YarnEnvironmentRule{"STRIX_PREFIX_CACHE_DURABLE", YarnEnvironmentClass::nonrotary, ""},
    YarnEnvironmentRule{"STRIX_PREFIX_FAIR_RECLAIM_IDLE", YarnEnvironmentClass::nonrotary, ""},
    YarnEnvironmentRule{"STRIX_PREFILL_EXACT_FP16", YarnEnvironmentClass::nonrotary, ""},
    YarnEnvironmentRule{"STRIX_PREFILL_HC_OUTPUT_WMMA", YarnEnvironmentClass::nonrotary, ""},
    YarnEnvironmentRule{"STRIX_PREFILL_PROMPT_PACKET", YarnEnvironmentClass::nonrotary, ""},
    YarnEnvironmentRule{"STRIX_PREFILL_MOE_BF16_CODE", YarnEnvironmentClass::nonrotary, ""},
    YarnEnvironmentRule{"STRIX_PREFILL_MOE_KQUANT_BF16_ACTIVATION", YarnEnvironmentClass::off_switch, "0"},
    YarnEnvironmentRule{"STRIX_PREFILL_MOE_BF16_CODE_TILE_128", YarnEnvironmentClass::nonrotary, "0|1"},
    YarnEnvironmentRule{"STRIX_PREFILL_MOE_BF16_CODE_PERSISTENT", YarnEnvironmentClass::nonrotary, "0|1"},
    YarnEnvironmentRule{"STRIX_PREFILL_MOE_BF16_CODE_ACTIVATION", YarnEnvironmentClass::nonrotary, "0|1"},
    YarnEnvironmentRule{"STRIX_QWEN_CAPABILITY_PROMPT_F16", YarnEnvironmentClass::nonrotary, ""},
    YarnEnvironmentRule{"STRIX_PREFILL_Q8_BF16", YarnEnvironmentClass::nonrotary, ""},
    YarnEnvironmentRule{"STRIX_PREFILL_Q8_BF16_EPOCH", YarnEnvironmentClass::nonrotary, "0|1"},
    YarnEnvironmentRule{"STRIX_PREFILL_QSA_ATTEND_TR8", YarnEnvironmentClass::off_switch, "0"},
    YarnEnvironmentRule{"STRIX_PREFILL_QSA_KV_F16V", YarnEnvironmentClass::off_switch, "0"},
    YarnEnvironmentRule{"STRIX_PREFILL_QSA_EIGHT_HEADS", YarnEnvironmentClass::off_switch, "0"},
    YarnEnvironmentRule{"STRIX_PREFILL_GDN_SCAN_HISTORY", YarnEnvironmentClass::nonrotary, "0|1"},
    YarnEnvironmentRule{"STRIX_PREFILL_HC_NEXT_INJECT", YarnEnvironmentClass::nonrotary, "0|1"},
    YarnEnvironmentRule{"STRIX_PREFILL_PLE_DEDUP_IQ4", YarnEnvironmentClass::nonrotary, "0|1"},
    YarnEnvironmentRule{"STRIX_PREFILL_PLE_RAW_GPU", YarnEnvironmentClass::nonrotary, "0|1"},
    YarnEnvironmentRule{"STRIX_PREFILL_HC_DOWN_I8", YarnEnvironmentClass::nonrotary, ""},
    YarnEnvironmentRule{"STRIX_PREFILL_HC_INJECT_NORM", YarnEnvironmentClass::nonrotary, ""},
    YarnEnvironmentRule{"STRIX_PREFILL_TAIL_MASK32", YarnEnvironmentClass::nonrotary, ""},
    // These controls perform no rotation. MOE_DEFAULTED is a two-bit
    // provenance mask (0..3), not a boolean execution feature.
    YarnEnvironmentRule{"STRIX_QPF2K_MOE_DEFAULTED", YarnEnvironmentClass::nonrotary, ""},
    YarnEnvironmentRule{"STRIX_QPF2K_DEFAULTS", YarnEnvironmentClass::nonrotary, ""},
    YarnEnvironmentRule{"STRIX_PREFILL_F16", YarnEnvironmentClass::nonrotary, ""},
    // No rotary: DA16 certificate down (src/moe_core/hip_moe_prefill_da16.inc:140;
    // src/moe_core/hip_moe_da16_down_body.inc:103-104) only rounds route-dot storage;
    // scalar/vector merge/commit (src/hip_moe_experts_launcher.hip:2768,2773;
    // src/hip_moe_prefill_commit.inc:18,71,115-117) only widens it before FMA.
    // Match the candidate parser: empty or any 0-prefix is OFF, all other
    // nonempty values are ON. Its writer/reader/controller guards still apply.
    YarnEnvironmentRule{"STRIX_QPF2K_MOE_ROUTE_BF16", YarnEnvironmentClass::nonrotary, ""},
    // No rotary: the chunked GDN prefill route (src/hip_gdn_fp16_chunk.inc) replaces conv, recurrence and gated
    // norm of linear-attention layers only; RoPE lives in the QSA layers it does not touch.
    YarnEnvironmentRule{"STRIX_QPF2K_GDN_FP16_CHUNK", YarnEnvironmentClass::nonrotary, ""},
    // Serial decode pool controls: the pool's only rotary site is block_pool_kernel under with_qwen_rotary
    // (qsa_decode_pool_scores, bound to the table by bind_qwen_pool); the self-check re-derives the scores with
    // block_score_kernel from the same table; selection and key storage perform no rotation. The fused maxima and the
    // decode attention score only reorganize the launches of already-rotated keys and queries.
    YarnEnvironmentRule{"STRIX_QSA_DECODE_POOL", YarnEnvironmentClass::nonrotary, ""},
    YarnEnvironmentRule{"STRIX_QSA_DECODE_POOL_CHECK", YarnEnvironmentClass::nonrotary, ""},
    YarnEnvironmentRule{"STRIX_QSA_DECODE_POOL_BF16", YarnEnvironmentClass::nonrotary, ""},
    YarnEnvironmentRule{"STRIX_QWEN_ROUTER_BF16", YarnEnvironmentClass::nonrotary, "0|1"},
    YarnEnvironmentRule{"STRIX_Q6P", YarnEnvironmentClass::nonrotary, "0|1"},
    // Load-time Q6P32 copies of dense decode weights: weight values only, no rotation.
    YarnEnvironmentRule{"STRIX_QWEN_DECODE_Q6P", YarnEnvironmentClass::nonrotary, "0|1"},
    YarnEnvironmentRule{"STRIX_QWEN_DECODE_Q4", YarnEnvironmentClass::off_switch, "0"},
    YarnEnvironmentRule{"STRIX_QWEN_DECODE_Q4_TAP_DIR", YarnEnvironmentClass::refused, "",
        "decode Q4 calibration taps run eager native Q8_0 serial decode only"},
    YarnEnvironmentRule{"STRIX_QSA_DECODE_SELECT", YarnEnvironmentClass::nonrotary, ""},
    YarnEnvironmentRule{"STRIX_QSA_DECODE_FUSED_MAXIMA", YarnEnvironmentClass::nonrotary, ""},
    YarnEnvironmentRule{"STRIX_QSA_DECODE_ATTN_V2", YarnEnvironmentClass::nonrotary, ""},
    YarnEnvironmentRule{"STRIX_QSA_DECODE_VALUE_V2", YarnEnvironmentClass::nonrotary, ""},
    // R1 GDN preparation has no rotary arithmetic; QSA norm/RoPE is unchanged.
    YarnEnvironmentRule{"STRIX_QWEN_DECODE_FUSE", YarnEnvironmentClass::nonrotary, "0|1"},
    // Serial MoE glue launches (clear, route checks, quantizer, merge, scan, commit, status) perform no rotation.
    YarnEnvironmentRule{"STRIX_MOE_ROUTE_VALIDATE_FUSED", YarnEnvironmentClass::nonrotary, ""},
    YarnEnvironmentRule{"STRIX_MOE_R1_GLUE_FUSE", YarnEnvironmentClass::nonrotary, ""},
    // Last-layer cache-only QSA step (strix/qsa_cache_only.hpp): its only rotary site is the k norm/rope of the
    // full step (norm_rope group/wave/per-set kernels under with_qwen_rotary) with the q / index-query heads left out.
    YarnEnvironmentRule{"STRIX_QSA_CACHE_ONLY", YarnEnvironmentClass::nonrotary, ""},
    // Opt-in forms of that same cache-only step (the terminal-row cone launches it on a row prefix; the query skip
    // names the q / index-query projections it may leave out): the same k norm/rope site, classified like the step.
    YarnEnvironmentRule{"STRIX_QSA_FINAL_CONE", YarnEnvironmentClass::nonrotary, "0|1"},
    YarnEnvironmentRule{"STRIX_QSA_CACHE_ONLY_SKIP_Q", YarnEnvironmentClass::nonrotary, "0|1"},
    // Compact tiled-prefill memory controls choose where scores, maxima, rounded output images and terminal logits live; the score ring and
    // stage split reuse the same table-bound norm/RoPE, pool and scorer launches, so they add no rotary site.
    YarnEnvironmentRule{"STRIX_QPF2K_COMPACT_IMAGES", YarnEnvironmentClass::nonrotary, ""},
    YarnEnvironmentRule{"STRIX_QPF2K_COMPACT_INPUTS", YarnEnvironmentClass::nonrotary, ""},
    YarnEnvironmentRule{"STRIX_GDN_PREFILL_BF16_WORKSPACE", YarnEnvironmentClass::nonrotary, ""},
    // The fused launcher declines YaRN and keeps the table-bound norm and append.
    YarnEnvironmentRule{"STRIX_QSA_NORM_APPEND", YarnEnvironmentClass::nonrotary, ""},
    YarnEnvironmentRule{"STRIX_CTX_EXACT_MEMORY", YarnEnvironmentClass::nonrotary, ""},
    YarnEnvironmentRule{"STRIX_QSA_SCORE_RING", YarnEnvironmentClass::nonrotary, ""},
    YarnEnvironmentRule{"STRIX_QSA_SCORE_RING_ROWS", YarnEnvironmentClass::nonrotary, ""},
    YarnEnvironmentRule{"STRIX_TERMINAL_LOGITS_ARENA", YarnEnvironmentClass::nonrotary, ""},
    // Closed controls for the audited single-request greedy route. Values
    // are checked here, including inherited Linux environment diagnostics.
    YarnEnvironmentRule{"STRIX_PROMPT_STATE_DIGEST", YarnEnvironmentClass::nonrotary, "0|1"},
    YarnEnvironmentRule{"STRIX_PREFIX_CACHE_DIGEST", YarnEnvironmentClass::nonrotary, "0|1"},
    YarnEnvironmentRule{"STRIX_PREFIX_CACHE_DIGEST_COMPONENTS", YarnEnvironmentClass::nonrotary, "0|1"},
    YarnEnvironmentRule{"STRIX_FINAL_STATE_DIGEST", YarnEnvironmentClass::nonrotary, "0|1"},
    // Test producer for RTX state import: copies the committed prompt state at a prompt-unit boundary (path, position);
    // it adds no rotary site and leaves the continuation's arithmetic unchanged.
    YarnEnvironmentRule{"STRIX_RTX_EXPORT_STATE", YarnEnvironmentClass::nonrotary, ""},
    YarnEnvironmentRule{"STRIX_RTX_EXPORT_POSITION", YarnEnvironmentClass::nonrotary, ""},
    YarnEnvironmentRule{"STRIX_RELEASE_EVENTS", YarnEnvironmentClass::diagnostic, "0|1"},
    YarnEnvironmentRule{"STRIX_STARTUP_MARKERS", YarnEnvironmentClass::diagnostic, "0|1"},
    YarnEnvironmentRule{"STRIX_SERIAL_LOGITS_DIGEST", YarnEnvironmentClass::nonrotary, "0|1"},
    YarnEnvironmentRule{"STRIX_PREFILL_LOGITS_DIGEST", YarnEnvironmentClass::nonrotary, "0|1"},
    YarnEnvironmentRule{"STRIX_PLE_ROLLING", YarnEnvironmentClass::nonrotary, "0|1"},
    YarnEnvironmentRule{ple_paged_switch, YarnEnvironmentClass::nonrotary, "0"},
    YarnEnvironmentRule{"STRIX_PLE_ROLLING_STATS", YarnEnvironmentClass::nonrotary, "0|1"},
    YarnEnvironmentRule{"STRIX_PLE_PRESTART_PROMPT", YarnEnvironmentClass::nonrotary, "0|1"},
    YarnEnvironmentRule{"STRIX_PLE_GAP_WITNESS", YarnEnvironmentClass::nonrotary, "0|1"},
    YarnEnvironmentRule{"STRIX_PLE_DIRECT_IO", YarnEnvironmentClass::nonrotary, "0|1"},
    YarnEnvironmentRule{"STRIX_PLE_DIRECT_IO_STATS", YarnEnvironmentClass::nonrotary, "0|1"},
    YarnEnvironmentRule{"STRIX_MTP_DRAFT_Q4_ALL", YarnEnvironmentClass::nonrotary, "0|1"},
    YarnEnvironmentRule{"STRIX_MTP_DRAFT_WORTH", YarnEnvironmentClass::nonrotary, "0|1"},
    YarnEnvironmentRule{"STRIX_MTP_DEPTH_POLICY", YarnEnvironmentClass::nonrotary,
        "adaptive|fixed:1|fixed:2|fixed:3|fixed:4|fixed:5|fixed:6|fixed:7|fixed:8"},
    YarnEnvironmentRule{"STRIX_MTP_CHAIN_SHADOW", YarnEnvironmentClass::nonrotary, "0|1"},
    YarnEnvironmentRule{"STRIX_MTP_DRAFT_POLL", YarnEnvironmentClass::nonrotary, "0|1"},
    YarnEnvironmentRule{"STRIX_MTP_DRAFT_TOP2", YarnEnvironmentClass::nonrotary, "0|1"},
    YarnEnvironmentRule{"STRIX_MTP_REQUEST_RESET", YarnEnvironmentClass::nonrotary, "0|1"},
    YarnEnvironmentRule{"STRIX_MTP_GREEDY_ROWS", YarnEnvironmentClass::nonrotary, "0|1"},
    YarnEnvironmentRule{"STRIX_MTP_SERVE_WIDE", YarnEnvironmentClass::off_switch, "0"},
    YarnEnvironmentRule{"STRIX_MTP_CACHE_AUDIT", YarnEnvironmentClass::nonrotary, "0|1"},
    YarnEnvironmentRule{"STRIX_MTP_PRIME_ROWS", YarnEnvironmentClass::nonrotary, "0|1"},
    YarnEnvironmentRule{"STRIX_DRAFT_DEFER_PRIME", YarnEnvironmentClass::nonrotary, "0|1"},
    YarnEnvironmentRule{"STRIX_WINDOW_SETUP_PREFLIGHT", YarnEnvironmentClass::nonrotary, "0|1"},
    YarnEnvironmentRule{"STRIX_MTP_DIAG_FULL_CHAIN", YarnEnvironmentClass::nonrotary, "0|1"},
    YarnEnvironmentRule{"STRIX_CYCLE_LOG", YarnEnvironmentClass::nonrotary, "0|1"},
    YarnEnvironmentRule{"STRIX_MTP_DRAFT_LOG", YarnEnvironmentClass::nonrotary, "0|1"},
    YarnEnvironmentRule{"STRIX_MTP_VERIFY_LOG", YarnEnvironmentClass::nonrotary, "0|1"},
    YarnEnvironmentRule{"STRIX_SERVE_RECEIPT", YarnEnvironmentClass::nonrotary, "0|1"},
    YarnEnvironmentRule{"STRIX_SERVE_TOOL_DELTAS", YarnEnvironmentClass::nonrotary, "0|1"},
    YarnEnvironmentRule{"STRIX_QSA_POOL_SLAB", YarnEnvironmentClass::nonrotary, "0|1"},
    YarnEnvironmentRule{"STRIX_QSA_POOL_PACKED", YarnEnvironmentClass::nonrotary, "0|1"},
    YarnEnvironmentRule{"STRIX_QSA_WINDOW_POOLED", YarnEnvironmentClass::nonrotary, "0|1"},
    // Window maxima selection and packed BF16 window-pool keys: selection over already-scored rows and a storage
    // form of the already-rotated pooled keys (docs/engine/qsa-committed-pool.md).
    YarnEnvironmentRule{"STRIX_QSA_WINDOW_SELECT", YarnEnvironmentClass::nonrotary, "0|1"},
    YarnEnvironmentRule{"STRIX_QSA_WINDOW_POOL_BF16", YarnEnvironmentClass::nonrotary, "0|1"},
    YarnEnvironmentRule{"STRIX_QSA_WINDOW_GROUPED", YarnEnvironmentClass::nonrotary, "0|1"},
    YarnEnvironmentRule{"STRIX_QSA_PREFILL_POOLED", YarnEnvironmentClass::nonrotary, "0|1"},
    YarnEnvironmentRule{"STRIX_QSA_POOLED_CHECK", YarnEnvironmentClass::nonrotary, "0|1"},
    YarnEnvironmentRule{"STRIX_MTP_DRAFT_CACHE", YarnEnvironmentClass::nonrotary, "mixed|fast|teacher"},
    YarnEnvironmentRule{"STRIX_MTP_DRAFT_VOCAB", YarnEnvironmentClass::nonrotary, "1|2"},
    // Depth changes the speculative work in a cycle using the admitted target owners.
    YarnEnvironmentRule{"STRIX_MTP_CONTROLLER", YarnEnvironmentClass::nonrotary, "minp|legacy|depth"},
    YarnEnvironmentRule{"STRIX_MTP_WINDOW_COST", YarnEnvironmentClass::nonrotary, "legacy"},
    YarnEnvironmentRule{"STRIX_MTP_DOWN_WAVES", YarnEnvironmentClass::nonrotary, "8|16|32"},
    // These source-page scheduling/accounting controls add no rotary work.
    YarnEnvironmentRule{"STRIX_PLE_RECLAIM_STRICT", YarnEnvironmentClass::nonrotary, "0|1"},
    YarnEnvironmentRule{"STRIX_PLE_PREPARED_ROWS_PREFETCH", YarnEnvironmentClass::nonrotary, "0|1"},
    YarnEnvironmentRule{"STRIX_PLE_BF16_ROWS", YarnEnvironmentClass::nonrotary, "0|1"},
    YarnEnvironmentRule{"STRIX_HIP_SHARED_GATE_SERIAL_ORDER", YarnEnvironmentClass::nonrotary, "0|1"},
    YarnEnvironmentRule{"STRIX_MOE_R1_CANONICAL_LANES", YarnEnvironmentClass::nonrotary, "0|1"},
    // OFF switches of code-default exact items (docs/optimizations.json off_switch); "1" is the code default.
    // Each OFF arm is the incumbent launch with the same bits and none adds a rotary site: the union merge
    // orders selections already made (hip_indexed_attention_launcher.hip:5969,6090); SCORE_ROWS64 picks the
    // stage-batch scorer rows over already-rotated pooled keys (hip_qsa_prefill_flash.inc:45); MERGE_VEC,
    // WMMA_PIN, HC_UPCOPY and ROUTER_SELECT reorganize the MoE merge, dense WMMA registers, HC up-weight
    // reads and router selection.
    YarnEnvironmentRule{"STRIX_QSA_UNION_MERGE", YarnEnvironmentClass::off_switch, "0|1"},
    // Changes only index scoring/selection over already-rotated Q/K; exact selected set.
    YarnEnvironmentRule{"STRIX_QSA_INDEX_BAND", YarnEnvironmentClass::off_switch, "0|1"},
    YarnEnvironmentRule{"STRIX_QSA_SCORE_ROWS64", YarnEnvironmentClass::off_switch, "0|1"},
    YarnEnvironmentRule{"STRIX_PREFILL_MOE_MERGE_VEC", YarnEnvironmentClass::off_switch, "0|1"},
    YarnEnvironmentRule{"STRIX_QPF2K_WMMA_PIN", YarnEnvironmentClass::off_switch, "0|1"},
    YarnEnvironmentRule{"STRIX_QPF2K_HC_UPCOPY", YarnEnvironmentClass::off_switch, "0|1"},
    // Residency-cached HC down/up weight packs: exact, no rotary work.
    YarnEnvironmentRule{"STRIX_QPF2K_HC_WEIGHT_CACHE", YarnEnvironmentClass::off_switch, "0|1"},
    // The cache's declared byte budget: an admission figure only.
    YarnEnvironmentRule{"STRIX_QPF2K_HC_WEIGHT_CACHE_BYTES", YarnEnvironmentClass::nonrotary, ""},
    // Opt-in (code default OFF, "1" requests) until a device receipt: coalesced vec8 HC recompute loads and the GDN
    // output/core16 tiled prefix. Load width and launch routing only, no rotary site.
    YarnEnvironmentRule{"STRIX_QPF2K_HC_OUT16_VEC8", YarnEnvironmentClass::nonrotary, "0|1"},
    // Opt-in schedule forms of the HC out16 kernel (barrier kind, packed up operand, 64-row block, input preload): no
    // rotary site.
    YarnEnvironmentRule{"STRIX_QPF2K_HC_OUT16_FORM", YarnEnvironmentClass::nonrotary, "0|1|2|3|4"},
    YarnEnvironmentRule{"STRIX_QPF2K_GDN_OUT_TILED_PREFIX", YarnEnvironmentClass::nonrotary, "0|1"},
    // Opt-in grid admission of the fused GDN core (how many value heads run at once); recurrence only, no rotary site.
    YarnEnvironmentRule{"STRIX_QPF2K_GDN_CORE_PAIRWISE", YarnEnvironmentClass::nonrotary, "0|1"},
    // Scratch placement only (setup reservation vs first-use allocation); the copied bytes are the same.
    YarnEnvironmentRule{"STRIX_QPF2K_HC_UPCOPY_SETUP", YarnEnvironmentClass::off_switch, "0|1"},
    // HC_LOW32=1 keeps the FP32 low tail store an out16 projection skips by default (no reader; same bits either way);
    // HC_LOW32_POISON=1 fills that tail with NaN after the projection (census seam: the final hash must not move).
    YarnEnvironmentRule{"STRIX_QPF2K_HC_LOW32", YarnEnvironmentClass::off_switch, "0|1"},
    YarnEnvironmentRule{"STRIX_QPF2K_HC_LOW32_POISON", YarnEnvironmentClass::diagnostic, "0|1"},
    YarnEnvironmentRule{"STRIX_PREFILL_ROUTER_SELECT", YarnEnvironmentClass::off_switch, "0|1"},
    // Unset is stage mode 2 and "1" a different split, so only the OFF arm is classified.
    YarnEnvironmentRule{"STRIX_ROUTER_STAGE_ACT", YarnEnvironmentClass::off_switch, "0"},
    // Verify-window score over already-rotated queries and keys (hip_indexed_attention_launcher.hip:6652).
    YarnEnvironmentRule{"STRIX_QSA_WINDOW_ATTN_V2", YarnEnvironmentClass::off_switch, "0|1"},
    // Chunk-16 GDN core (unset = auto by call length, "1" = every eligible call, "0" = the 8-row kernels): the same
    // recurrence, conv and gated norm of linear-attention layers in 16-row chunks (src/hip_gdn_qpf2k_prefill.inc);
    // RoPE lives in the QSA layers it does not touch. Bit-identical outputs in every arm.
    YarnEnvironmentRule{"STRIX_QPF2K_GDN_CHUNK16", YarnEnvironmentClass::off_switch, "0|1"},
    // Core launch scheduling only (src/hip_gdn_launcher.hip): ticket pairing in both arms, no rotary work.
    YarnEnvironmentRule{"STRIX_QPF2K_GDN_COOP_LAUNCH", YarnEnvironmentClass::off_switch, "0|1"},
    // OFF only; caching itself stays refused by the route guard.
    YarnEnvironmentRule{"STRIX_PREFIX_CACHE", YarnEnvironmentClass::off_switch, "0"},
    // Recurrent state rollback controls: f32 and row restore the incumbent exact storage/cadence with no rotary site;
    // 16-bit storage and window cadence remain refused until qualified for YaRN.
    YarnEnvironmentRule{"STRIX_RECURRENT_STATE", YarnEnvironmentClass::off_switch, "f32"},
    YarnEnvironmentRule{"STRIX_RECURRENT_STATE_ACCUM", YarnEnvironmentClass::off_switch, "row"},
    // Ranked-key pruning changes attention; only restoration is admitted pending fidelity gates.
    YarnEnvironmentRule{"STRIX_QPF2K_QSA_BUDGET", YarnEnvironmentClass::off_switch, "0"},
    // Host-only diagnostics: steady_clock spans, stderr lines and host counters; no device work or synchronization.
    YarnEnvironmentRule{"STRIX_PREFILL_TIMING", YarnEnvironmentClass::diagnostic, "0|1"},
    YarnEnvironmentRule{"STRIX_QSA_FAST_STATS", YarnEnvironmentClass::diagnostic, "0|1"},
    YarnEnvironmentRule{"STRIX_QPF2K_DENSE_TRACE", YarnEnvironmentClass::diagnostic, "0|1"},
    YarnEnvironmentRule{"STRIX_QPF2K_HC_VERBOSE", YarnEnvironmentClass::diagnostic, "0|1"},
    YarnEnvironmentRule{"STRIX_PREFLIGHT", YarnEnvironmentClass::diagnostic, "0|1"},
    // Arithmetic or unaudited controls, named so the refusal states why.
    YarnEnvironmentRule{"STRIX_HCW_OUTPUT", YarnEnvironmentClass::refused, "", "changes HC output arithmetic"},
    YarnEnvironmentRule{"STRIX_HCW_NORM16", YarnEnvironmentClass::refused, "", "changes HC norm arithmetic"},
    YarnEnvironmentRule{"STRIX_HCW_NORMFREE", YarnEnvironmentClass::refused, "", "HC norm route not qualified on YaRN"},
    YarnEnvironmentRule{"STRIX_QSA_FAST_TILE", YarnEnvironmentClass::refused, "", "QSA attend tiling not qualified on YaRN"},
    YarnEnvironmentRule{"STRIX_QSA_DECODE_SPLIT_K", YarnEnvironmentClass::refused, "", "changes the decode attention split combine"},
    YarnEnvironmentRule{"STRIX_QSA_FAST_SPLITS", YarnEnvironmentClass::refused, "", "changes the QSA attend split combine"},
    YarnEnvironmentRule{"STRIX_QPF2K_GDN_PARTS", YarnEnvironmentClass::refused, "", "selects unqualified GDN parts"},
    YarnEnvironmentRule{"STRIX_QPF2K_QSA_TRACE", YarnEnvironmentClass::refused, "", "device trace not audited for YaRN"},
    YarnEnvironmentRule{"STRIX_QPF2K_MOE_P1STATS", YarnEnvironmentClass::refused, "", "device counters not audited for YaRN"},
    YarnEnvironmentRule{"STRIX_QPF2K_GDN_CHECK", YarnEnvironmentClass::refused, "", "device check not audited for YaRN"},
    YarnEnvironmentRule{"STRIX_GDN_PREFILL_CHECK", YarnEnvironmentClass::refused, "", "device check not audited for YaRN"},
    YarnEnvironmentRule{"STRIX_QPF2K_HC_CHECK", YarnEnvironmentClass::refused, "", "device check not audited for YaRN"},
    YarnEnvironmentRule{"STRIX_PLE_WARM", YarnEnvironmentClass::refused, "", "page residency not audited for YaRN admission"},
    YarnEnvironmentRule{"STRIX_PLE_WINDOW_WARM", YarnEnvironmentClass::refused, "", "page residency not audited for YaRN admission"},
    YarnEnvironmentRule{"STRIX_PLE_PREISSUE", YarnEnvironmentClass::refused, "", "page residency not audited for YaRN admission"},
    YarnEnvironmentRule{"STRIX_MODEL_REGISTER_MLOCK", YarnEnvironmentClass::refused, "", "page residency not audited for YaRN admission"},
};
inline const YarnEnvironmentRule* yarn_environment_rule(std::string_view name) {
    const auto it = std::find_if(yarn_environment_rules.begin(), yarn_environment_rules.end(),
        [&](const auto& rule) { return rule.name == name; });
    return it == yarn_environment_rules.end() ? nullptr : &*it;
}
inline bool yarn_environment_value_accepted(const YarnEnvironmentRule& rule, std::string_view value) {
    if (rule.kind == YarnEnvironmentClass::refused) return false;
    if (rule.values.empty()) return true;
    for (std::size_t first = 0;;) {
        const auto bar = rule.values.find('|', first);
        if (rule.values.substr(first, bar - first) == value) return true;
        if (bar == std::string_view::npos) return false;
        first = bar + 1U;
    }
}
// The only STRIX_QPF2K_SCHED value YaRN admits; a defaulted schedule resolves to it.
inline constexpr const char* yarn_qualified_schedule = "12";
inline std::string yarn_environment_refusal(const Environment& environment, unsigned factor) {
    if (const auto it = environment.find("STRIX_QPF2K_SCHED");
        it != environment.end() && it->second != yarn_qualified_schedule)
        return "YaRN requires STRIX_QPF2K_SCHED=12; got " + it->second;
    // Every offending variable is listed; a lone unclassified name keeps the historical notice.
    std::vector<std::string> unsupported;
    for (const auto& [name, value] : environment) {
        if (storage_location_environment(name)) continue;
        const auto entry = std::find_if(qpf2k::defaults.begin(), qpf2k::defaults.end(),
            [&](const auto& item) { return name == item.name; });
        if (entry != qpf2k::defaults.end() &&
            yarn_environment_path(entry->item) != YarnEnvironmentPath::uncovered_rotary) continue;
        // M1 target/predictor producers and raw checks bind with_qwen_rotary;
        // packed consumers read those already-rotated keys. No second rotation.
        if (name == "STRIX_QSA_MTP_POOL" || name == "STRIX_QSA_MTP_POOL_CHECK" || name == "STRIX_MTP_LOGITS_DIGEST" || name == "STRIX_MTP_STEP_LOGITS_DIGEST") {
            if(value=="0" || value=="1") continue;
            return "YaRN diagnostic/pool switch must be 0 or 1: "+name;
        }
        if(name=="STRIX_QWEN_YARN_HOST_RESERVE") {
            if(value=="0" || value=="1") continue;
            return "YaRN host reserve switch must be 0 or 1";
        }
        if(name=="STRIX_QWEN_YARN_MTP") {
            if(value=="0" || value=="1") continue;
            return "YaRN MTP switch must be 0 or 1";
        }
        if (const auto* rule = yarn_environment_rule(name)) {
            if (yarn_environment_value_accepted(*rule, value)) continue;
            unsupported.push_back(name + " (" + (rule->kind == YarnEnvironmentClass::refused
                ? std::string(rule->why) : "accepts " + std::string(rule->values)) + ')');
            continue;
        }
        // Disabled rolling never parses its tuning values at runtime.
        if ((name=="STRIX_PLE_ROLLING_POSITIONS" || name=="STRIX_PLE_ROLLING_CAP_BYTES") &&
            (env_is(environment,"STRIX_PLE_ROLLING","0") || env_is(environment,"STRIX_CTX_EXACT_MEMORY","0"))) continue;
        if(name=="STRIX_PLE_ROLLING_CAP_BYTES" || name=="STRIX_PLE_ROLLING_POSITIONS" ||
           name=="STRIX_PLE_RECLAIM_DECODE_BYTES" || name=="STRIX_PLE_RECLAIM_AHEAD_ROWS") {
            try { if(parse_u64(value,"YaRN PLE bound")) continue; } catch(const std::exception&) {}
        }
        if (name == "STRIX_QWEN_ROPE_YARN" && value == std::to_string(factor)) continue;
        unsupported.push_back(name);
    }
    if (unsupported.empty()) return {};
    std::string listing = "YaRN execution environment not supported: ";
    for (std::size_t i = 0; i < unsupported.size(); ++i) listing += (i ? ", " : "") + unsupported[i];
    return listing;
}
// Environment values that are classified per variable but only safe off the MTP route.
inline std::string yarn_mtp_environment_refusal(const Options& o, const Environment& environment) {
    // The deferred levers and the resident verify window default OFF under YaRN (spec::mtp_deferred_default_on,
    // spec::mtp_resident_window_default_on); only an explicit =1 is refused.
    if (o.mtp.enabled && env_is(environment, "STRIX_MTP_DEVICE_HANDOFF", "1"))
        return "YaRN MTP with STRIX_MTP_DEVICE_HANDOFF=1 is not audited (the rotary reader ticket must outlive the deferred completion); set it to 0";
    if (o.mtp.enabled && env_is(environment, "STRIX_MTP_CONTINUATION", "1"))
        return "YaRN MTP with STRIX_MTP_CONTINUATION=1 requires qualification of deferred rotary readers; set it to 0";
    if (o.mtp.enabled && env_is(environment, "STRIX_MTP_RESIDENT_WINDOW", "1"))
        return "YaRN MTP with STRIX_MTP_RESIDENT_WINDOW=1 is not audited; set it to 0";
    if (o.mtp.enabled && env_is(environment, "STRIX_MTP_DEVICE_ACCEPT", "1"))
        return "YaRN MTP with STRIX_MTP_DEVICE_ACCEPT=1 is not audited for deferred completion; set it to 0";
    if (o.mtp.enabled && env_is(environment, "STRIX_MTP_CONTROLLER", "depth") &&
        product_profile_prefill_f16_off(o))
        return "YaRN MTP depth controller is a candidate for FAST and TURBO";
    return {};
}
inline std::uint64_t prefill_checked_mul(std::uint64_t a, std::uint64_t b) {
    if (a && b > UINT64_MAX / a) throw std::overflow_error("prefill reservation multiplication overflow");
    return a * b;
}
inline EffectiveConfig resolve_yarn_config(const RequestedOptions& request,
    const ModelContract& model, const gguf::FileInfo& info, const ModelManifest& manifest,
    std::string_view content, const PrefillCapabilities& capabilities, const PrefillMemory& observation) {
    auto memory=observation;
    constexpr std::uint64_t gib = UINT64_C(1) << 30U;
    auto result = initialize_prefill_config(request, model.hidden_size);
    result.router_bf16_reservation = qwen_router_bf16_reservation(manifest, result.options.qwen_router_bf16);
    result.options.ple_rolling_explicit_opt_in=env_is(request.environment,"STRIX_PLE_ROLLING","1");
    result.options.qsa_mtp_pool_explicit_opt_in=env_is(request.environment,"STRIX_QSA_MTP_POOL","1");
    for (const auto& name : request.options.supplied_options) result.sources[name] = OptionSource::explicit_value;
    result.rotary_identity = model.rotary_identity();
    auto& o = result.options;
    if(const auto it=result.environment.find("STRIX_PREFILL_PIPE");it!=result.environment.end())
        o.yarn_mtp_pipeline=(std::strtoul(it->second.c_str(),nullptr,0)&1U)!=0U;
    o.yarn_mtp_q4_all=!env_is(result.environment,"STRIX_MTP_DRAFT_Q4_ALL","0");
    o.yarn_mtp_greedy_rows=!env_is(result.environment,"STRIX_MTP_GREEDY_ROWS","0");
    o.yarn_mtp_draft_top2=env_is(result.environment,"STRIX_MTP_DRAFT_TOP2","1");
    o.yarn_mtp_pool_off=env_is(result.environment,"STRIX_QSA_MTP_POOL","0");
    const auto refuse = [&](std::string reason) {
        result.reason = "yarn-refused";
        result.error = std::move(reason);
        return result;
    };
    if(o.mtp.enabled && env_is(request.environment,"STRIX_QWEN_YARN_MTP","0"))
        return refuse("explicit --mtp conflicts with STRIX_QWEN_YARN_MTP=0; omit MTP options for the serial YaRN comparator");
    if (const auto why = yarn_route_refusal(o); !why.empty()) return refuse(why);
    try {
        (void)validate_qwen_rotary_request(o.rotary.factor(), o.context_explicit, o.context_tokens,
            o.baseline || env_is(request.environment, "STRIX_BASELINE", "1"));
        if (o.tokens.empty() || o.tokens.size() > o.context_tokens ||
            o.generate_tokens > o.context_tokens - o.tokens.size())
            return refuse("YaRN prompt + generation exceeds requested context");
        if (model.max_position_embeddings != RotaryDescriptor::original_max ||
            model.rope_theta != RotaryDescriptor::theta || model.rotary_dim() != RotaryDescriptor::rotary_dim ||
            model.rotary_identity().descriptor() != o.rotary || !model.validate().empty())
            return refuse("YaRN resolved rotary/checkpoint contract mismatch");
        if (!memory.available || !memory.total || !memory.gtt_limit || !memory.gtt_used || !memory.estimate)
            return refuse("YaRN memory observation unavailable (MemTotal/MemAvailable/GTT required)");
        if (!capabilities.target_qualified || !capabilities.a8_runtime || content != validated_model_content_identity ||
            qpf2k::has_gsq_gate(manifest)) return refuse("YaRN checkpoint or target route not supported");
        const auto injected = qpf2k::initialize([&](const char* name) -> const char* {
            const auto it = result.environment.find(name);
            return it == result.environment.end() ? nullptr : it->second.c_str();
        }, [&](const char* name, const char* value) {
            // A defaulted schedule stays at YaRN's audited 12 (the native default 14 adds bit 2, which YaRN's owner
            // inventory and qualification do not cover). An explicit value other than 12 still refuses below.
            if (std::string_view(name) == "STRIX_QPF2K_SCHED") value = yarn_qualified_schedule;
            result.environment.emplace(name, value); return true;
        });
        for (const auto& entry : qpf2k::defaults)
            if (result.environment.contains(entry.name)) result.sources[entry.name] =
                injected & qpf2k::bit(entry.item) ? OptionSource::automatic : OptionSource::explicit_value;
        if (result.environment.contains("STRIX_QPF2K_MOE_DEFAULTED"))
            result.sources["STRIX_QPF2K_MOE_DEFAULTED"] = request.environment.contains("STRIX_QPF2K_MOE_DEFAULTED") ?
                OptionSource::explicit_value : OptionSource::automatic;
        // Missing with defaults disabled also means execution cannot use schedule 12.
        if (!result.environment.contains("STRIX_QPF2K_SCHED"))
            return refuse("YaRN requires STRIX_QPF2K_SCHED=12; effective value is unset");
        // Classify the complete effective environment before admission callbacks.
        if (const auto why = yarn_environment_refusal(result.environment, o.rotary.factor()); !why.empty())
            return refuse(why);
        if (!o.disabled_prefill_features.empty()) return refuse("YaRN disabled prefill feature not supported");
        if (const auto why = yarn_mtp_environment_refusal(o, result.environment); !why.empty()) return refuse(why);
        o.unqualified_context = true;
        const bool explicit_low_level=o.any_low_level_flag;
        // yarn_route_refusal has admitted the closed explicit MTP organization.
        if(o.mtp.enabled) o.any_low_level_flag=false;
        auto organization = resolve_optimization_profile(o, model, info, manifest, content, capabilities.a8_runtime, false);
        o.any_low_level_flag=explicit_low_level;
        if (!organization.automatic_applied) return refuse("YaRN production organization unavailable: " + organization.reason);
        o.automatic_prefill = true;
        o.known_prefix_window = o.known_prefix_full_rows = o.known_prefix_expert_union = o.known_window_router_rows = true;
        o.known_prefix_output_policy = KnownWindowOutputPolicy::terminal_row;
        apply_measured_prompt_organization(o);
        o.numerical_profile = dense_a8_profile;
        // Keep one explicit lineage across all T trials. No FP16-to-A8 fallback.
        if (capabilities.fp16_operands && !env_is(request.environment,"STRIX_PREFILL_F16","0") &&
            !product_profile_prefill_f16_off(o)) {
            o.prefill_numerical_profile = DecodeNumericalProfile::fast_prefill_f16wmma_v1;
            o.prefill_profile_automatic = true;
        }
        o.known_prefill_workspace_budget = 8U * gib;
        o.known_prefill_metadata_budget = gib;
        o.known_prefill_uma_budget = std::min(memory.uma_policy.ceiling_bytes, *memory.total);
        o.known_prefill_host_headroom = env_is(result.environment,"STRIX_QWEN_YARN_HOST_RESERVE","1")
            ? yarn_legacy_host_reserve : 0U;
        o.known_prefix_prefill_rows = 8192U;
        const auto default_environment = result.environment;
        const auto default_options = o;
        // These are source/scratch storage policies; no rotary site or numerical route changes.
        const bool adjustable_storage = !request.environment.contains("STRIX_PLE_ROLLING_POSITIONS") ||
            !request.environment.contains("STRIX_PLE_ROLLING_CAP_BYTES") ||
            !request.environment.contains("STRIX_QSA_SCORE_RING_ROWS") ||
            !request.environment.contains("STRIX_PREFILL_PIPE");
        const unsigned last_storage_step = o.mtp.enabled && ple_rolling_default_qualified(o) &&
            adjustable_storage ? 2U : 0U;
        std::uint64_t fixed_credit = 0, fixed_predicted_credit = 0;
        bool fixed_credit_ready = false;
        std::map<std::string,std::uint64_t> refusals;
        // STRIX_QPF2K_T16K=1 (explicit, plain serial prompt of at least 16,384 tokens) tries T16384 first, as the native ladder does,
        // with the same fallback to the T8192 ladder. Before this the variable was classified but never read on this route; any other
        // value, and MTP (a closed organization), keep the ladder unchanged.
        std::vector<std::uint32_t> ladder{8192U,4096U,2048U};
        if (!o.mtp.enabled && o.tokens.size() >= 16384U && env_is(request.environment,"STRIX_QPF2K_T16K","1"))
            ladder.insert(ladder.begin(),16384U);
        for (const auto rows : ladder) {
            if (o.mtp.enabled && rows > memory.yarn_mtp_max_prefill_rows) continue;
            for (unsigned storage_step = 0; storage_step <= last_storage_step; ++storage_step) {
                // After the tight T8192 set, shrink real call-sized owners;
                // do not reintroduce the larger optional storage at smaller T.
                if (o.mtp.enabled && rows < 8192U && last_storage_step && storage_step < last_storage_step) continue;
                if (memory.yarn_registered_rotary_bytes && memory.refresh_registered)
                    memory.refresh_registered(memory);
                result.environment = default_environment;
                o = default_options;
                const auto storage_default = [&](const char* name, const char* value) {
                    if (!request.environment.contains(name)) {
                        result.environment[name] = value;
                        result.sources[name] = OptionSource::automatic;
                    }
                };
                if (storage_step) {
                    storage_default("STRIX_PLE_ROLLING_POSITIONS", storage_step == 1U ? "1024" : "256");
                    storage_default("STRIX_PLE_ROLLING_CAP_BYTES", storage_step == 1U ? "268435456" : "33554432");
                    storage_default("STRIX_QSA_SCORE_RING_ROWS", storage_step == 1U ? "256" : "64");
                    // The tight set releases the pipeline overlap owner; numerical routes stay fixed.
                    if (storage_step == 2U) storage_default("STRIX_PREFILL_PIPE", "0");
                }
                std::uint32_t score_ring_rows = 0;
                if (o.mtp.enabled) {
                    const auto ring = result.environment.find("STRIX_QSA_SCORE_RING_ROWS");
                    score_ring_rows = QsaScoreRingGeometry(o.rotary.effective_max(), 4U,
                        qsa_score_ring_rows_override(ring == result.environment.end() ? nullptr : ring->second.c_str())).rows;
                    o.yarn_mtp_pipeline = (std::strtoul(result.environment.at("STRIX_PREFILL_PIPE").c_str(), nullptr, 0) & 1U) != 0U;
                }
                // A failed fresh verification must not expose the preceding trial's credit/owners.
                if (last_storage_step) {
                    result.admission.clear();
                    result.ple_reclaim_credit = 0;
                    result.ple_rolling_h = result.ple_rolling_bound = result.ple_rolling_cap = 0;
                }
                std::uint64_t credit = fixed_credit, predicted_credit = fixed_predicted_credit;
                // Serial and fully pinned requests retain one verification across tile trials.
                if (last_storage_step || !fixed_credit_ready) {
                    credit = memory.verify_ple_credit ? memory.verify_ple_credit(o,result.environment) : 0U;
                    predicted_credit = prefill_reclaim_credit(o,model,manifest,result.environment,memory.ple_reclaim_page,
                        &result.ple_rolling_h,&result.ple_rolling_bound,&result.ple_rolling_cap);
                    fixed_credit = credit; fixed_predicted_credit = predicted_credit; fixed_credit_ready = true;
                }
                result.ple_reclaim_credit = credit;
                o.known_prefix_prefill_rows = rows;
                apply_default_known_prefill_tails(o, "12");
                auto validation = organization;
                apply_numerical_profile(o, model, manifest, content, capabilities.a8_runtime, validation);
                // Bind storage arithmetic before compiling the admission identities.
                std::string route_error;
                resolve_moe_route_bf16(o, result.environment, false, capabilities.fp16_operands, route_error);
                if (resolve_moe_kquant_route16(o, result.environment, manifest)) route_error.clear();
                // The outer resolver withdraws declined profile proposals after admission.
                if (!route_error.empty() && !moe_route_bf16_profile_owned(o)) return refuse(route_error);
                validate_effective_options(o,model);
                result.admission = {{"ple_credit_verification_attempted",memory.verify_ple_credit?1U:0U},{"context_capacity",o.context_tokens},{"window_capacity_rows",rows},{"mtp_enabled",o.mtp.enabled?1U:0U},
                    {"parked_session_bytes",0},{"capture_bytes",0U},{"restore_peak_bytes",0},{"host_reserve_bytes",o.known_prefill_host_headroom},{"verified_ple_credit_bytes",credit},
                    {"uma_limit_bytes",o.known_prefill_uma_budget},
                    {"available_bytes",*memory.available},
                    {"gtt_limit_bytes",*memory.gtt_limit},
                    {"gtt_used_bytes",*memory.gtt_used},
                    {"smallest_T_tried",rows}};
                result.admission.insert(refusals.begin(),refusals.end());
                if (o.mtp.enabled) {
                    result.admission["storage_ladder_step"] = last_storage_step && rows < 8192U
                        ? (rows == 4096U ? 3U : 4U) : storage_step;
                    if (memory.yarn_registered_storage_step)
                        result.admission["storage_ladder_step"]=rows==8192U?*memory.yarn_registered_storage_step:(rows==4096U?3U:4U);
                    result.admission["ple_rolling_positions"] = result.ple_rolling_h;
                    result.admission["ple_rolling_cap_bytes"] = result.ple_rolling_cap;
                    result.admission["qsa_score_ring_rows"] = score_ring_rows;
                    result.admission["prefill_pipe"] = std::strtoul(result.environment.at("STRIX_PREFILL_PIPE").c_str(), nullptr, 0);
                }
                std::string failure;
                try {
                    select_mtp_bundle_golden(o,model);
                    const auto required = o.mtp.enabled && memory.estimate_with_score_ring
                        ? memory.estimate_with_score_ring(o, score_ring_rows) : memory.estimate(o);
                    if (rows == 16384U) {
                        // As the native T16384 route: the budgets become the planned workspace-with-tails and metadata, so the
                        // runtime compile (which reads these options) sees what the plan needs; physical, GTT and UMA checks decide.
                        o.known_prefill_workspace_budget = prefill_checked_add(required.workspace, required.tails);
                        o.known_prefill_metadata_budget = required.metadata;
                    }
                    auto owners = required.owners;
                    if (owners.empty()) owners = {{"model_backing",required.model_backing},{"state_d1",required.state_d1},
                        {"serial_scratch",required.serial_scratch},{"workspace",required.workspace},{"metadata",required.metadata},
                        {"runtime_payload",required.runtime_payload},{"tails",required.tails}};
                    owners["rotary_table"] = o.rotary.table_bytes();
                    const auto rolling_owner = memory.yarn_registered_rotary_bytes && memory.yarn_registered_rolling_owner
                        ? *memory.yarn_registered_rolling_owner
                        : prefill_rolling_owner_bytes(o,model,manifest,result.environment,memory.ple_reclaim_page);
                    if (rolling_owner) owners["ple_rolling_owner"] = rolling_owner;
                    // An explicit prefix state cache budget (yarn_route_refusal admits only explicit) is host memory
                    // retained for the whole run: charged in every phase (no owner_phases mask = all phases).
                    if (o.prefix_cache_host_bytes) owners["prefix_cache_host"] = o.prefix_cache_host_bytes;
                    for(const auto& [name,bytes]:owners) result.admission["owner_"+name+"_bytes"]=bytes;
                    for(const auto& [name,cap]:required.owner_caps) {
                        result.admission["owner_"+name+"_cap_bytes"]=cap;
                        result.admission["owner_"+name+"_actual_bytes"]=required.owner_actuals.at(name);
                    }
                    const auto peaks=prefill_owner_phase_peaks(owners,required.owner_phases,o.known_prefill_host_headroom);
                    const std::array phase_names{"setup","calibration","prompt","decode","drain"};
                    for(unsigned i=0;i<phase_names.size();++i)
                        result.admission[std::string("phase_")+phase_names[i]+"_gross_bytes"]=peaks[i];
                    const auto gross=*std::max_element(peaks.begin(),peaks.end());
                    if(required.owners.contains("mtp_target_hidden_captures")) result.admission["capture_bytes"]=required.owners.at("mtp_target_hidden_captures");
                    if (credit > required.model_backing) throw std::invalid_argument("verified credit exceeds model backing");
                    const auto net = gross - credit;
                    result.admission["gross_required_bytes"] = gross;
                    result.admission["required_bytes"] = net;
                    // File credit affects the total envelope only. MemAvailable already includes
                    // reclaimable cache, so credit is NEVER added to incremental free headroom.
                    const auto incremental = gross - required.model_backing;
                    result.admission["incremental_bytes"] = incremental;
                    const auto device = prefill_checked_add(required.device_base,
                        prefill_checked_add(required.workspace, prefill_checked_add(required.tails, o.rotary.table_bytes())));
                    result.admission["device_growth_bytes"] = device;
                    if (memory.yarn_registered_rotary_bytes) {
                        result.admission["resident_rotary_table_bytes"] = memory.yarn_registered_rotary_bytes;
                        result.admission["remaining_incremental_bytes"] = incremental-memory.yarn_registered_rotary_bytes;
                        result.admission["remaining_device_growth_bytes"] = device-memory.yarn_registered_rotary_bytes;
                    }
                    if(!required.owner_error.empty()) throw std::invalid_argument(required.owner_error);
                    auto live = UmaOwnerInventory{};
                    live.reservation_upper_bound_bytes = required.model_backing;
                    live.known_file_mapping_bytes = required.model_backing;
                    // The runtime bridge uses this same ledger against its gross live
                    // inventory. Both checks subtract verified credit once, never from
                    // an already credited live value or physical/GTT headroom.
                    auto physical_retained=net;
                    auto uma_retained=net;
                    auto physical_incremental=incremental-memory.yarn_registered_rotary_bytes;
                    auto physical_device=device-memory.yarn_registered_rotary_bytes;
                    const auto observed_available=*memory.available;
                    const auto observed_gtt=*memory.gtt_used;
                    if (memory.yarn_registered_rotary_bytes && required.registered_plan) {
                        auto runtime_live=live;
                        const auto base=memory.yarn_registered_base.value_or(required.model_backing);
                        runtime_live.reservation_upper_bound_bytes=prefill_checked_add(base,
                            prefill_checked_add(memory.yarn_registered_base_complete?0U:required.registered_plan->base_runtime,
                                required.registered_plan->caller_live));
                        const auto runtime=yarn_registered_prefill_envelope(o,required,peaks,runtime_live,base,rolling_owner,credit,false);
                        physical_retained=runtime.reservation.setup_peak_reserved_bytes;
                        uma_retained=runtime.reservation.retained_reserved_bytes;
                        physical_incremental=runtime.incremental;
                        // Runtime applies its physical growth to the independent GTT observation too.
                        physical_device=memory.yarn_registered_base_complete?physical_incremental:
                            std::max(physical_device,physical_incremental);
                        result.admission["registered_physical_retained_bytes"]=physical_retained;
                        result.admission["registered_physical_incremental_bytes"]=physical_incremental;
                    }
                    result.admission["observed_mem_total_bytes"]=*memory.total;
                    result.admission["observed_mem_available_bytes"]=observed_available;
                    result.admission["physical_margin_bytes"]=prefill_physical_margin;
                    const auto shortfall=prefill_physical_shortfall(*memory.total,observed_available,physical_retained,physical_incremental);
                    result.admission["retained_shortfall"]=shortfall.retained;
                    result.admission["incremental_shortfall"]=shortfall.incremental;
                    result.admission["uma_retained_shortfall"]=uma_retained>o.known_prefill_uma_budget?uma_retained-o.known_prefill_uma_budget:0U;
                    result.admission["uma_setup_shortfall"]=physical_retained>o.known_prefill_uma_budget?physical_retained-o.known_prefill_uma_budget:0U;
                    const auto workspace=prefill_checked_add(required.workspace,required.tails);
                    result.admission["workspace_shortfall"]=workspace>o.known_prefill_workspace_budget?workspace-o.known_prefill_workspace_budget:0U;
                    result.admission["metadata_shortfall"]=required.metadata>o.known_prefill_metadata_budget?required.metadata-o.known_prefill_metadata_budget:0U;
                    result.admission["gtt_shortfall"]=observed_gtt>*memory.gtt_limit
                        ? prefill_checked_add(observed_gtt-*memory.gtt_limit,physical_device)
                        : (physical_device>*memory.gtt_limit-observed_gtt?physical_device-(*memory.gtt_limit-observed_gtt):0U);
                    if (result.admission.at("uma_retained_shortfall"))
                        throw std::runtime_error("UMA retained reservation exceeds explicit budget");
                    if (result.admission.at("uma_setup_shortfall"))
                        throw std::runtime_error("UMA setup peak reservation exceeds explicit budget");
                    if (!prefill_physical_margin_fits(*memory.total,observed_available,physical_retained,physical_incremental)) {
                        // The refusal listing prints every admission field: record the observation it failed on.
                        result.admission["observed_mem_total_bytes"] = *memory.total;
                        result.admission["observed_mem_available_bytes"] =
                            *memory.available;
                        result.admission["physical_margin_bytes"] = prefill_physical_margin;
                        throw std::runtime_error("YaRN physical admission must retain 4 GiB margin");
                    }
                    if (physical_incremental > observed_available || result.admission.at("gtt_shortfall") || !required.workspace ||
                        prefill_checked_add(required.workspace,required.tails) > o.known_prefill_workspace_budget ||
                        required.metadata > o.known_prefill_metadata_budget)
                        throw std::runtime_error("owner payload exceeds available/workspace/metadata/GTT limit");
                    result.host_compilation = required.organization;
                    if(o.mtp.enabled) {
                        result.host_compilation["yarn_mtp_contract_version"]=1U;
                        result.host_compilation["yarn_mtp_predictor_source_position"]=1U;
                        result.host_compilation["yarn_mtp_serial_verifier_required"]=1U;
                    }
                    result.organization = organization;
                    result.reason = "experimental-yarn";
                    result.admitted = true;
                    return result;
                } catch (const ple_reclaim::DiscardSafetyError&) { throw; }
                  catch (const std::overflow_error&) { throw; }
                  catch (const std::exception& error) { failure = error.what(); }
                if (!result.tile_fallback.empty()) result.tile_fallback += ',';
                result.tile_fallback += "T" + std::to_string(rows) + ":insufficient-memory";
                const auto step=result.admission.contains("storage_ladder_step")?result.admission.at("storage_ladder_step"):0U;
                const auto prefix="refused_step_"+std::to_string(step)+"_T"+std::to_string(rows)+"_";
                for (const auto* field:{"observed_mem_total_bytes","observed_mem_available_bytes","retained_shortfall",
                        "incremental_shortfall","gtt_shortfall","uma_retained_shortfall","uma_setup_shortfall","workspace_shortfall","metadata_shortfall",
                        "registered_physical_retained_bytes","registered_physical_incremental_bytes"})
                    if (result.admission.contains(field)) refusals[prefix+field]=result.admission.at(field);
                result.admission.insert(refusals.begin(),refusals.end());
                if (memory.yarn_registered_rotary_bytes) {
                    result.tile_fallback += "[step="+std::to_string(step)+";"+failure;
                    for (const auto* field:{"retained_shortfall","incremental_shortfall","gtt_shortfall","uma_retained_shortfall","uma_setup_shortfall","workspace_shortfall","metadata_shortfall"})
                        if (result.admission.contains(field)) result.tile_fallback += ';'+std::string(field)+'='+std::to_string(result.admission.at(field));
                    result.tile_fallback += ']';
                }
                const bool memory_refusal = failure == "UMA retained reservation exceeds explicit budget" ||
                    failure == "UMA setup peak reservation exceeds explicit budget" ||
                    failure == "YaRN physical admission must retain 4 GiB margin" ||
                    failure == "owner payload exceeds available/workspace/metadata/GTT limit";
                if (rows == 2048U && (!memory_refusal || storage_step == last_storage_step)) {
                    const bool provisional = o.print_effective_config && !memory.verify_ple_credit && predicted_credit &&
                        (failure == "UMA retained reservation exceeds explicit budget" ||
                         failure == "UMA setup peak reservation exceeds explicit budget");
                    result.admission["zero_credit_refusal_provisional"] = provisional ? 1U : 0U;
                    std::string listing = provisional
                        ? "YaRN admission provisional zero-credit inspection refusal (runtime-setup-required): "
                        : "YaRN admission refused: ";
                    listing += failure + "; context=" + std::to_string(o.context_tokens);
                    for (const auto& [name, bytes] : result.admission) listing += "; " + name + '=' + std::to_string(bytes);
                    return refuse(listing);
                }
                if (!memory_refusal) break;
            }
        }
    } catch (const ple_reclaim::DiscardSafetyError&) { throw; }
      catch (const std::exception& error) { return refuse(std::string("YaRN admission refused: ") + error.what()); }
    return refuse("YaRN admission refused");
}
