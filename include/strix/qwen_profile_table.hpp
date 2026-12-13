#pragma once
// Included by profiles/qwen.hpp inside strix::qwen::profile. This is the single
// product table. Columns are default, fast, quality, turbo; empty means leave alone.
// Ready means qualified; runnable means implemented. Promotion requires
// compiler, native execution, model fidelity and complete-workload gates.
// Provisional selects runnable code ahead of qualification without marking it ready.
inline constexpr Lever table[] = {
    {.name = "q8_decode_layout", .env = "", .option = "--q8-decode-layout",
     .value = {}, .builtin = "native", .kind = Kind::exact,
     .runnable = {true, true, true, true}, .target = "resident Q8 planes4 GDN projections", .off = "native",
     .source = "HIP load-time opt-in for GGUF type 202; device identity and timing pending",
     .native_option = true, .identity = {{{"native", "q8-native-v1"}, {"planes4", "q8-planes4-resident-v1"}}},
     .omit_builtin_ladder = true},
    {.name = "qsa_budget", .env = "STRIX_QPF2K_QSA_BUDGET", .option = "--qsa-budget",
     .value = {"", "1536", ""}, .builtin = "default",
     .kind = Kind::bit_changing, .ready = {true, false, true}, .runnable = {false, true, false},
     .target = "1536", .off = "0", .source = "prefill ranked-block budget; qualification in progress; changes logits",
     .provisional = {false, true, false}, .identity = {{{"default", "v1"}, {"1536", "v1"}, {"0", "v1"}}}},
    {.name = "moe_route_bf16", .env = "STRIX_QPF2K_MOE_ROUTE_BF16", .option = "--prefill-moe-route-bf16",
     .value = {"", "1", ""}, .builtin = "0",
     .kind = Kind::bit_changing, .ready = {true, false, true}, .runnable = {false, true, false},
     .target = "BF16 MoE route storage", .off = "0",
     .source = "selected for fast ahead of its qualification receipt; qualification in progress; changes logits",
     .native_option = true, .provisional = {false, true, false}, .identity = {{{"0", "v1"}, {"1", "v1"}}}},
    {.name = "moe_decode_dot2", .env = "STRIX_MOE_DECODE_DOT2", .option = "", .value = {},
     .builtin = "0", .kind = Kind::bit_changing, .ready = {true, false, true, false},
     .runnable = {false, true, false, true}, .target = "BF16 DOT2 wave-row expert decode", .off = "0",
     .source = "opt-in on gfx1151 serial decode; FAST gate and timing pending",
     .omit_builtin_fingerprint = true, .identity = {{{"0", "v1"}, {"1", "moe-decode-bf16-dot2-v1"}}},
     .omit_builtin_ladder = true},
    {.name = "qsa_decode_split_k", .env = "STRIX_QSA_DECODE_SPLIT_K", .option = "", .value = {},
     .builtin = "0", .kind = Kind::bit_changing, .ready = {true, false, true, false},
     .runnable = {false, true, false, true}, .target = "FP32 indexed decode split-K", .off = "0",
     .source = "opt-in for eager single-request HIP decode; FAST gate pending",
     .omit_builtin_fingerprint = true, .identity = {{{"0", "v1"}, {"1", "qsa-decode-split-k-v2"}}},
     .omit_builtin_ladder = true},
    // Served cohort passes over non-A8 packs (Q4_K / Q5_1 experts, FP32 Q8 QSA): one routed-expert union per layer over
    // every member's rows and the wide 16/32-row QSA form, instead of one expert pass per member. Per-row arithmetic is
    // the serial chain (moe_exact_window_rows_profile, slot-ordered merge), so the column only changes the launch
    // schedule. It is the builtin in every tier (kKnownWindowExactBatchDefault, strix/known_window_cohort.hpp; served C8
    // EXACT per-request ids equal the C1 serial ids), so every column holds the incumbent: an exact schedule row has no
    // FAST gate to wait for, and FAST/TURBO must not report it as provisional while EXACT runs the same value.
    {.name = "cohort_exact_batch", .env = "STRIX_COHORT_EXACT_BATCH", .option = "",
     .value = {"1", "1", "1", "1"}, .builtin = "1", .kind = Kind::exact,
     .ready = {true, true, true, true}, .runnable = {true, true, true, true},
     .target = "segmented cohort union / wide QSA", .off = "0",
     .source = "served C8: one routed-expert union per layer instead of one pass per lane; builtin in every tier (exact)",
     .identity = {{{"0", "v1"}, {"1", "v1"}}}},
    {.name = "moe_route_prune", .env = "STRIX_QPF2K_MOE_ROUTE_PRUNE", .option = "--prefill-moe-route-prune",
     .value = {"", "", "", "cap9"}, .builtin = "off",
     .kind = Kind::bit_changing, .ready = {true, false, true, true}, .runnable = {false, true, false, true},
     .target = "rel<f>[n] | topp<f>[n] | cap<k>[n]", .off = "off",
     .source = "RoutePrune: cap9 keeps the 9 heaviest routes of each row; changes logits. "
               "TURBO applies it only in regimes with a speed receipt over FAST. "
               "Qwen Flash gfx1151: paired timings with MTP off at 8193 and 32768 tokens did not establish a speedup; "
               "the earlier 8K quality receipt does not qualify this band.", .identity = {{{"off", "v1"}, {"rel0.02", "route-prune-v1"}, {"cap9", "route-prune-v1"}}}},
    {.name = "gdn_fp16_chunk", .env = "STRIX_QPF2K_GDN_FP16_CHUNK", .option = "--gdn-fp16-chunk",
     .value = {"", "1", ""}, .builtin = "0",
     .kind = Kind::bit_changing, .ready = {true, false, true}, .runnable = {false, true, false},
     .target = "qwen-gdn-fp16-chunk C32 (=1 or =3), C64 TURBO opt-in (=4)", .off = "0",
     .source = "chunked GDN prefill on FP16 WMMA (FP64 fixture screen relL2 ~4e-4); selected for fast ahead of its qualification receipt; qualification in progress; changes logits",
     .provisional = {false, true, false}, .identity = {{{"0", "v1"}, {"1", "v1"}, {"3", "qwen-gdn-fp16-chunk-v3"}, {"4", "qwen-gdn-fp16-chunk-c64-v1"}}}},
    // Q6P32 copies cover the Q8_0 dense decode projections and the LM head. The
    // TURBO column needs a sealed receipt for the active plain decode execution.
    // Value 2 = q6p32-mse-v2: uniform-weight rounding (core/q6p_onfly.hpp Q6Weight::uniform), dense roles only, the
    // head stays Q8_0. Gate v2 (pi-quality-q4k-l2048-r120, k-gatev2 kit, 32 cases / 3,840 rows, column C + =2): replay
    // PASS every class (KL 0.0022, top-1 0.980, dNLL +0.0038; =1 was KL 0.0034); free-running FAIL FAST on chat only
    // (KL 0.0226 > 0.02; prose-es 0.0191 and code now pass); TURBO bars PASS. Explicit opt-in; no column spells it.
    {.name = "decode_q6p", .env = "STRIX_QWEN_DECODE_Q6P", .option = "",
     .value = {"", "", "", "1"}, .builtin = "0",
     .kind = Kind::bit_changing, .ready = {true, false, true, true}, .runnable = {false, true, false, true},
     .target = "q6p32-wsq-v1 decode dense copies", .off = "0",
     .source = "load-time Q6P32 copies of dense decode weights and LM head, scoped by the TURBO promotion ladder",
     .identity = {{{"0", "v1"}, {"1", "q6p32-wsq-v1"}, {"2", "q6p32-mse-v2"}}}},
    // FP32 HC residual streams and FP32 router input in the serial C1 decode (HipResidualPrecision). Opt-in under
    // fast|turbo until its FAST gate receipt fills the column.
    {.name = "decode_f32_residual", .env = "STRIX_QWEN_DECODE_F32_RESIDUAL", .option = "", .value = {},
     .builtin = "0", .kind = Kind::bit_changing, .ready = {true, false, true, false},
     .runnable = {false, true, false, true}, .target = "fp32-residual-router-v1", .off = "0",
     .source = "opt-in FP32 HC streams and FP32 router input in serial decode; FAST gate pending; changes logits",
     .omit_builtin_fingerprint = true, .identity = {{{"0", "v1"}, {"1", "fp32-residual-router-v1"}}},
     .omit_builtin_ladder = true},
    // TURBO default with its calibrated pack only: the column runs the rotated IU4 pack (iu4r-h256-v1, H256 + LDLQ) found
    // beside the model file (strix/decode_iu4_pack.hpp) when the model description pins its content identity
    // ([gates] turbo_decode_iu4_packs); without such a pack the column declines (load-time RTN copies fail gate v2 in
    // FAST and TURBO: replay KL 0.0435, top-1 0.924, dNLL +0.036). FAST stays opt-in (the pack fails FAST: free KL
    // 0.0373 > 0.02). The loader admits it only on the route it runs (Qwen4 native Q8_0, eager HIP C1 text decode: the
    // CLI and the single HTTP route http_batch 0); an explicit =1 additionally admits the shared HTTP cohort, where
    // dense projections retain the per-member operand form. Measured speed of the RTN copies (same bytes and rows
    // family): plain decode -11 %, MTP -2.2 % decode time.
    {.name = "decode_iu4", .env = "STRIX_QWEN_DECODE_IU4", .option = "", .value = {"", "", "", "1"},
     .builtin = "0", .kind = Kind::bit_changing, .ready = {true, false, true, true},
     .runnable = {false, true, false, true}, .target = "load-time IU4 g64 dense decode projections, plain step and windows",
     .off = "0", .source = "TURBO: the rotated LDLQ pack beside the model (gate v2 TURBO PASS, k-gatev2-q4k-l2048-r120: "
                           "replay KL 0.0137, top-1 0.956, dNLL +0.0048; free KL 0.0373); FAST opt-in (free KL > 0.02)",
     // Scoped arm (pi-quality, STRIX_TURBO_ONFLY_GROUPS=gdn_out,shared_expert, all 40 layers, 0.357 GB of copies):
     // FAIL FAST (replay dNLL +0.0188, free KL 0.041) and FAIL TURBO windows (code32-b dNLL +0.124): RTN g64 needs
     // calibration (decode_q4 pack) or rotation, not a narrower scope.
     .omit_builtin_fingerprint = true, .identity = {{{"0", "v1"}, {"1", "decode-iu4-g64-mse-canonical-r1-v2"}}},
     .omit_builtin_ladder = true},
    {.name = "decode_q4", .env = "STRIX_QWEN_DECODE_Q4", .option = "",
     .value = {"", "", "", "1"}, .builtin = "0",
     .kind = Kind::bit_changing, .ready = {true, false, true, true}, .runnable = {false, false, false, true},
     .target = "calibrated q4_g64 decode dense, head and hyper down copies", .off = "0",
     .source = "calibrated Q4 copies with Q6P32 for sensitive tensors; a sealed receipt binds the decode regime and pack",
     .identity = {{{"0", "v1"}, {"1", "decode-q4-g64-mixed-v1"}}}, .omit_builtin_ladder = true},
    {.name = "head_q4", .env = "STRIX_QWEN_HEAD_Q4", .option = "",
     .value = {"", "", "", "1"}, .builtin = "0",
     .kind = Kind::bit_changing, .ready = {true, false, true, false}, .runnable = {false, false, false, true},
     .target = "load-time q4_g64 copy of the Q8_0 LM head", .off = "0",
     .source = "turbo ahead of qualification; changes logits; TURBO gate v2 and timing pending",
     .provisional = {false, false, false, true}, .identity = {{{"0", "v1"}, {"1", "head-q4-g64-rtn-v1"}}}},
    {.name = "moe_bf16_code", .env = "STRIX_PREFILL_MOE_BF16_CODE", .option = "", .value = {},
     .builtin = "0", .kind = Kind::bit_changing, .ready = {true, false, true, false},
     .runnable = {false, true, false, true}, .target = "BF16 integer codes for K-quant grouped expert prefill", .off = "0",
     .source = "opt-in K-quant prompt envelope; device quality and timing pending",
     .omit_builtin_fingerprint = true, .identity = {{{"0", "v1"}, {"1", "moe-kquant-bf16-code-v1"}}},
     .omit_builtin_ladder = true},
    {.name = "moe_kquant_bf16_activation", .env = "STRIX_PREFILL_MOE_KQUANT_BF16_ACTIVATION",
     .option = "--prefill-moe-kquant-bf16-activation", .value = {}, .builtin = "0", .kind = Kind::bit_changing,
     .ready = {true, false, true, false}, .runnable = {false, false, false, true},
     .target = "compact BF16 SwiGLU rows; 1 = BF16 code-scale down, 2 = DA16 FP16 product down", .off = "0",
     .source = "opt-in TURBO K-quant grouped prefill; 1 is slower at 8K and 32K; 2 device timing pending; gate v2 pending",
     .omit_builtin_fingerprint = true,
     .identity = {{{"0", "v1"}, {"1", "moe-kquant-bf16-activation-v1"}, {"2", "moe-kquant-bf16-activation-da16-v2"}}},
     .omit_builtin_ladder = true},
    // TURBO default through the shared capability resolver (qwen_lever::prompt_hc_requests; the row exports nothing,
    // so an unset env keeps that default and =0 turns it off): the incumbent HC arithmetic in one schedule, UD TURBO
    // 8K 2666 -> ~2550 ms with the same logits hash as its control (k-tkc3 12-07). FAST takes it by default only where
    // FAST already selected the FP16 HC route (prompt_hc_requests fast_f16_selected). EXACT cannot take it: the fold
    // runs only on the FP16 WMMA wide HC rows (hyper_mix_known_prefill_rows_launch_folded needs fast_prefill_wmma).
    {.name = "hc_inject_norm", .env = "STRIX_PREFILL_HC_INJECT_NORM", .option = "", .value = {},
     .builtin = "0", .kind = Kind::bit_changing, .ready = {true, false, true, false},
     .runnable = {false, true, false, true}, .target = "capability HC combine, inject and RMS norm", .off = "0",
     .source = "TURBO default (same logits hash as its control, UD 8K -4 %); FAST explicit pending its identity receipt",
     .omit_builtin_fingerprint = true, .identity = {{{"0", "v1"}, {"1", "hc-inject-norm-v1"}}},
     .omit_builtin_ladder = true},
    {.name = "q8_bf16", .env = "STRIX_PREFILL_Q8_BF16", .option = "", .value = {},
     .builtin = "0", .kind = Kind::bit_changing, .ready = {true, false, true, false},
     .runnable = {false, true, false, true}, .target = "BF16 Q8 code dot with FP32 K32 scale", .off = "0",
     .source = "opt-in capability prompt operand; FAST gate and timing pending",
     .omit_builtin_fingerprint = true, .identity = {{{"0", "v1"}, {"1", "q8-bf16-code-k32-v1"}}},
     .omit_builtin_ladder = true},
    {.name = "hc_down_i8", .env = "STRIX_PREFILL_HC_DOWN_I8", .option = "", .value = {},
     .builtin = "0", .kind = Kind::bit_changing, .ready = {true, false, true, false},
     .runnable = {false, true, false, true}, .target = "HC down Q8 x A8 WMMA with K32 scales", .off = "0",
     .source = "opt-in capability HC prompt operand; FAST/TURBO gate and timing pending",
     .omit_builtin_fingerprint = true, .identity = {{{"0", "v1"}, {"1", "hc-down-q8-a8-k32-v1"}}},
     .omit_builtin_ladder = true},
    {.name = "tail_mask32", .env = "STRIX_PREFILL_TAIL_MASK32", .option = "", .value = {},
     .builtin = "0", .kind = Kind::bit_changing, .ready = {true, false, true, false},
     .runnable = {false, false, false, true}, .target = "masked 32-row FP16 WMMA prompt tail of 8..24 rows", .off = "0",
     .source = "opt-in TURBO capability prompt tail (strix/prompt_tail_plan.hpp); TURBO gate and timing pending",
     .omit_builtin_fingerprint = true, .identity = {{{"0", "v1"}, {"1", "tail-mask32-v1"}}},
     .omit_builtin_ladder = true},
    // TURBO prefill candidates (include/strix/prefill_identity.hpp). Explicit switches remain available while timing is pending.
    {.name = "index_proj_wmma", .env = "STRIX_PREFILL_INDEX_PROJ_WMMA", .option = "",
     .value = {"", "", "", "1"}, .builtin = "0",
     .kind = Kind::bit_changing, .ready = {true, false, true, false}, .runnable = {false, false, false, true},
     .target = "idxproj16", .off = "0", .source = "turbo ahead of qualification; changes logits",
     .provisional = {false, false, false, true}, .identity = {{{"0", "v1"}, {"1", "v1"}}}},
    {.name = "index_score_wmma", .env = "STRIX_PREFILL_INDEX_SCORE_WMMA", .option = "",
     .value = {"", "", "", "1"}, .builtin = "0",
     .kind = Kind::bit_changing, .ready = {true, false, true, false}, .runnable = {false, true, false, true},
     .target = "idxscore16 (=1), tall BF16 pooled idxscore16 (=2), C-chained idxscore16c (=3, tall =4)", .off = "0",
     .source = "TURBO incumbent ahead of qualification; tall and C-chained scores are explicit FAST/TURBO candidates",
     .provisional = {false, false, false, true}, .identity = {{{"0", "v1"}, {"1", "v1"}, {"2", "idxscore16-tall-v1"},
         {"3", "idxscore16c-v1"}, {"4", "idxscore16c-tall-v1"}}}},
    {.name = "qsa_attend_tr8", .env = "STRIX_PREFILL_QSA_ATTEND_TR8", .option = "",
     .value = {}, .builtin = "0", .kind = Kind::bit_changing, .ready = {true, false, true, false},
     .runnable = {false, true, false, true}, .target = "eight-row group-major BF16-KV attend", .off = "0",
     .source = "explicit FAST/TURBO candidate on the batched eight-head route; identity and timing pending",
     .omit_builtin_fingerprint = true, .identity = {{{"0", "v1"}, {"1", "qsa-tr8-v1"}}},
     .env_flag_match = EnvFlagMatch::exact, .omit_builtin_ladder = true},
    {.name = "qsa_threshold", .env = "STRIX_PREFILL_QSA_THRESHOLD", .option = "",
     .value = {}, .builtin = "0", .kind = Kind::bit_changing, .ready = {true, false, true, false},
     .runnable = {false, false, false, true}, .target = "sampled threshold on staged BF16 panel index scoring", .off = "0",
     .source = "explicit TURBO candidate for wide long-context QSA; identity and timing pending",
     .omit_builtin_fingerprint = true, .identity = {{{"0", "v1"}, {"1", "qsa-threshold-v1"}, {"2", "qsa-threshold-mixed-v1"}}},
     .env_flag_match = EnvFlagMatch::exact, .omit_builtin_ladder = true},
    {.name = "qsa_kv_f16v", .env = "STRIX_PREFILL_QSA_KV_F16V", .option = "",
     .value = {}, .builtin = "0", .kind = Kind::bit_changing, .ready = {true, false, true, false},
     .runnable = {false, true, false, true}, .target = "block-tiled attend KV image with FP16 V", .off = "0",
     .source = "explicit FAST/TURBO candidate on the batched four-row attend; identity and timing pending",
     .omit_builtin_fingerprint = true, .identity = {{{"0", "v1"}, {"1", "qsa-kvf16v-v1"}}},
     .env_flag_match = EnvFlagMatch::exact, .omit_builtin_ladder = true},
    // Explicit draft outside READY (strix/prefill_identity.hpp qsa_union_cap_active): N > 0 caps the selected union of the
    // FAST QSA prefill route and changes attention; 0 keeps the exact selection. Every N shares one implementation
    // identity (the cap enters the prefill identity name); "1" stands for that class in the enumerated admission.
    {.name = "qsa_union_cap", .env = "STRIX_QPF2K_QSA_UNION_CAP", .option = "", .value = {},
     .builtin = "0", .kind = Kind::bit_changing, .ready = {true, false, true, false},
     .runnable = {false, true, false, true}, .target = "QSA prefill union cap N", .off = "0",
     .source = "explicit draft outside READY; changes attention; quality and timing gates pending",
     .omit_builtin_fingerprint = true, .identity = {{{"0", "v1"}, {"1", "qsa-union-cap-v1"}}},
     .omit_builtin_ladder = true},
    // Explicit lossy switches outside every profile column (no cell selects them): they run only through the shared
    // explicit admission. EXACT refuses them (the arithmetic is not the reference); FAST / TURBO run them only under
    // pending admission, as their model-fidelity and complete-workload gates have not passed.
    // Alternate integer LM head (--integer-lm-head): BF16 activations quantised to A8 / A4 against integer weights.
    {.name = "integer_lm_head", .env = "", .option = "--integer-lm-head", .value = {},
     .builtin = "none", .kind = Kind::bit_changing, .ready = {true, false, true, false},
     .runnable = {true, true, true, true}, .target = "integer LM head", .off = "none",
     .source = "explicit lab head: BF16 activations quantised to A8 / A4; changes logits; fidelity gates pending",
     .native_option = true,   // the decode parser owns --integer-lm-head; admission: require_integer_head_tier
     .omit_builtin_fingerprint = true,
     .identity = {{{"none", "v1"}, {"a8-iu8", "v1"}, {"a4-iu8", "v1"}, {"a4-iu4", "v1"}}},
     .omit_builtin_ladder = true},
    // H32 IQ4_NL expert images of the capability prompt MoE (STRIX_MOE_H32_IMAGE=1, TURBO route).
    {.name = "moe_h32_image", .env = "STRIX_MOE_H32_IMAGE", .option = "", .value = {},
     .builtin = "0", .kind = Kind::bit_changing, .ready = {true, false, true, false},
     .runnable = {false, true, false, true}, .target = "H32 IQ4_NL prompt MoE expert images", .off = "0",
     .source = "explicit TURBO candidate; changes logits; gate v2 TURBO and timing pending",
     .omit_builtin_fingerprint = true, .identity = {{{"0", "v1"}, {"1", "moe-h32-image-v1"}}},
     .omit_builtin_ladder = true},
    // Compact BF16 slot dots of the K-quant prompt WMMA envelope (STRIX_QWEN_PROMPT_MOE_WMMA_BF16, alias
    // STRIX_PREFILL_MOE_KQUANT_BF16); it also forces the envelope on. No column selects it.
    {.name = "moe_wmma_bf16", .env = "STRIX_QWEN_PROMPT_MOE_WMMA_BF16", .option = "", .value = {},
     .builtin = "0", .kind = Kind::bit_changing, .ready = {true, false, true, false},
     .runnable = {false, true, false, true}, .target = "compact BF16 slot dots of the K-quant prompt MoE envelope",
     .off = "0", .source = "explicit candidate; changes logits; gate v2 and timing pending",
     .omit_builtin_fingerprint = true, .identity = {{{"0", "v1"}, {"1", "moe-wmma-bf16-slot-v1"}}},
     .omit_builtin_ladder = true},
    // Integer W4A4 expert body of the prompt MoE (STRIX_MOE_EXPERT_GEMM=w4a4; fused = the block-scaled fused body).
    // table and incumbent are the shared dispatch's own selections (both the reference here: off = table, builtin = incumbent).
    {.name = "moe_expert_gemm", .env = "STRIX_MOE_EXPERT_GEMM", .option = "", .value = {},
     .builtin = "incumbent", .kind = Kind::bit_changing, .ready = {true, false, true, false},
     .runnable = {false, true, false, true}, .target = "integer W4A4 prompt MoE body", .off = "table",
     .source = "explicit FAST / TURBO candidate; changes logits; model fidelity and timing gates pending",
     .omit_builtin_fingerprint = true,
     .identity = {{{"table", "v1"}, {"incumbent", "v1"}, {"w4a4", "moe-w4a4-v1"}, {"fused", "moe-fused-v1"}}},
     .omit_builtin_ladder = true},
    {.name = "ple_rows_f16", .env = "STRIX_PREFILL_PLE_ROWS_F16", .option = "",
     .value = {"", "", "", "1"}, .builtin = "0",
     .kind = Kind::bit_changing, .ready = {true, false, true, false}, .runnable = {false, false, false, true},
     .target = "plef16", .off = "0",
     .source = "TURBO default (UD TURBO 8K 2863 -> 2666 ms, BF16 dispatch witness); changes logits; FAST pending gate v2",
     .provisional = {false, false, false, true}, .identity = {{{"0", "v1"}, {"1", "v1"}}}},
    {.name = "gdn_gates_f16", .env = "STRIX_PREFILL_GDN_GATES_F16", .option = "",
     .value = {"", "", "", "1"}, .builtin = "0",
     .kind = Kind::bit_changing, .ready = {true, false, true, false}, .runnable = {false, false, false, true},
     .target = "gatef16 (needs gdn_fp16_chunk)", .off = "0", .source = "turbo ahead of qualification; changes logits",
     .provisional = {false, false, false, true}, .identity = {{{"0", "v1"}, {"1", "v1"}}}},
    {.name = "output_head", .env = "", .option = "--output-head-profile",
     .value = {"", "fp16-output-head", ""}, .builtin = "default",
     .kind = Kind::bit_changing, .ready = {true, false, true}, .runnable = {false, false, false},
     .target = "fp16 output-head projection", .off = "off", .source = "pending output-head implementation and qualification", .identity = {{{"default", "v1"}, {"fp16-output-head", "v1"}, {"off", "v1"}}}},
    {.name = "decode_numerical_profile", .env = "", .option = "--numerical-profile",
     .value = {"", "", "", ""}, .builtin = "exact-v5",
     .kind = Kind::bit_changing, .ready = {true, false, true, false}, .runnable = {true, false, true, true},
     .target = "A8 decode recipe", .off = "exact-v5",
     .source = "explicit decode recipe (--numerical-profile); it needs the explicit low-level organization it names, so no profile cell selects it",
     .native_option = true, .identity = {{{"exact-v5", "exact-v5"}}},
     // EXACT reference of the automatic, MTP and YaRN prompt routes (resolve_prompt_route sets it under every tier);
     // every other recipe changes bits and is refused under EXACT (require_numerical_recipe_tier).
     .exact_reference = "hc-splitk-f32+q51-q80-a8-down+q5k-a8-gateup+dense-a8-v1"},
    {.name = "gsq_expert_pack", .env = "STRIX_GSQ_Q20_A8", .option = "",
     .value = {"", "", "", ""}, .builtin = "0", .kind = Kind::pack,
     .ready = {true, false, true, false}, .runnable = {true, false, true, true},
     .target = "admit GSQ-RCO expert storage", .off = "0", .source = "requires a supplied GSQ pack; loader admission and model identity are independent of the tier", .identity = {{{"0", "v1"}, {"1", "gsq-rco-v1"}}}},
    // EXACT (--profile exact) keeps the reference prefill: both FP16 WMMA prefill rows below change bits, so the
    // standard and quality columns switch them off and the FAST cell (TURBO takes it; no --profile resolves FAST) runs
    // them, as the build always did.
    {.name = "prefill_f16wmma", .env = "", .option = "",
     .value = {"0", "1", "0", ""}, .builtin = "1", .kind = Kind::bit_changing,
     .ready = {true, true, true, true}, .runnable = {true, true, true, true},
     .target = "fast-prefill-f16wmma-v1 automatic prefill arithmetic", .off = "0",
     .source = "automatic FP16 WMMA prefill route (resolve_prompt_route and the YaRN route read this row, no switch of its own: STRIX_PREFILL_F16=0 declines the whole automatic organization); FAST/TURBO run it, EXACT runs the dense-a8 reference prefill",
     .identity = {{{"0", "dense-a8"}, {"1", "fast-prefill-f16wmma-v1"}}}},
    {.name = "hc_output_wmma", .env = "STRIX_PREFILL_HC_OUTPUT_WMMA", .option = "",
     .value = {"0", "1", "0", ""}, .builtin = "1", .kind = Kind::bit_changing,
     .ready = {true, true, true, true}, .runnable = {true, true, true, true},
     .target = "hcout16", .off = "0", .source = "native prefill identity registry and its route/master admission", .identity = {{{"0", "v1"}, {"1", "hcout16-v1"}}},
     // Route-gated: the bit is live only on the FP16 WMMA prefill route, which EXACT never resolves, so an explicit
     // =1 under EXACT keeps the reference bits (unchanged READY behaviour).
     .exact_reference = "1"},
    // Prompt packet (gate v2 FAST PASS and TURBO PASS): the off-grid prompt remainder as one partial T-owner block.
    // The builtin is the tail ladder. FAST (TURBO contains it) runs it where its sealed promotion
    // qwen-hip-prompt-packet-fast decides the regime (gfx1151, prompts 9,456..12,528, one lane; ladder_rows below);
    // outside that band no row decides and the tier below runs. EXACT and quality leave it alone (identity bytes
    // unchanged); the drivers also gate it on a fast prefill component (prompt_packet_admitted). Off: "0".
    {.name = "prompt_packet", .env = "STRIX_PREFILL_PROMPT_PACKET", .option = "",
     .value = {"", "1", "", ""}, .builtin = "0", .kind = Kind::bit_changing,
     .ready = {true, true, true, true}, .runnable = {false, true, false, true},
     .target = "one partial T-owner block for the off-grid prompt remainder", .off = "0",
     .source = "native prefill identity registry candidate and its route/master admission", .identity = {{{"0", "v1"}, {"1", "pkt-v1"}}}},
    {.name = "moe_small", .env = "STRIX_QPF2K_MOE_SMALL", .option = "",
     .value = {"", "", "", ""}, .builtin = "0", .kind = Kind::exact,
     .ready = {true, false, true, false}, .runnable = {true, false, true, true},
     .target = "gate/up count-class prefetch (1..128)", .off = "0", .source = "bitwise schedule of the native K-quant prefill tile; requires tune 80/82 without DA16", .identity = {{{"0", "v1"}, {"1", "v1"}}}},
    {.name = "moe_tile64", .env = "STRIX_QPF2K_MOE_TILE64", .option = "",
     .value = {"", "", "", ""}, .builtin = "0", .kind = Kind::exact,
     .ready = {true, false, true, false}, .runnable = {true, false, true, true},
     .target = "64x64 DA16 register tile", .off = "0", .source = "bitwise schedule; declines with the narrow tier split", .identity = {{{"0", "v1"}, {"1", "v1"}}}},
    // Bit-identical storage and launch changes: the engine default is ON; 0 restores the incumbent route.
    {.name = "qsa_compact_inputs", .env = "STRIX_QPF2K_COMPACT_INPUTS", .option = "",
     .value = {"", "", "", ""}, .builtin = "1", .kind = Kind::exact,
     .ready = {true, false, true, false}, .runnable = {true, false, true, true},
     .target = "BF16 QSA input workspace", .off = "0", .source = "Qwen4 EXACT native identity at 96 and 1K rows (logits and tokens) with the fused kernel traced",
     .identity = {{{"0", "v1"}, {"1", "qsa-bf16-inputs-v1"}}}, .omit_builtin_ladder = true},
    {.name = "qsa_norm_append", .env = "STRIX_QSA_NORM_APPEND", .option = "",
     .value = {"", "", "", ""}, .builtin = "1", .kind = Kind::exact,
     .ready = {true, false, true, false}, .runnable = {true, false, true, true},
     .target = "fused QSA norm, RoPE and append", .off = "0", .source = "Qwen4 EXACT native identity at 96 and 1K rows (logits and tokens) with the fused kernel traced",
     .identity = {{{"0", "v1"}, {"1", "qsa-norm-append-v1"}}}, .omit_builtin_ladder = true},
    {.name = "gdn_prefill_bf16_workspace", .env = "STRIX_GDN_PREFILL_BF16_WORKSPACE", .option = "",
     .value = {"0", "0", "0", "0"}, .builtin = "0", .kind = Kind::exact,
     .ready = {true, true, true, true}, .runnable = {true, true, true, true},
     .target = "BF16 GDN QKV and Z workspace", .off = "0", .source = "T-row GDN projection storage; device identity and timing pending",
     .identity = {{{"0", "v1"}, {"1", "gdn-bf16-workspace-v1"}}}, .omit_builtin_ladder = true},
    {.name = "moe_direct_b", .env = "STRIX_QPF2K_MOE_DIRECT_B", .option = "",
     .value = {"", "", "", ""}, .builtin = "0", .kind = Kind::exact,
     .ready = {true, false, true, false}, .runnable = {true, false, true, true},
     .target = "Q4_K prepared direct-B planes", .off = "0", .source = "bitwise operand schedule; requires native route and staging budget", .identity = {{{"0", "v1"}, {"1", "v1"}}}},
    {.name = "moe_tiers", .env = "STRIX_QPF2K_MOE_TIERS", .option = "",
     .value = {"", "", ""}, .builtin = "0", .kind = Kind::exact,
     .ready = {true, false, true, false}, .runnable = {true, false, true, true},
     .target = "padded or compact XOR narrow tier", .off = "0", .source = "bitwise CSR batch schedule; see the native MoE policy", .identity = {{{"0", "v1"}, {"1", "v1"}}}},
    {.name = "moe_down_lds_epi", .env = "STRIX_QPF2K_MOE_DOWN_LDS_EPI", .option = "",
     .value = {"", "", ""}, .builtin = "0", .kind = Kind::exact,
     .ready = {true, false, true, false}, .runnable = {true, false, true, true},
     .target = "vector epilogue from LDS", .off = "0", .source = "bitwise down store for matching raw-dot storage", .identity = {{{"0", "v1"}, {"1", "v1"}}}},
    {.name = "moe_route_ctrl", .env = "STRIX_QPF2K_MOE_ROUTE_CTRL", .option = "",
     .value = {"", "", "", "1"}, .builtin = "0", .kind = Kind::bit_changing,
     .ready = {true, false, true, false}, .runnable = {true, false, true, true},
     .target = "r22 raw-dot storage", .off = "0", .source = "experimental route-control rounding; quality and timing against FAST pending",
     .provisional = {false, false, false, true}, .identity = {{{"0", "v1"}, {"1", "route-control-r22-v1"}}}},
    {.name = "gsq_prefill_f16", .env = "STRIX_GSQ_PREFILL_F16", .option = "",
     .value = {"", "", ""}, .builtin = "1", .kind = Kind::bit_changing,
     .ready = {true, false, true, false}, .runnable = {true, false, true, true},
     .target = "GSQ FP16 versus integer prefill form", .off = "0", .source = "requires a supplied GSQ pack and admitted fast prefill form", .identity = {{{"0", "v1"}, {"1", "v1"}}}},
    {.name = "dense_q6p_pack", .env = "", .option = "--dense-q6p-pack",
     .value = {"", "", ""}, .builtin = "native", .kind = Kind::pack,
     .ready = {true, false, true, false}, .runnable = {true, false, true, true},
     .target = "packed dense Q6P32", .off = "", .source = "explicit dense asset and its existing loader admission", .native_option = true, .identity = {{{"native", "v1"}}}},
    {.name = "dense_trellis_pack", .env = "", .option = "--dense-trellis-pack",
     .value = {"", "", ""}, .builtin = "native", .kind = Kind::pack,
     .ready = {true, false, true, false}, .runnable = {true, false, true, true},
     .target = "pinned dense trellis asset", .off = "", .source = "explicit dense asset paired with the named numerical recipe", .native_option = true, .identity = {{{"native", "v1"}}}},
};
// Regimes where the HIP fast cells above are qualified (strix::profile::RegimeGate ledger; the HIP engine passes these rows,
// the CUDA rows in profiles/qwen_cuda.hpp carry none). Gate: KL <= 0.02, top-1 >= 0.93, dNLL <= 0.01 pooled AND per
// window vs the exact path, teacher-forced 256 rows. Above 8,192 prompt tokens the cells stay provisional: the 32K gate
// failed per window (chat-en-ho7-01 KL 0.0298 top-1 0.891; chat-en-ho7-15 KL 0.0372) at a ruler whose floor on those
// windows is the limit itself (each lever alone, and the qualified default hc_output_wmma alone, move them as much).
inline constexpr ::strix::profile::RegimeGate fast_regimes[] = {
    {"qsa_budget", "1536", 1, 8192, "8K gate per window PASS: 8 ho7 cases KL <= 0.0088, top-1 >= 0.957 (FAST bundle); 8K 1,895 -> 2,035 tok/s"},
    {"moe_route_bf16", "1", 1, 8192, "gated in the same FAST bundle (route value 1 captured in every FAST run)"},
    {"gdn_fp16_chunk", "1", 1, 8192, "gated in the same FAST bundle (identity fp16-v1+hcout16+gdnchunk16+qsab1536)"},
};

// TURBO gate v2 ledger (strix::profile::GateRecord tier turbo, strix/profile/gate_records.hpp; tests/profile_tier_superset_tests.cpp): every TURBO-only cell the
// TURBO column selects names its gate v2 verdict (gate_v2.py qual --tier turbo); FAIL / HOLD rows may not be selected.
// Gate set k-gatev2-q4k-l2048-r120 (frozen kit: 32 plain-text windows, 2,048-token prompts, 120 held-out rows each,
// 3,840 rows; MTP off): the default qwen-turbo-v1 column on Qwen4 35B-A3B Q4_K, i.e. the FAST set plus the four
// TURBO-only cells it selects there (index_proj_wmma, index_score_wmma, ple_rows_f16, gdn_gates_f16; head_q4,
// decode_q6p, decode_q4, moe_route_ctrl and cap9 do not run in that regime), judged against EXACT on one k-allin62 HIP
// binary (exact REF logits bitwise equal to the kit reference in 32/32 windows). Replay (expert routes of the reference)
// KL 0.00020, top-1 0.9917, dNLL -0.00010 (se 0.00043); free-running KL 0.01245, top-1 0.9591, dNLL -0.00288; route flip
// ratio 1.14; every class final and PASS under the TURBO bars, and also under the FAST bars. One prompt-length band
// (2,048 tokens): longer prompt bands stay unjudged by this record. The record is the column's (all four cells together).
inline constexpr ::strix::profile::ClassVerdict turbo_column_l2048_classes[] = {
    {"chat", "L2048", ::strix::profile::GateVerdict::pass, 840},
    {"code", "L2048", ::strix::profile::GateVerdict::pass, 840},
    {"prose-en", "L2048", ::strix::profile::GateVerdict::pass, 840},
    {"prose-es", "L2048", ::strix::profile::GateVerdict::pass, 1320},
};
inline constexpr std::array<::strix::profile::GateRecord, 4> turbo_gates{{
    {"index_proj_wmma", "qwen4-35b-a3b-q4_k", "k-gatev2-q4k-l2048-r120 turbo column", ::strix::profile::GateVerdict::pass,
     turbo_column_l2048_classes, Name::turbo},
    {"index_score_wmma", "qwen4-35b-a3b-q4_k", "k-gatev2-q4k-l2048-r120 turbo column", ::strix::profile::GateVerdict::pass,
     turbo_column_l2048_classes, Name::turbo},
    {"ple_rows_f16", "qwen4-35b-a3b-q4_k", "k-gatev2-q4k-l2048-r120 turbo column", ::strix::profile::GateVerdict::pass,
     turbo_column_l2048_classes, Name::turbo},
    {"gdn_gates_f16", "qwen4-35b-a3b-q4_k", "k-gatev2-q4k-l2048-r120 turbo column", ::strix::profile::GateVerdict::pass,
     turbo_column_l2048_classes, Name::turbo},
}};

// Receipts of the cap9 TURBO rows (eng_land Q-CAP, binary 88ce20962408081f, p8192, same ticket, FAST vs FAST+cap9):
// 4K 2107.1 -> 2047.1 ms; 8K 4020.9 (3 valid) -> 3919.3 ms (4/4 valid), +2.6 %; 32K 16140.4 -> 15846.1 ms, +1.9 %.
// Confirmed on main ca2de6ae8 (bin 12ea00ce): FAST+cap9 3937.4 ms (2/2 valid), record FAST 4041.2 ms. Quality of the
// composite vs EXACT at 8K: KL 0.00528, top-1 0.9707, dNLL +0.0050. The 4096-8192 band takes the 8K ratio (the 4K
// ratio, 2107.1 / 2047.1 = 1.029, is above it). Lower edges timed on the integration head: 4,096 +4.2 %,
// 8,193 +3.9 %, so both rows keep their nominal lower edges.
inline constexpr double kCap9Speedup8k = 4020.9 / 3919.3;
inline constexpr double kCap9Speedup32k = 16140.4 / 15846.1;
inline constexpr double kCap9Noise = 0.01;
inline constexpr std::string_view kCap9Receipt8k =
    "eng_land Q-CAP 11-24 bin 88ce20962408081f p8192 FAST 4020.9 ms -> cap9 3919.3 ms (+2.6 %, 4/4 valid); "
    "main ca2de6ae8 re-measure cap9 3937.4 ms; lower edge (integration head 2019eacec5, bin fb814e2f1dba372a, "
    "one gfx1151 node, ABBA x2) p4096 FAST 2396.2 ms -> cap9 2300.3 ms (medians, 3 / 4 valid, +4.2 %); "
    "quality vs EXACT 8K KL 0.00528 top-1 0.9707 dNLL +0.0050";
inline constexpr std::string_view kCap9Receipt32k =
    "eng_land Q-CAP 11-24 bin 88ce20962408081f 32K FAST 16140.4 ms -> cap9 15846.1 ms (+1.9 %); "
    "lower edge (integration head 2019eacec5, bin fb814e2f1dba372a, one gfx1151 node, ABBA x2) p8193 FAST 3995.0 ms "
    "(1 valid, 3 evicted all slower) -> cap9 3843.7 ms (median of 3 valid, +3.9 %; single-sample FAST arm, not "
    "compared with the row noise: re-timed in the final campaign before it is relied on); "
    "quality measured at 8K (KL 0.00528 top-1 0.9707 dNLL +0.0050)";

// Ladder rows of this table (resolve() always reads them): workload speed receipts for automatic profile cells, and the
// incumbent grants of the cells the resolver ran before the ladder rule (inside fast_regimes they are qualified, outside
// provisional, as before). Quality gates above also apply.
inline constexpr ::strix::profile::LadderRow ladder_rows[] = {
    // Sealed Q6P32 decode rows are bound here by promotion ID.
    ::strix::profile::incumbent_cell("qsa_budget", "1536", Name::fast,
        "FAST bundle: 8K gate per window PASS (fast_regimes, prompts <= 8,192); provisional above", "v1"),
    ::strix::profile::incumbent_cell("moe_route_bf16", "1", Name::fast,
        "FAST bundle: 8K gate per window PASS (fast_regimes, prompts <= 8,192); provisional above", "v1"),
    ::strix::profile::incumbent_cell("gdn_fp16_chunk", "1", Name::fast,
        "FAST bundle: 8K gate per window PASS (fast_regimes, prompts <= 8,192); provisional above", "v1"),
    // The FP16 WMMA prefill route and its HC output WMMA ran in every tier before EXACT was split off; FAST and TURBO keep
    // them under their existing status (hc_output_wmma: qualified default; the FP16 route: the FAST bundle's arithmetic).
    ::strix::profile::incumbent_cell("prefill_f16wmma", "1", Name::fast,
        "FAST keeps the automatic FP16 WMMA prefill route it always ran (EXACT now runs the dense-a8 reference)", "fast-prefill-f16wmma-v1"),
    ::strix::profile::incumbent_cell("prefill_f16wmma", "1", Name::turbo,
        "TURBO includes the FAST FP16 WMMA prefill route", "fast-prefill-f16wmma-v1"),
    ::strix::profile::incumbent_cell("hc_output_wmma", "1", Name::fast,
        "FAST keeps the qualified default HC output WMMA (EXACT now runs the reference output)", "hcout16-v1"),
    ::strix::profile::incumbent_cell("hc_output_wmma", "1", Name::turbo,
        "TURBO includes the FAST HC output WMMA", "hcout16-v1"),
    ::strix::profile::incumbent_cell("qsa_budget", "1536", Name::turbo, ::strix::profile::kProvisionalBeforeLadder, "v1"),
    ::strix::profile::incumbent_cell("moe_route_bf16", "1", Name::turbo, ::strix::profile::kProvisionalBeforeLadder, "v1"),
    ::strix::profile::incumbent_cell("gdn_fp16_chunk", "1", Name::turbo, ::strix::profile::kProvisionalBeforeLadder, "v1"),
    ::strix::profile::incumbent_cell("gdn_gates_f16", "1", Name::turbo, ::strix::profile::kProvisionalBeforeLadder, "v1"),
    ::strix::profile::incumbent_cell("index_proj_wmma", "1", Name::turbo, ::strix::profile::kProvisionalBeforeLadder, "v1"),
    ::strix::profile::incumbent_cell("index_score_wmma", "1", Name::turbo, ::strix::profile::kProvisionalBeforeLadder, "v1"),
    ::strix::profile::incumbent_cell("ple_rows_f16", "1", Name::turbo, ::strix::profile::kProvisionalBeforeLadder, "v1"),
    // TURBO cap9 timing receipts (band receipts: bound per run to its own FAST reference by bind_band_receipts, so the
    // row decides only on a known execution, the declared lever chain, gfx1151 prefill and the band). Update the
    // numbers here (ms FAST over cap9 gives speedup = fast / cap9); the receipt text names the evidence.
    {.lever = "moe_route_prune", .value = "cap9", .tier = Name::turbo, .phase = ::strix::profile::Phase::prefill,
     .device = "gfx1151", .min_context = 4096, .max_context = 8192, .min_lanes = 1, .max_lanes = 1,
     .speedup = kCap9Speedup8k, .noise = kCap9Noise, .receipt = kCap9Receipt8k, .identity = "route-prune-v1", .band_bound = true,
     .band_evidence = {{4096, 8192}, {8192}, "Composite vs EXACT at 8K, KL 0.00528, top-1 0.9707, dNLL +0.0050.", false}},
    {.lever = "moe_route_prune", .value = "cap9", .tier = Name::turbo, .phase = ::strix::profile::Phase::prefill,
     .device = "gfx1151", .min_context = 8193, .max_context = 32768, .min_lanes = 1, .max_lanes = 1,
     .speedup = kCap9Speedup32k, .noise = kCap9Noise, .receipt = kCap9Receipt32k, .identity = "route-prune-v1", .band_bound = true,
     .band_evidence = {{8193, 32768}, {8192}, "Composite gate at 8K; no 32K gate length cited.", false}},
    // Sealed mixed Q4 decode rows are bound here by promotion ID.
    // Sealed prompt packet (FAST prefill, gfx1151, prompts 9,456..12,528, one lane).
    promotion_band("qwen-hip-prompt-packet-fast"),
};
