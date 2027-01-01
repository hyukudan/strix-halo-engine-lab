#!/usr/bin/env python3
"""Generate the lever registry (include/strix/levers_registry.inc) and its reference (docs/levers/README.md).

One row per STRIX_* switch the engine reads (the env switch census, tools/env_switch_census.py: raw getenv sites,
envcfg / env_* governed reads and `.env = "..."` table rows): name, type, default, tier, doc.

  type     flag | integer | number | bytes | choice | text, from the governed helper that reads it; raw getenv
           sites and strix::levers::raw() reads are "text" (the value is parsed at the read site).
  default  "on" / "off" for governed boolean flags; "site" otherwise (the default lives at the read site).
  tier     "profile" for a profile-table export, "exact"/"fast"/"turbo" for a declared numerical class,
           "operational" for all-tier controls, "diagnostic" for instrumentation, or "unclassified".
  doc      first file under docs/, README.md, AGENTS.md, models/ or recipes/ that names it; empty = undocumented.

The reference also lists unreferenced candidates: switches whose name occurs in the tracked tree only at their own
read sites (nothing sets, documents, tests or scripts them). That is a removal candidate, not proof of dead code.

--check fails when either generated file differs from what the tree would generate now. --stats prints the totals
(switches, undocumented, unreferenced candidates). The reference does not carry them, so parallel changes that each
add a switch do not conflict on one summary line.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import re
import subprocess
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("env_switch_census", HERE / "env_switch_census.py")
census = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(census)  # type: ignore[union-attr]

NAME = census.NAME
HELPER_TYPE = re.compile(
    r'\b(envcfg\s*::\s*[a-z_]+|env_[a-z_0-9]+|levers\s*::\s*raw|qpf2k\s*::\s*(?:raw|flag|integer))\s*(?:<[^;{}()]*>\s*)?\(\s*"(STRIX_[A-Z0-9_]+)"')
DIAGNOSTIC = re.compile(r'_(TIMING|TIMER|TIMERS|TRACE|DUMP|DEBUG|CHECK|PROBE|LOG|VERBOSE|PROFILE_LOG|STATS)(_|$)')
NUMERICAL_TIERS = {"exact", "fast", "turbo"}

# Site policies with explicit evidence in prose. A class describes the controlled route; it grants no admission.
SITE_TIERS = {
    # NemoChonk CUDA dense_iu4: keep MoE router gate weights in BF16 to avoid route flips (~0.14 GiB). Default off.
    "STRIX_F422_ROUTER_BF16": "fast",
    "STRIX_DIST_GPU_SLIDING_WINDOW": "exact",
    "STRIX_F422_NO_MTP_SINGLE_ROW": "exact",
    "STRIX_SINGLE_DRAIN_GREEDY": "exact",
    # Opt-in NVML physical VRAM sizing for NemoChonk CUDA --fast on Windows WDDM (placement/capacity only).
    "STRIX_F422_VRAM_NVML": "exact",
    "STRIX_F422_VRAM_DIAG": "diagnostic",
    # Qwen HIP dense16 rescoring changes reduction order. CLI and window gates are pending.
    "STRIX_QWEN_CLI_SCREENED_LM_HEAD": "fast",
    "STRIX_QWEN_CLI_SCREENED_Q6K_HEAD": "fast",
    "STRIX_QWEN_CLI_SCREENED_LM_HEAD_BITS": "diagnostic",
    "STRIX_QWEN_PREFIX_SCREENED_LM_HEAD": "fast",
    "STRIX_QWEN_SCREENED_LM_HEAD": "fast",
    # DS41 device-gated FILE placement and scheduling, opt-in at open.
    "STRIX_DS41_COHORT_DYNAMIC_DRAFT_GATE": "exact",
    # DS41 decode wire format (fp32 default exact; bf16 = FAST/TURBO opt-in via shared xport codec).
    "STRIX_DS41_DECODE_WIRE": "fast",
    # docs/models/deepseek-v4.1/production-defaults.md: opt-in launch geometry of the HIP K1/K2 decode / verify chunk
    # kernels; every split partial keeps the one-split chain (same bits).
    "STRIX_DS41_K2_GATE_GROUP": "exact",
    "STRIX_DS41_K2_TIGHT_CHUNKS": "exact",
    "STRIX_DS41_PREFILL_OVERLAP_ENGRAM": "exact",
    # docs/models/deepseek-v4.1/production-defaults.md: the batch decode shared expert on its own stream (event fork /
    # join around the router and the routed experts); same kernels and views. Default off.
    "STRIX_DS41_SHARED_OVERLAP": "exact",
    "STRIX_DS41_PREFILL_OVERLAP_INPUT": "exact",
    "STRIX_DS41_PREFILL_OVERLAP_USB4": "exact",
    "STRIX_DS41_PREFILL_SKIP_NORM_SUMS": "exact",
    # docs/models/deepseek-v4.1/production-defaults.md: cache-aware tile of the DS41 scalar index scores; every score is
    # the incumbent expression for the same (row, key) operands, stored under the same condition. Default off.
    "STRIX_DS41_IDX_SCAN_TILE": "exact",
    "STRIX_DS41_TIER_DISK_QUEUE_ADAPT": "exact",
    "STRIX_DS41_TIER_HITS_FIRST": "exact",
    "STRIX_DS41_TIER_BANK_KEEP": "exact",
    "STRIX_DS41_TIER_CLEAN_EVICT": "exact",
    "STRIX_DS41_TIER_REVERT_UNUSED": "exact",
    "STRIX_CUDA_VISION_FLASH": "fast",
    # docs/engine/vision-adapters.md: explicit schedules within the selected HIP arithmetic.
    "STRIX_VISION_HILO": "exact",
    "STRIX_VISION_MLP_PAIR": "exact",
    "STRIX_VISION_NORM_WAVE": "exact",
    "STRIX_VISION_COLUMN_FAST": "exact",
    "STRIX_VISION_PACK_TILED": "exact",
    "STRIX_VISION_STAGE_F16": "exact",
    # docs/models/minimax-h3/decoder-schedules.md: schedules within a fixed
    # image, video or conditioning identity, pending native qualification.
    "STRIX_H3_VAE_GROUP_ROWS": "exact",
    "STRIX_H3_VAE_WORKERS": "exact",
    "STRIX_H3_VAE_UPLOAD_BATCH": "exact",
    "STRIX_H3_VAE_ALIAS": "exact",
    "STRIX_H3_VAE_DEVICE_FINALIZE": "exact",
    "STRIX_H3_TE_EXPAND_TILED": "exact",
    "STRIX_H3_TE_GEMM_PIPE": "exact",
    "STRIX_H3_TE_VISION_GROUP": "exact",
    "STRIX_H3_TE_UPLOAD_BATCH": "exact",
    # Widen the two Q4_K header fields once per K256 in the existing FP16 tile.
    "STRIX_QPF2K_MOE_REUSE_SCALES": "exact",
    # docs/engine/shared-cores.md: two row tiles per wave on the Q8_0 x A8 dense core's 16-tile CTA columns; every chain
    # keeps its operands and ascending k order (per-kernel ISA identity of the one-row-tile kernels). Default off.
    "STRIX_F16_Q8A8_ROWS2": "exact",
    # docs/engine/shared-cores.md: the A operand staged once per CTA stage in LDS (core kStageA), its 4 x 4 wave form and
    # the column-fast grid of the staged forms; every chain keeps its operands and order. STAGE_A alone is default off;
    # ROWS4 (which implies the A stage) and COLFAST are default on, =0 restores the one-row-tile form / rows-fast grid.
    "STRIX_F16_Q8A8_STAGE_A": "exact",
    "STRIX_F16_Q8A8_ROWS4": "exact",
    "STRIX_F16_Q8A8_COLFAST": "exact",
    # docs/engine/shared-cores.md: the 32-k weight and A stages of the staged forms (30,720 bytes of LDS; value 2 issues
    # the next stage's loads after the WMMAs); default off. COLFAST_AUTO selects the grid per launch (default on unless
    # COLFAST is set). Both keep the same loads, decodes and chains.
    "STRIX_F16_Q8A8_STAGE32": "exact",
    "STRIX_F16_Q8A8_COLFAST_AUTO": "exact",
    # docs/engine/shared-cores.md: the 64-k kRows4 form with the next stage's loads issued with no branch around them
    # (the core's kStageHold: no weight-load wait ahead of the WMMAs); the same loads, decodes and chains. Default on,
    # =0 keeps the kRows4 kernel.
    "STRIX_F16_Q8A8_STAGE_HOLD": "exact",
    # docs/engine/prefill/routed-moe-organizations.md: the pinned core2 down values run the same body without the
    # occupancy pin (one include, same bits; register allocation and residency only). Default off.
    "STRIX_QPF2K_MOE_UNPIN": "exact",
    # docs/engine/prefill/known-input-windows.md: one launch for the whole 64-row groups of the all-Q8 GDN gates, same
    # kernel body and per-row chains (tests/q8_grouped_rows_tests.cpp). Default on, =0 keeps the per-group launches.
    "STRIX_GDN_Q8_GATES_GROUPED": "exact",
    # docs/engine/scheduling/multi-request-cohort.md: grouped GDN slot step (hip_gdn_decode_step_slots) and one-launch
    # slot-walking attention (attn_core::dense_decode::launch_slots) on Qwen3.8-27B HIP packed cohorts. Same per-row
    # arithmetic and bit-exact token IDs as per-slot launches (0 scratch, 0 spills on gfx1151 ROCm 10.2). Default on;
    # =0 restores per-slot launches.
    "STRIX_QWEN_GDN_IN_I4": "turbo",
    "STRIX_QWEN_PACKED_GDN_GROUPED": "exact",
    "STRIX_QWEN_PACKED_ATTN_ONE_LAUNCH": "exact",
    # docs/engine/prefill/hc-normalized-recompute.md: the 128-row projection CTA keeps every accumulator's operands and
    # ascending K chain (tests/hc_projection_tile_tests.cpp). Default 128 on rank 256, =64 is the rollback.
    "STRIX_QPF2K_HC_PROJ_TILE": "exact",
    # All slot FMAs, BF16 round trips and the global validation boundary are preserved.
    "STRIX_CUDA_CSR_SKIP_DUP_SCAN": "exact",
    "STRIX_CUDA_MOE_COMMIT_INJECT": "exact",
    # docs/optimizations.md#mm-markov-device-gate: where the MiniMax candidate Markov chain's admission is decided (host
    # waits or a device test of the same counts); the same drafts bit for bit (tests/minimax_dspark_tp2_tests.cpp).
    "STRIX_MM_MARKOV_DEVICE_GATE": "exact",
    # docs/optimizations.md#mm-dspark-tp2: output-split placement of the MiniMax drafter's dense linears over the pair;
    # every output is still one rank's whole dot product in the kernel's order, so the drafts are unchanged bit for bit.
    "STRIX_MM_DSPARK_TP2": "exact",
    # docs/models/deepseek-v4.1/dspark-drafter.md: where the candidate Markov chain's admission is decided (host wait or
    # device test of the same counts); the same drafts bit for bit (tests/dspark_markov_gate_tests.cpp). Default on, =0 host.
    "STRIX_DS41_DSPARK_MARKOV_DEVICE_GATE": "exact",
    # Draft-only identities: the target verifies every drafted row, so served ids are the exact path's whatever the
    # drafts (tests/dspark_shortlist_domain_tests.cpp, tests/dspark_markov_cand_plan_tests.cpp,
    # tests/ernie_dspark_tests.cpp). The DS41 shortlist is on by default (=0 restores the full head); the ERNIE chain
    # stays opt-in (default off), acceptance and timing receipts pending.
    # docs/models/deepseek-v4.1/dspark-drafter.md: the DSpark shortlist head (static + control + prompt/stream slots).
    "STRIX_DS41_DSPARK_SHORTLIST": "exact",
    "STRIX_DS41_DSPARK_SHORTLIST_ROWS": "exact",
    "STRIX_DS41_DSPARK_SHORTLIST_SLOTS": "exact",
    # docs/models/ernie-5.5-flash-preview/engine-bind.md: the device candidate Markov chain of the ERNIE DSpark readout.
    "STRIX_ERNIE_DSPARK_MARKOV_CAND": "exact",
    "STRIX_ERNIE_DSPARK_MARKOV_C": "exact",
    "STRIX_ERNIE_DSPARK_MARKOV_H": "exact",
    # Only a scheduling choice inside the existing BF16 rowgroup identity.
    "STRIX_CUDA_ROWGROUP_PAIRED": "exact",
    # docs/optimizations.md#mm-pf-lds-input: the MT8 PIPE A rows staged once per CTA in LDS; same fragments, K chains
    # and stores (tests/moe_pipe_input_stage_tests.cpp; incumbent kernels ISA-identical). Raw default 0; the MiniMax
    # resolver (pf_lds_input) exports 1, STRIX_MM_BASELINE=1 or =0 restores the global loads.
    "STRIX_MMX_PF_LDS_INPUT": "exact",
    # docs/architecture/backend-intel.md. Opt-in scheduling only, native qualification pending.
    "STRIX_INTEL_REFERENCE_BATCH": "exact",
    "STRIX_INTEL_REFERENCE_REUSE": "exact",
    "STRIX_INTEL_GATHER_IMAGE_BYTES": "exact",
    # docs/models/deepseek-v4.1/dspark-drafter.md: chained 2-block DSpark windows, opt-in (default 0). Only which drafts
    # the target verifies changes; every served token is the target's greedy token (tests/ds41_dspark_tests.cpp).
    "STRIX_DS41_DSPARK_CHAIN2": "exact",
    "STRIX_DS41_DSPARK_CHAIN2_MIN_SURV": "exact",
    "STRIX_DS41_DSPARK_CHAIN2_CTX": "exact",
    "STRIX_DS41_DSPARK_CHAIN2_COSTS": "exact",
    # docs/toggles.md: per-shard local-peak dynamic A8 quantization on TP2 row-parallel
    # MappedReduction projections (eliminates 104 tiny peak USB4 round-trips per target step;
    # finer-or-equal shard scale vs full-row A8, symmetric across TP2, default off).
    "STRIX_TP2_LOCAL_PEAKS": "fast",
    # docs/engine/prefill/glm-wire-bf16.md: BF16 prefill AG/RS, FAST / TURBO default on the pair; EXACT refuses it.
    "STRIX_GLM_PF_WIRE_BF16": "fast",
    # Opt-in FP32 trellis head schedules preserve K order. Device parity pending.
    "STRIX_GLM_CUDA_FAST_HEAD": "exact",
    # Opt-in FP32 sequential decode, unqualified against rounded B32 replay.
    "STRIX_GLM_CUDA_KDA_INCREMENTAL": "fast",
    # Draft HIP prefill arms. Tier eligibility only, all default off.
    "STRIX_DS41_FAST_ROUTER_WMMA": "fast",
    "STRIX_DS41_FAST_PROJECTION_WMMA": "fast",
    "STRIX_DS41_FAST_SINGLE_OB": "fast",
    "STRIX_DS41_FAST_HC_BF16": "fast",
    "STRIX_DS41_FAST_FULL_PEER_LEAD": "fast",
    "STRIX_DS41_FAST_HALF_BF16": "fast",
    "STRIX_DS41_FAST_DENSE_A8": "fast",
    "STRIX_DS41_FAST_SHARED_A8": "fast",
    "STRIX_DS41_FLASH_POST_HEAD": "fast",
    "STRIX_ATTN_FLASH_SAME_KV": "exact",
    # docs/engine/prefill/moe-swiglu-h.md: FP16 SwiGLU h with a per-(row, slot, tile) exponent; image words differ from
    # EXACT only below the FP16 normal range (tests/moe_core/swiglu_h_tiles_host_test.cpp). Default off.
    "STRIX_QPF2K_MOE_H_FP16": "fast",
    # docs/engine/prefill/router-bf16-wmma.md: the capability prompt route's router logits on BF16 WMMA (own identity
    # router-bf16-wmma-v1, FAST/TURBO explicit opt-in, EXACT declines). Default off.
    "STRIX_QPF2K_ROUTER_WMMA": "fast",
    # CUDA prefill selects BF16 mode 3 in TURBO at the read site, independently of HIP FP16 WMMA.
    "STRIX_QRTX_GDN_CHUNK": "turbo",
    # docs/engine/prefill/glm-index-row-split.md: row ownership and byte-copy gathering only, OFF/ON bitwise on the pair.
    "STRIX_GLM_PF_IDX_SPLIT": "exact",
    "STRIX_GLM_CUDA_DSA_RESIDENT": "exact",
    # docs/engine/serving/serving.md: native EXACT R1 scratch is reused after completion.
    "STRIX_MTP_SERIAL_SCRATCH_POOL": "exact",
    # docs/measured-gains.md (Nemotron: paired multiply-add issue in the exact rows tiles): issue schedule only, the
    # same products and ascending additions per accumulator; rows-linear device gate and committed digests equal.
    "STRIX_G4_ROWS_VOPD": "exact",
    # tests/hip_q8_rows_projection_tests.hip shared_down_short_k_fixture: the K=512 rows schedule equals the generic one.
    "STRIX_Q8_ROWS_SHORT_K": "exact",
    # docs/engine/prefill/index-score-wmma.md: the paired index-score schedule has the single schedule's bits.
    "STRIX_QSA_INDEX_PAIRED": "exact",
    # docs/engine/prefill/qsa-attend-kv-tiled.md: the block-tiled BF16 attend image stages the row source's K and V tiles
    # bit for bit (tests/selected_flash_kv_tiled_tests.cpp).
    "STRIX_QSA_ATTEND_KV_TILED": "exact",
    # docs/engine/qsa-committed-pool.md: window maxima selection (select_row_body) and packed BF16 window-pool keys.
    "STRIX_QSA_WINDOW_SELECT": "exact",
    "STRIX_QSA_WINDOW_POOL_BF16": "exact",
    # C1 schedule candidates preserve the bound projection's reduction order.
    "STRIX_Q8_C1_HEAD": "exact",
    "STRIX_Q8_C1_HC": "exact",
    "STRIX_Q8_C1_HC_ORDERED": "exact",
    "STRIX_Q8_C1_HC_UP": "exact",
    "STRIX_Q8_C1_SHARED_DOWN": "exact",
    # docs/engine/scheduling/multi-request-cohort.md: merged QSA part 2 is bitwise equal.
    "STRIX_COHORT_QSA2_MERGED": "exact",
    # docs/engine/scheduling/joint-serving-windows.md: merged verify form keeps each session's window bytes.
    "STRIX_COHORT_QSA2_VERIFY": "exact",
    # docs/engine/scheduling/joint-serving-windows.md: the irregular QSA tile keeps each session's window bytes.
    "STRIX_COHORT_QSA_IRREGULAR_TILE": "exact",
    "STRIX_COHORT_EXACT_WEIGHT_REUSE": "exact",
    # docs/getting-started/engine-reference.md: GDN window columns retain identical outputs and state.
    "STRIX_GDN_ROW_SPAN_COLUMNS": "exact",
    # tests/recur_gdn_commit_span_tests.cpp: every unit runs once and each head's update is the per-layer commit's;
    # device comparison: STRIX_GDN_COMMIT_SPANS_CHECK.
    "STRIX_GDN_COMMIT_SPANS": "exact",
    "STRIX_GDN_COMMIT_SPANS_LAYERS": "exact",
    "STRIX_GDN_COMMIT_SPANS_GROUPS": "exact",
    # docs/engine/recurrent-state.md: a 16-bit stored recurrent state changes bits (FAST and TURBO admit it); the
    # window rounding cadence of that state trades more bits and is refused outside TURBO
    # (include/strix/recurrent_state_policy.hpp require_recurrent_state_tier).
    "STRIX_RECURRENT_STATE": "fast",
    "STRIX_RECURRENT_STATE_ACCUM": "turbo",
    # tests/recur_gdn_out_prologue_tests.cpp: the 4-lane norm is the serial halving tree; device comparison:
    # STRIX_QPF2K_GDN_OUT_PROLOGUE_CHECK.
    "STRIX_QPF2K_GDN_OUT_PROLOGUE": "exact",
    "STRIX_QPF2K_GDN_OUT_PROLOGUE_BYTES": "exact",
    # docs/decisions/decision-register.md X-007: bit-exact split-K normalized rows.
    "STRIX_HC_ROWS_FUSED_NORM": "exact",
    # docs/optimizations.md#qwen-qsa: exact stages and batch scheduling.
    "STRIX_QPF2K_QSA": "exact",
    "STRIX_QPF2K_QSA_MASK": "exact",
    # docs/measured-gains.md: byte-compared QSA value/gate image, codes and scales.
    "STRIX_QSA_WINDOW_OUT_GROUP": "exact",
    # docs/optimizations.md#qwen-qsa-window-grouped-score: byte-compared scores, outputs and codes.
    "STRIX_QSA_WINDOW_ATTN_V2": "exact",
    # docs/optimizations.md#qwen-ple-warm: only page residency changes.
    "STRIX_PLE_WINDOW_WARM": "exact",
    # docs/minimax-grouped-prefill.md: scheduling on existing buffers and identical group math.
    "STRIX_MM_PF_ASYNC_MIN_ROWS": "exact",
    "STRIX_MM_PF_ASYNC_START": "exact",
    "STRIX_MM_PF_LATE_SRC_FENCE": "exact",
    # docs/optimizations.md: exact exchange epilogue and cache warming.
    "STRIX_MM_XB_POSTILP": "exact",
    "STRIX_MM_XB_POSTILP_MODE": "exact",
    "STRIX_MM_XB_WARM": "exact",
    "STRIX_MM_XB_WARM_O": "exact",
    # docs/engine/prefill/prefill-numerical-profile.md: retain an FP16 view for the FAST HC route.
    "STRIX_HCW_NORM16": "fast",
    "STRIX_QWEN_PAIR_NATIVE_TAIL": "fast",
    "STRIX_SERVE_KV_LOOKAHEAD_ROWS": "operational",
    # Opt-in earlier chat events, identical final parser and target token selection.
    "STRIX_SERVE_TOOL_DELTAS": "operational",
    # GLM pair schedule and MTP transfers apply to every admitted numerical profile.
    "STRIX_GLM_CUDA_DECODE_GRAPH_STATS": "operational",
    "STRIX_GLM_MTP_PINNED_REPLY": "operational",
    "STRIX_GLM_PREFIX_MODE_KEY": "operational",
    "STRIX_GLM_SERVE_G2_PRICE_SEED": "operational",
    "STRIX_GLM_SKIP_UNUSED_DRAFT": "operational",
    "STRIX_HY4_CUDA_PREFILL_SLICE": "operational",
    "STRIX_HY4_CUDA_ENGRAM_WAIT_STATS": "operational",
    # Opt-in coalescing of speculative decode Engram reads (2=incumbent, 1=ord0+[ord1..], 0=all); identical (slot, r) byte copy order.
    "STRIX_HY4_CUDA_ENGRAM_SPEC_BATCH": "exact",
    # Opt-in bounded host grace wait (us) before choosing the 5-graph split path; same Engram data and kernels.
    "STRIX_HY4_CUDA_ENGRAM_HOST_WAIT_US": "exact",
    # Opt-in THREAD_PRIORITY_HIGHEST on Windows (best-effort setpriority on POSIX) for the Hy4 async Engram worker thread.
    "STRIX_HY4_CUDA_ENGRAM_RT_PRIORITY": "exact",
    # docs/models/hy4-flash/README.md: the served tensor pair's speculation switch in every tier; drafts change which
    # rows are verified, never an emitted id (0 = the plain tensor lane).
    "STRIX_HY4_TP_SERVE_SPEC": "operational",
    "STRIX_HY4_HIP_SKIP_DEAD_HEADS": "operational",
    # Opt-in screened output head for Hy4.1 HIP verify passes <= 4 rows; fast tier pending on-device exactness gate.
    "STRIX_HY4_HIP_VERIFY_SCREENED_HEAD": "fast",
    "STRIX_HY4_TP2_LAST_ROW_ONLY": "operational",
    "STRIX_HY4_CUDA_TURBO_MAX_ROWS": "turbo",
    # docs/optimizations.md: default-on schedule on native HIP TURBO H32 packs (=0 off).
    "STRIX_MOE_H32_DECODE_STAGE": "turbo",
    # docs/optimizations.md: the CUDA GQA batch requires the TURBO W8A8 row-band image.
    "STRIX_CUDA_GQA_WIDE_PROJECTION_BATCH": "turbo",
    # Experimental split attention pending device identity and quality gates.
    "STRIX_MUSE_CAUSAL_REUSE": "unclassified",
    "STRIX_MUSE_CAUSAL_ADAPTIVE": "unclassified",
    "STRIX_HC_INJECT_NORM_AHEAD": "exact",
    "STRIX_HC_LOADS_AHEAD": "exact",
    "STRIX_HC_C1_INJECT_NORM": "exact",
    "STRIX_MOE_WAVE_AHEAD": "exact",
    "STRIX_MOE_GROUPED_K_DOWN": "exact",
    "STRIX_MOE_WAVE_FUSED_AHEAD": "exact",
    "STRIX_MOE_WAVE_KQUANT_AHEAD": "exact",
    "STRIX_MOE_WAVE_LAUNCH_FOLD": "exact",
    # docs/engine/transport/communicator.md. Scheduling only. The scatter's
    # system-release event remains mandatory under both prepost schedules.
    "STRIX_DIST_GPU_GAP_PREPOST": "exact",
    "STRIX_DIST_GPU_WEIGHTED": "exact",
    "STRIX_DIST_GPU_SPREAD_CABLES": "exact",
    "STRIX_DIST_GPU_CABLE_SHARES": "exact",
    # Replay launch structure only: one fused scatter+gather launch, same words, checksums and headers.
    "STRIX_DIST_GPU_FUSED_PAIR": "exact",
    # Single-ioctl SGU_IOC_STEP batching and 1D ring collective routing: bit-exact transport scheduling.
    "STRIX_DIST_GPU_BATCH_STEP": "exact",
    "STRIX_DIST_HOST_RX_TRYLOCK": "exact",
    "STRIX_DIST_COLLECTIVE_TOPOLOGY": "exact",
    "STRIX_NANO_GDP_QK_GATES": "exact",
    "STRIX_NANO_ROUTE_DEDUP128": "exact",
    "STRIX_NANO_B17_FULLHIT16": "exact",
    "STRIX_MOE_B17_UP_READAHEAD": "exact",
    "STRIX_MOE_B17_W1_TRANSPOSE": "exact",
    "STRIX_NANO_SCREEN_HEAD_ROT_BATCH": "turbo",
    "STRIX_NANO_MOE_DEDUP256_T16": "turbo",
    "STRIX_NANO_MOE_MASK6_TILE16": "exact",
    "STRIX_HY4_CUDA_INLINE_ROUND": "turbo",
    "STRIX_NANO_ROUTE_COMBINE_FAST": "turbo",
    "STRIX_NANO_B17_WAVE32": "exact",
    "STRIX_SCREENED_HEAD_PASS1_ILP2": "exact",
    # CUDA screened head stage PDL and single-group streaming weight loads: bit-exact schedule/cache-policy flags.
    "STRIX_CUDA_SCREENED_HEAD_PDL": "exact",
    "STRIX_CUDA_SCREENED_HEAD_STREAM_WEIGHTS": "exact",
    "STRIX_DIST_LOCKSTEP_CHANNEL_BYTES": "exact",
    # docs/engine/scheduling/multi-request-cohort.md: opt-in cohort forms. The singleton batch and the one-pass head
    # keep every operand, expression and order; the A8 head and the WMMA HC step change bits.
    "STRIX_MOE_WINDOW_SINGLETON": "exact",
    "STRIX_QPF2K_MOE_FUSED_INJECT": "exact",
    # docs/optimizations.md (router overlap): the router's own launches on the owner's side stream beside the layer's
    # shared expert; same kernels, arguments and buffers, joined before the first reader of the routes.
    "STRIX_QPF2K_ROUTER_OVERLAP": "exact",
    "STRIX_LM_HEAD_COHORT_ONE_PASS": "exact",
    "STRIX_LM_HEAD_COHORT_A8_WMMA": "fast",
    "STRIX_HC_COHORT_WMMA": "fast",
    # docs/engine/prefill/teacher-forced-tiled-prefill.md: step scope of the FAST A8 envelope union.
    "STRIX_PROMPT_A8_ENVELOPE_MIN_ROWS": "fast",
    # docs/engine/prefill/teacher-forced-tiled-prefill.md: which DS41 layers take the explicit W4A4 body (FAST MoE only).
    "STRIX_DS41_W4A4_MIN_ROWS": "fast",
    "STRIX_DS41_W4A4_A8_LAYERS": "fast",
    # Same document: resident codes of that body's layers between prompts (bitwise within the route; FAST MoE only).
    "STRIX_DS41_W4A4_CACHE_LAYERS": "fast",
    "STRIX_DS41_W4A4_STEPS_AT_LOAD": "fast",
    # Same document: the weight image rule of that body (mse_s16 = contract dense-iu4a4-rot-v3; FAST MoE only).
    "STRIX_DS41_W4A4_WEIGHT": "fast",
    # docs/engine/paged-kv-binding.md, include/strix/paged_levers.hpp. Opt-in candidates (default off / unset).
    # The mode is listed at the lowest tier that admits a bound value (exact_bf16, a permutation of the canonical
    # BF16 rows); kv_tier_refusal() refuses fast_f16v / fast_hybrid_int8 below FAST and turbo_int8 below TURBO.
    "STRIX_PAGED_KV_MODE": "exact",
    # Parameters of fast_hybrid_int8 only; both enter its identity (kv-int8-hybrid-s<S>-r<R>-v1).
    "STRIX_PAGED_KV_SINK_PAGES": "fast",
    "STRIX_PAGED_KV_RECENT_PAGES": "fast",
    # Drafts only (the target verifies every token); FAST and TURBO admit it, EXACT declines it until an identity
    # receipt covers its verify windows (the rule of the suffix-copy family it owns).
    "STRIX_PAGED_TRIGRAM_LOOKUP": "fast",
    # Opt-in host proposals on a serial-equivalent target. Every selection is the target's.
    "STRIX_SPEC_DUAL_SAM": "exact",
    # docs/engine/speculative/burst-depth-and-block-drafter-contract.md. Opt-in draft schedule and checkpoint check of
    # the greedy verify-window route (default off / unset): drafts only, FAST and TURBO admit them, EXACT declines.
    "STRIX_MTP_BURST_DEPTH": "fast",
    # Same document: default-on width choice of an external block drafter's cycles (=0 off). Scheduling only: the
    # emitted ids are the target's on every tier.
    "STRIX_DFLASH_WIDTH_ADAPT": "exact",
    # Same document: opt-in pass carry of an external block drafter (default off). A pass wider than the route's
    # widest verify window keeps its remaining ids for the next cycle. Scheduling only, as above.
    "STRIX_DFLASH_PASS_CARRY": "exact",
    # Optional checkpoint selection inside an existing intermediate budget. Off at zero or without a budget.
    "STRIX_PREFIX_CACHE_REPLAY_TAIL": "exact",
    # Opt-in bound on automatic owner trials. Existing arithmetic and capacity admission still apply.
    "STRIX_PROMPT_TILE_MAX": "exact",
    # docs/engine/speculative/block-drafter-levers.md: default-off A/B switch of the post-mix drafter's tap order
    # (=1: a device-wide completion before every commit and a failure-word readback on every health check, the
    # earlier order). Order and waits only: every tap and every proposal has the same value under either setting.
    "STRIX_DFLASH_TAP_DEVICE_SYNC": "exact",
    "STRIX_BLOCK_DRAFTER_FILE": "fast",
    # Compares every device proposal of the paged lookup with the host statement (instrumentation).
    "STRIX_PAGED_TRIGRAM_LOOKUP_ORACLE": "diagnostic",
    # docs/engine/family-multipliers.md. Opt-in candidates (default off / unset), bound by the model families.
    # The burst gear changes the draft depth only (the target verifies every token); FAST and TURBO admit it.
    "STRIX_BLOCK_DRAFT_BURST": "fast",
    # A rot-lut pack changes the bits of every stage that consumes it: a 6-bit pack needs FAST or TURBO, a pack with
    # a 4-bit entry TURBO (tier_refusal in strix/weight/rot_lut_family.hpp). Listed at the lowest admitting tier.
    "STRIX_ROT_LUT_PACK": "fast",
    # docs/engine/hybrid-rot-lut-overlay.md, include/strix/weight/hybrid_rot_lut_overlay.hpp. Opt-in candidate arm
    # (unset: off). The pack and its parameters are listed at the lowest tier that admits a pack without the explicit
    # opt-in (a 6-bit pack under FAST; tier_refusal() refuses a 4-bit entry below TURBO and everything under baseline).
    "STRIX_HYBRID_ROT_LUT_VERIFY": "exact",
    "STRIX_HYBRID_ROT_LUT_PACK": "fast",
    "STRIX_HYBRID_ROT_LUT_CHECKPOINT": "fast",
    "STRIX_HYBRID_ROT_LUT_PACK_ID": "fast",
    "STRIX_HYBRID_ROT_LUT_ROLES": "fast",
    "STRIX_HYBRID_ROT_LUT_ROUTED": "turbo",
    "STRIX_HYBRID_ROT_LUT_WIDE": "fast",
    # The explicit candidate arm under the EXACT / quality profile: the run then has the pack's identity, not EXACT.
    "STRIX_HYBRID_ROT_LUT_EXACT_OPT_IN": "fast",
    # docs/models/deepseek-v4.1/production-defaults.md: expert-TP down at width 1152 with held groups; same bits,
    # default 1 (=0 off).
    "STRIX_DS41_TP_DOWN": "exact",
    # src/xport/staging.hpp: staging ring depth [2, 256] (default 2), bit-exact transport scheduling.
    "STRIX_XPORT_BULK_PIPELINE": "operational",
    "STRIX_XPORT_STAGING_SLOTS": "operational",
    # include/strix/dist/host_wait.hpp, docs/models/minimax-m3.1/README.md: stderr host-wait timing instrumentation.
    "STRIX_XPORT_TIMED_WAIT": "diagnostic",
    # The tier word a family resolver exports for the engine's load; it selects nothing by itself.
    "STRIX_HYBRID_ROT_LUT_TIER": "exact",
    # NemoChonk Flash 422B: pass exp_cnt_ hit weights to ts_dg_make_resident_weighted (exact placement only, default off).
    "STRIX_F422_WEIGHTED_HOLD": "exact",
    # NemoChonk Flash next-layer landing prefetch: prioritize non-resident experts from previous chunk (placement only).
    "STRIX_F422_PREFETCH_MISSES": "exact",
    # Opt-in RowReader hit/latency summary printed in ~RowReader() (operational telemetry, default OFF).
    "STRIX_ENGRAM_STATS": "operational",
    # Opt-in per-chunk prefill phase timing breakdown for NemoChonk Flash 422B (default OFF, zero overhead when OFF).
    "STRIX_F422_PF_PHASE_LOG": "operational",
    # Opt-in admission of rejected speculative-draft rows into PayloadCache headroom (<90% occupancy, zero evictions).
    "STRIX_ENGRAM_CACHE_SPEC_REJECTED": "exact",
}


def catalog_tiers(root: Path) -> dict[str, str]:
    candidates: dict[str, set[str]] = {}
    items = json.loads((root / "docs/optimizations.json").read_text(encoding="utf-8"))
    for item in items:
        arm = item.get("all_on")
        if isinstance(arm, dict) and NAME.fullmatch(arm.get("env", "")) and arm.get("class") in NUMERICAL_TIERS:
            candidates.setdefault(arm["env"], set()).add(arm["class"])
            continue
        names = set(NAME.findall(item.get("flag_or_env", "")))
        tier = item.get("tier", "").lower()
        if len(names) == 1 and tier in NUMERICAL_TIERS | {"all"}:
            candidates.setdefault(names.pop(), set()).add("operational" if tier == "all" else tier)
    return {name: choices.pop() for name, choices in candidates.items() if len(choices) == 1}


def helper_type(helper: str) -> str:
    h = re.sub(r"\s+", "", helper)
    if h.startswith(("envcfg::", "qpf2k::")):
        h = h.split("::", 1)[1]
        return {"flag": "flag", "integer": "integer", "number": "number", "text": "text",
                "choice": "choice"}.get(h, "text")
    if h in ("levers::raw", "levers::process_raw"):
        return "text"
    if h.startswith("env_flag"):
        return "flag"
    if "bytes" in h:
        return "bytes"
    if "choice" in h:
        return "choice"
    if "number" in h or "int" in h or "uint" in h or "size" in h or "double" in h:
        return "number"
    return "text"


def tracked_text(root: Path) -> str:
    try:
        files = subprocess.run(["git", "-C", str(root), "ls-files"], capture_output=True, text=True,
                               check=True).stdout.splitlines()
    except (OSError, subprocess.CalledProcessError):
        files = [p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file()]
    out = []
    for rel in files:
        if rel.startswith("docs/levers/") or rel == "include/strix/levers_registry.inc" \
                or rel == "tools/env_switch_baseline.txt":
            continue
        path = root / rel
        if path.suffix.lower() in {".png", ".jpg", ".gz", ".bin", ".pdf", ".bundle", ".safetensors"}:
            continue
        try:
            out.append(path.read_text(encoding="utf-8", errors="ignore"))
        except OSError:
            pass
    return "\n".join(out)


def documented_where(root: Path) -> dict[str, str]:
    where: dict[str, str] = {}
    for entry in census.DOC_PATHS:
        path = root / entry
        # Order by the case-sensitive path parts (the PurePosixPath order of the CI) on every host: a Windows Path
        # compares case-insensitively and would name another first document for some switches.
        files = [path] if path.is_file() else sorted(
            (p for p in path.rglob("*") if p.suffix in census.DOC_EXT),
            key=lambda p: p.relative_to(root).parts) if path.is_dir() else []
        for file in files:
            rel = file.relative_to(root).as_posix()
            if rel.startswith("docs/levers/"):
                continue
            try:
                text = file.read_text(encoding="utf-8", errors="ignore")
            except OSError:
                continue
            for name in NAME.findall(text):
                where.setdefault(name, rel)
    return where


def collect(root: Path):
    raw, governed, defaults, _ = census.scan(root)
    declared_tiers = catalog_tiers(root) | SITE_TIERS
    types: dict[str, set[str]] = {}
    table: set[str] = set()
    sites: Counter[str] = Counter()
    for path in census.source_files(root):
        text = path.read_text(encoding="utf-8", errors="ignore")
        if "STRIX_" not in text:
            continue
        code = census.strip_comments(text)
        for helper, name in HELPER_TYPE.findall(code):
            types.setdefault(name, set()).add(helper_type(helper))
            sites[name] += 1
        table.update(census.TABLE.findall(code))
    names = sorted(set(raw) | set(governed) | set(types))
    for name, files in raw.items():
        sites[name] += sum(files.values())
    rows = []
    for name in names:
        t = types.get(name, set())
        if name in raw:
            t = t | {"text"}
        typed = t - {"text"}
        typ = "text" if not typed else next(iter(typed)) if len(typed) == 1 else "mixed"
        side = defaults.get(name, {})
        default = "on" if "on" in side else "off" if "off" in side else "site"
        tier = "profile" if name in table else declared_tiers.get(name)
        if tier is None:
            tier = "diagnostic" if DIAGNOSTIC.search(name) else "unclassified"
        rows.append((name, typ, default, tier))
    return rows, sites


def generate(root: Path) -> tuple[str, str, dict[str, int]]:
    rows, sites = collect(root)
    where = documented_where(root)
    corpus = tracked_text(root)
    occurrences = Counter(NAME.findall(corpus))
    inc = ["// Generated by tools/levers_registry_gen.py. Do not edit: run the tool after adding or removing a switch.\n",
           "// {name, type, default, tier, doc}; doc is the first reference file, empty = undocumented.\n"]
    for name, typ, default, tier in rows:
        inc.append(f'{{"{name}", "{typ}", "{default}", "{tier}", "{where.get(name, "")}"}},\n')
    undocumented = [r for r in rows if r[0] not in where]
    unreferenced = [r[0] for r in rows if r[0] not in where and occurrences[r[0]] <= max(1, sites[r[0]])]
    md = ["# Lever reference (generated)\n\n",
          "Generated by `tools/levers_registry_gen.py` from the switch census; the same rows are compiled into\n",
          "`include/strix/levers_registry.inc` (`strix::levers::registry()`). Do not edit by hand.\n\n",
          "Read levers through `strix::levers::raw()` (or the governed `strix::envcfg` helpers). The resolved\n",
          "set of the one profile resolver is published in process (`strix::levers::publish`); the environment is an\n",
          "input layer and, until every site is converted, a compatibility export.\n\n",
          "Totals (switches, undocumented, unreferenced candidates): `tools/levers_registry_gen.py --stats`. They\n",
          "are not written here, so changes that each add a switch do not all edit one line of this file.\n\n",
          "Columns: type (flag/integer/number/bytes/choice/text/mixed), default (on/off for governed flags, `site` =\n",
          "decided at the read site) and doc (first reference, **UNDOCUMENTED** if none).\n\n",
          "Tier labels come from the profile tables and the optimization catalog. `profile` uses that table's\n",
          "runtime column. `exact`, `fast` and `turbo` describe the declared numerical class, including\n",
          "candidates awaiting qualification. `operational` marks all-tier controls. `diagnostic` marks\n",
          "instrumentation. `unclassified` means the evidence does not establish a single tier. These labels\n",
          "never admit a lever or change its default.\n\n",
          "## Unreferenced candidates\n\n",
          "Name occurs in the tracked tree only at its read site(s): nothing sets, documents, tests or scripts it.\n",
          "Removal candidates, not proven dead.\n\n"]
    md += [f"- `{n}`\n" for n in unreferenced] or ["- none\n"]
    md += ["\n## All switches\n\n", "| name | type | default | tier | doc |\n", "|---|---|---|---|---|\n"]
    for name, typ, default, tier in rows:
        doc = where.get(name)
        md.append(f"| `{name}` | {typ} | {default} | {tier} | {('`' + doc + '`') if doc else '**UNDOCUMENTED**'} |\n")
    totals = {"switches": len(rows), "undocumented": len(undocumented), "unreferenced": len(unreferenced)}
    return "".join(inc), "".join(md), totals


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", type=Path, default=HERE.parent)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--stats", action="store_true", help="print the totals; write and check nothing")
    args = parser.parse_args()
    root = args.root.resolve()
    inc, md, totals = generate(root)
    if args.stats:
        print(f"Switches: {totals['switches']}. Undocumented: {totals['undocumented']}. "
              f"Unreferenced candidates: {totals['unreferenced']}.")
        return 0
    targets = {root / "include/strix/levers_registry.inc": inc, root / "docs/levers/README.md": md}
    if args.check:
        stale = [str(p.relative_to(root)) for p, text in targets.items()
                 if not p.is_file() or p.read_text(encoding="utf-8") != text]
        if stale:
            print("levers registry: stale " + ", ".join(stale) + "; run tools/levers_registry_gen.py", file=sys.stderr)
            return 1
        print("levers registry: up to date")
        return 0
    for path, text in targets.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8", newline="\n")
    print(f"levers registry: {inc.count(chr(10)) - 2} rows written")
    return 0


if __name__ == "__main__":
    sys.exit(main())
