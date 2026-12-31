"""Reject SDK dependencies in neutral resource, transport and kernel-policy headers."""

import re
import sys
from pathlib import Path


SHARED_ROOTS = ("include/strix", "src/core", "src/moe_core", "src/attn_core", "src/xport")
HEADER_SUFFIXES = {".h", ".hpp", ".cuh", ".hh", ".hxx", ".inl"}
NATIVE_PREFIXES = ("include/strix/cuda/", "include/strix/hip_", "src/core/lowprec_hip/")  # HIP low-precision bodies
# Native bindings and kernel bodies sharing directories with neutral contracts.
NATIVE_HEADERS = {
    # Native kernels and launchers.
    "include/strix/core/iu4_gdp6.cuh",
    "include/strix/core/iu4_retile.cuh",
    "include/strix/hip/core/gather_f32_to_f16.cuh",
    "include/strix/models/magi2/magi2_cuda_block.cuh",
    "include/strix/models/magi2/magi2_dit_ops.cuh",
    "include/strix/models/magi2/magi2_nvfp4_cuda.cuh",
    "include/strix/models/magi2/magi2_turbovaed.cuh",
    "include/strix/models/nemochonk/nano_dflash_cuda.cuh",
    "include/strix/models/nemochonk/nano_dflash_resident.cuh",
    "include/strix/moe/sparse_w2_cuda.cuh",
    "include/strix/moe/sparse_w2_hip.cuh",
    "include/strix/moe/w2_lossless_col_cuda.cuh",
    "include/strix/moe/w2_lossless_col_hip.cuh",
    "include/strix/spec/eagle3_gru_draft_cuda.cuh",
    "include/strix/spec/eagle3_gru_draft_hip.cuh",
    "include/strix/spec/eagle3_gru_factorized.cuh",
    "include/strix/spec/eagle3_gru_kernels.cuh",
    "src/attn_core/group_score_wmma.hpp",
    "src/core/act_q8_1.cuh",
    "src/core/iu4a4_gdp6_hip.hpp",
    "src/moe_core/moe_q8_1.cuh",
    "src/attn_core/index_scan_tiled.hpp",  # HIP kernel and launcher. Neutral policy lives in attn/index_scan_plan.hpp.
    "src/core/mxfp8_quant.hpp",  # HIP-only unpack_rows_f16 kernel under __HIPCC__ alongside host scalar helpers.
    "src/moe_core/half_sum.hpp",  # Device body using HIP thread and block indices.
    "src/xport/bf16_exchange.hpp",  # Native BF16 wire conversion on a HIP stream.
    "include/strix/attn/rounded_stage_image.hpp",  # __HIPCC__-guarded HIP runtime include for __forceinline__.
    "include/strix/device/hip_completion_wait.hpp",  # HIP event and stream completion wait.
    "include/strix/device/hip_dispatch_keepalive.hpp",  # HIP tick (empty dispatch) of the dispatch keepalive.
    "include/strix/spec/mtp/hip_mtp_target_window.hpp",  # HIP event of the native MTP target window.
    "src/moe_core/hip_held_routes.hpp",  # Native HIP snapshot kernel and launcher for held expert maps.
    "include/strix/exec/hip_graph_cache.hpp",  # Native HIP graph capture and replay cache keyed by launch arguments.
    "include/strix/moe/hip_b17_short.hpp",  # Native HIP device admission and graph key of the b17 short-row projections.
    "include/strix/exec/gpu_rows.cuh",  # CUDA and HIP bodies and stream binding of the streamed GPU row operations.
    "include/strix/exec/gpu_rows_screen.cuh",  # CUDA binding of the screened head for streamed rows.
    "include/strix/exec/tierstream_rows.cuh",  # CUDA and HIP stream binding of the TierStream expert rows.
    "include/strix/moe/b17_decode.cuh",  # HIP device body of the B17 integer unpack.
    "src/moe_core/hip_h32.hpp",  # HIP body of the H32 IQ4_NL expert operand.
    "src/moe_core/hip_router_f16_wmma.hpp",  # HIP body of router-f16-wmma-v1 (contract: router_f16_wmma.hpp).
    "src/attn_core/sparse_block_indexer_wmma.hpp",  # HIP WMMA body of the sparse-block indexer score (QSA prefill).
    "src/attn_core/qsa_threshold_select.hpp",  # HIP threshold cut, candidate select and launch of the QSA panel score.
    "src/core/bf16_lm_head_ordered_hip.hpp",  # Native ordered head projection onto a vocabulary slice.
    "src/core/bf16_rows_f16.hpp",  # HIP launch of the BF16 rows on the shared FP16 dense tall body (PLE prefill).
    "src/core/hip_pair_gather.hpp",  # HIP row gather along an inverse pair map (MoE slot-order restore).
    "src/core/hip_pair_topk.hpp",  # HIP bodies and stream binding of the pair-sampling device top-K.
    "src/core/hip_q8_c1_gemv.hpp",  # HIP body of the shared C1 Q8 GEMV load and row-schedule traits.
    "src/core/hip_rot_lut325_kernels.hpp",  # HIP bodies and runtime binding (grid, stream, error) of the rot-lut325 walk.
    "src/core/hip_rows_pair.hpp",
    "src/core/hip_topk_candidates.hpp",  # HIP zero-sync status fold and device top-K candidate select.  # HIP body of the shared two-matrix rows launch (row trait per caller).
    "src/moe_core/grouped_iu4a4_csr.hpp",  # HIP CSR binding of the rotated integer W4A4 expert class.
    "src/moe_core/hip_grouped_iu4_g64.hpp",  # HIP body of the grouped integer W4A4 g64 expert GEMM.
    "src/moe_core/exl3_rot_source.hpp",  # HIP rotated W4A4 code source streamed from the stored EXL3 experts.
    "src/moe_core/routed_iu4a4.hpp",  # HIP routed integer W4A4 prefill (planner + rot binding launch).
    "src/hip_ds41_carry_restore.hpp",  # HIP-only carry restoration kernel.
    "include/strix/cuda_core/attention.hpp",
    "include/strix/cuda_core/attention_step_lanes.hpp",
    "include/strix/cuda_core/dense.hpp",
    "include/strix/cuda_core/dense_big.hpp",
    "include/strix/cuda_core/dense_prefill.hpp",  # CUDA E4M3 prefill projection launchers.
    "include/strix/cuda_core/gdn.hpp",
    "include/strix/cuda_core/norms.hpp",
    "include/strix/cuda_core/nvfp4.hpp",
    "include/strix/cuda_core/rope.hpp",
    "include/strix/cuda_core/submit_window.hpp",
    "include/strix/cuda_core/types.hpp",
    "include/strix/cuda_logprob_partials.hpp",
    "include/strix/device/cuda_enumerator.hpp",
    "include/strix/device/graph_inspection.hpp",
    "include/strix/device/hip_enumerator.hpp",
    "include/strix/device/intel_enumerator.hpp",
    "include/strix/device/runtime.hpp",
    "include/strix/serve/step_family_timer_device.hpp",  # CUDA/HIP stamp kernel of the step family timer.
    "include/strix/device/width_graphs.hpp",
    "include/strix/dist/communicator_hip.hpp",
    "include/strix/dist/lockstep_witness_hip.hpp",  # Post-run HIP logit qualification.
    "include/strix/dist/lockstep_execution_hip.hpp",  # Scoped stream binding.
    "include/strix/dist/lockstep_target_hip.hpp",  # Native routed target.
    "include/strix/dist/lockstep_hybrid_hip.hpp",  # Stream-ordered HIP row and column joins.
    "include/strix/dist/lockstep_link_hip.hpp",  # Stream-ordered HIP exchange.
    "include/strix/dist/lockstep_head_hip.hpp",  # HIP split greedy projection.
    "src/moe_core/expert_window_scan_hip.hpp",  # Shared HIP expert mask scan.
    "src/dist/lockstep_slots_hip.hpp",  # HIP launch binding for cooperative expert slots.
    "src/moe_core/lockstep_ep_hip.hpp",  # HIP partition, wire packing and combine.
    "include/strix/dist/cooperative_channel_hip.hpp",  # HIP async cooperative channel and device frame publish helper.
    "include/strix/dist/gpu_direct.hpp",
    "include/strix/dist/gpu_direct_copy.hpp",
    "include/strix/dist/host_copy.hpp",
    "include/strix/dist/lockstep_link_hip.hpp",  # Native HIP stream and transport binding.
    "include/strix/dist/staged_ready_hip.hpp",
    "include/strix/dist/staged_ready_kernels.hpp",
    "include/strix/gdn_recurrent_layout_diagnostic.hpp",
    "include/strix/glm/engine.hpp",
    "include/strix/hip/legacy_intrinsics.hpp",
    "include/strix/hip/legacy_launch.hpp",
    "include/strix/minimax/engine.hpp",
    "include/strix/moe_batched_activation_diagnostic.hpp",
    "include/strix/pair/handshake_hip.hpp",
    "include/strix/pair/producer_publish_hip.hpp",
    "include/strix/pinned_host.hpp",
    "include/strix/qwen35/cuda_engine.hpp",
    "include/strix/qwen35/cuda_spec.hpp",
    "include/strix/spec/mtp/hip_mtp_native_validation.hpp",
    "include/strix/spec/mtp/hip_mtp_prime_rows.hpp",
    "include/strix/spec/mtp/hip_mtp_target_checkpoint.hpp",
    "src/attn_core/cache_rows.hpp",
    "src/attn_core/cache_shadow.hpp",
    "src/attn_core/chunk_decode.hpp",
    "src/attn_core/chunk_exact_combine.hpp",
    "src/attn_core/decode_qkv_post_hip.hpp",
    "src/core/bf16_fixed_trace_hip.hpp",  # HIP body of the BF16 fixed WMMA determinism trace (rf_candet7).  # HIP body of the fused decode QKV post kernels.
    "src/core/bf16_lm_head_greedy_hip.hpp",  # HIP fused BF16 softcap greedy LM-head slice launcher.
    "src/core/lds_barrier.hpp",  # HIP LDS-only workgroup barrier body (sdense3).
    "src/core/packed_f16_prefill.hpp",  # HIP launch of the packed FP16 prefill panels (kernel body included by HIP TUs).
    "src/attn_core/select_mark_radix_hip.hpp",  # HIP radix selection body.
    "src/attn_core/paged_kv_block_tiled.hpp",  # __HIPCC__-guarded HIP append / gather / seal kernels of the block-tiled paged KV.
    "src/attn_core/paged_kv_hybrid.hpp",  # __HIPCC__-guarded HIP kernels and launches of the hybrid paged KV policy.
    "src/attn_core/paged_kv_engine_exec.hpp",  # __HIPCC__-guarded HIP execution helpers of the paged KV engine binding.
    "src/xport/exchange_join_hip.hpp",  # HIP pack / join kernels and launchers of the wire-format exchange.
    "src/xport/pair_exchange_adapter_hip.hpp",  # HIP device adapter of the pair wire-format exchange.
    "src/core/hc_prompt_wmma.hpp",  # HIP launch of the HC prompt WMMA coefficient narrowing.
    "src/attn_core/bf16_relative_bias_prefill.hpp",  # HIP body of the TURBO prefill attention.
    "src/attn_core/split_kv_window_decode.hpp",  # HIP body of the TURBO split-KV window drafter attention.
    "src/attn_core/compressor_pool.hpp",
    "src/attn_core/dense_decode.hpp",
    "src/attn_core/shadow_kv_read.hpp",
    "src/attn_core/split_decode.hpp",
    "src/attn_core/split_decode_e4m3.cuh",
    "src/attn_core/split_gate.hpp",
    "src/attn_core/tagged_block_attention.hpp",
    "src/attn_core/dense_decode_flash.hpp",
    "src/attn_core/dense_flash_prefill.hpp",
    "src/attn_core/eager_selected.hpp",
    "src/attn_core/eager_softmax.hpp",
    "src/attn_core/fp4_index_rows.hpp",
    "src/attn_core/group_pool.hpp",
    "src/attn_core/group_score_scan.hpp",
    "src/attn_core/group_select_kernel.hpp",
    "src/attn_core/index_score_band.hpp",
    "src/attn_core/index_score_wmma.hpp",
    "src/attn_core/kv_publication_device.hpp",  # HIP / CUDA staged FP32 KV publication kernels.
    "src/attn_core/kv_pack_head.hpp",  # CUDA / HIP packed KV head codec bodies (paged and linear appends).
    "src/attn_core/kv_q_read.hpp",  # HIP body of the quantised KV read.
    "src/attn_core/paged_prepared_kv.hpp",  # CUDA / HIP paged KV append kernels and their launch.
    "src/attn_core/q4_kv_prelude_device.hpp",  # CUDA / HIP fused Q4_0 prelude.
    "src/attn_core/relu_score_screen_device.hpp",  # CUDA / HIP exact score candidate kernels.
    "src/attn_core/masks.hpp",
    "src/attn_core/prepared_bf16_attention.hpp",
    "src/attn_core/recurrent_gated_rms.hpp",
    "src/attn_core/output_gate_hip.hpp",  # HIP body and launch of the shared sigmoid output gate.
    "src/attn_core/prepared_gqa_glue_hip.hpp",  # HIP body and launch of the grouped prepared-GQA decode glue.
    "src/attn_core/prepared_gqa_residual_hip.hpp",  # HIP launch of the lane post convolution with the residual add.
    "src/attn_core/hip_decode_wmma.hpp",  # HIP WMMA decode / verify attention body and its launch.
    "src/attn_core/cohort_form_kernel_hip.hpp",  # HIP entry point of the shared cohort attention forms.
    "src/core/row_weight_activations.hpp",  # CUDA/HIP body of the W8A8 per-row activation quantizer.
    "src/moe_core/hip_microscaled_wmma.hpp",  # HIP register-fed wave32 WMMA body of grouped microscaled MoE.
    "src/moe_core/cooperative_ep_plan_hip.hpp",  # HIP single-CTA cooperative EP2 expert partitioner and join kernels.
    "src/attn_core/select.hpp",
    "src/attn_core/select_merge.hpp",  # HIP windowed indexer merge kernel on the shared select policies.
    "src/attn_core/select_radix3.hpp",
    "src/attn_core/select_threshold.hpp",
    "src/attn_core/selected_exact_mla.hpp",
    "src/attn_core/absorbed_mla_flash_prefill.hpp",  # HIP multi-query absorbed FlashMLA prefill kernel and launcher.
    "src/attn_core/sparse_flash_keys.hpp",
    "src/attn_core/sparse_flash_keysplit.hpp",
    "src/attn_core/sparse_flash_rowgroup.hpp",
    "src/attn_core/sparse_flash_wmma.hpp",
    "src/attn_core/value_head_mix.hpp",
    "src/attn_core/wmma_types.hpp",
    "src/core/a4_tiles.hpp",
    "src/core/backend_hip.hpp",
    "src/core/controller_block_rows.hpp",  # HIP launch of the block-per-row residual controller.
    "src/core/decode_readback_hip.hpp",  # HIP events and streams of the decode token readback.
    "src/core/decoded_f16_staging.hpp",  # HIP launch of the decoded FP16 row-image staging.
    "src/core/dense_pair_rows_hip.hpp",  # HIP kernel and launch of the paired dense rows.
    "src/core/dense_linear.hpp",
    "src/core/dense_linear_iu4.hpp",
    "src/core/embedding_rows_hip.hpp",  # HIP embedding row gather kernel.
    "src/core/f16_dense_iu4.hpp",
    "src/core/f16_dense_q8a8.hpp",
    "src/core/f16_dense_tall.hpp",
    "src/core/f16_dense_tall_hilo.hpp",
    "src/core/f16_tile_gemm.hpp",
    "src/core/f16_tile_gemm_small.hpp",  # HIP launch for the small-M schedule.
    "src/core/fma_bf16_rows.hpp",
    "src/core/fma_rows.hpp",
    "src/core/fma_rows_chunked.hpp",
    "src/core/gemv_rows.hpp",
    "src/core/gemv_tree.hpp",  # HIP block-tree GEMV body of the launchers' reference projections.
    "src/core/hadamard.hpp",
    "src/core/hc_collapse_rms.hpp",  # HIP-only collapse/RMS kernel and launch.
    "src/core/hc_core.hpp",
    "src/core/hc_expand_rows.hpp",
    "src/core/hc_lane_chain.hpp",
    "src/core/hc_packed_rows.hpp",
    "src/core/hip_bf16_embedding_rows.hpp",
    "src/core/hip_block_arrival.hpp",  # HIP block-arrival counters of the grouped microscaled MoE kernels.
    "src/core/microscaled_pretile.hpp",  # host N128 pretile plan + its HIP staging body (__HIPCC__ only).
    "src/core/hip_host_ready.hpp",
    "src/core/hip_row_compaction.hpp",  # HIP staging copies of the tensor-parallel state compaction.
    "src/core/hip_screened_head.hpp",
    "src/core/hip_tiered_head.hpp",  # HIP entry point of the tiered screened-head trait.
    "src/core/tiered_head_device.hpp",  # Wave32 and warp kernels, instantiated by the two launchers.
    "src/core/tiered_head_resident.hpp",  # Device buffer owner and native stream binding.
    "src/core/hip_weight_uploader.hpp",
    "src/core/integer_projection_device.hpp",  # CUDA/HIP bodies of the signed integer projection images.
    "src/core/i4_shadow.hpp",
    "src/core/iu4a4_dense.hpp",
    "src/core/iu4a4_projections.hpp",
    "src/core/loop_adapter_device.hpp",  # HIP / CUDA device bodies of the loop adapter.
    "src/core/lowprec_resident_projection.hpp",  # CUDA / HIP resident INT8 / E4M3 / groupwise projection launch glue.
    "src/core/lowbit_f16_staging.hpp",  # HIP FP16 staging and packed-code operands.
    "src/core/moe_i4_chain.hpp",
    "src/core/null_ulp.hpp",  # host / device one-ulp null; its HIP launch is the device half.
    "src/core/ordered_reduce.hpp",
    "src/core/pointwise.hpp",
    "src/core/q8_f16_staging.hpp",
    "src/core/recurrent_slot_store_hip.hpp",  # HIP allocation for the SDK-free recurrent slot layout.
    "src/core/residual_mix.hpp",
    "src/core/residual_transition_hip.hpp",  # Only the HIP kernel and launcher.
    "src/core/resident_greedy.hpp",  # Native HIP/CUDA buffers, pinned replies and selector binding.
    "src/core/short_convolution.hpp",
    "src/core/short_convolution_residual_hip.hpp",  # HIP kernel and launch of the fused convolution residual.
    "src/core/tp_join.hpp",
    "src/core/trellis_codec.hpp",
    "src/core/token_sampling_device_body.inl",
    "src/core/w4a16.hpp",
    "src/core/weight_decode.hpp",
    "src/core/wmma_tiled.hpp",
    "src/moe_core/decode.hpp",
    "src/moe_core/decode_schedule.hpp",  # Neutral schedule math; its __HIPCC__ block includes the HIP runtime.
    "src/moe_core/device_grouped_plan.hpp",
    "src/moe_core/device_plan.hpp",
    "src/moe_core/exl3_trellis.hpp",
    "src/moe_core/expert_activation.hpp",
    "src/moe_core/expert_rows_plan.hpp",
    "src/moe_core/grouped_a8_f16.hpp",
    "src/moe_core/microscaled_expert_batch_decode.hpp",  # HIP/CUDA bodies and launches of the grouped decode.
    "src/moe_core/grouped_dispatch.hpp",
    "src/moe_core/grouped_integer_decode.hpp",
    "src/moe_core/grouped_integer_projection.hpp",  # HIP/CUDA launch of the grouped integer expert projections.
    "src/moe_core/grouped_iu4a4.hpp",  # Native launch binding; grouped_iu4a4_contract.hpp and plan remain checked.
    "src/moe_core/grouped_microscaled.hpp",
    "src/moe_core/grouped_mxfp4_dispatch.hpp",
    "src/moe_core/grouped_row_iu4.hpp",  # HIP launch of the grouped rotated IU4 expert rows.
    "src/moe_core/grouped_rot_lut_f16.hpp",  # HIP fetch / convert body of the rot-lut decoder of the grouped FP16 tile.
    "src/moe_core/grouped_rows.hpp",
    "src/moe_core/grouped_row_image.hpp",  # HIP launch of the grouped row-image expert tile.
    "src/moe_core/microscaled_r1.hpp",
    "src/moe_core/microscaled_r1_sp_launch.hpp",  # HIP launches of the Strix pack (SP2/SP3) expert body.
    "src/moe_core/route.hpp",
    "src/moe_core/route_prune.hpp",
    "src/moe_core/route_tap_hip.hpp",
    "src/moe_core/router_logit_projection_kernel.hpp",  # HIP-only route projection body; the neutral router_logit_projection.hpp remains SDK-free.
    "src/moe_core/route_wave_kernel.hpp",
    "src/moe_core/route_wave_split.hpp",
    "src/moe_core/split_trellis_kernels.hpp",  # HIP split-K expert bodies shared from the DeepSeek K2 adapter.
    "include/strix/dist/int8_g256_wire_hip.hpp",
    "src/xport/bf16_wire_hip.hpp",
    "src/xport/int8_g256_wire_hip.hpp",
    "src/xport/channel_device.hpp",
    "src/xport/channel_hip.hpp",
    "src/xport/device_crc32c.hpp",
    "src/xport/exchange_format_hip.hpp",
    "src/xport/hip_bulk_channel.hpp",  # HIP bulk pair transport (device copies and kernels).
    "src/xport/hip_bulk_channel_impl.hpp",
    "src/xport/hip_channel_runtime.hpp",
    "src/xport/hip_pipe_staging.hpp",
    "src/xport/hip_state_staging.hpp",
    "src/xport/kvshard_channel_hip.hpp",
    "src/xport/pair_device_link.hpp",
    "src/xport/stream_retirement.hpp",  # HIP stream query of the channel retirement.
    "src/xport/selected_row_split_hip.hpp",  # HIP pack / unpack kernels of the selected-row split wire.
    "src/xport/tp_gather_hip.hpp",
    "src/xport/tp_join_bf16_hip.hpp",
    "src/xport/tp_join_exec_hip.hpp",
    "src/xport/tp_join_map_hip.hpp",
    # Native launch headers added by the integ/next-20 folds (HIP/CUDA bodies and launches).
    "src/attn_core/index_score_decode_hip.hpp",
    "src/attn_core/prepared_bf16_cohort.hpp",
    "src/attn_core/prepared_bf16_long_context.hpp",
    "src/attn_core/prepared_bf16_blocks.hpp",  # HIP launch of the unsplit DFlash block batch.
    "include/strix/serve/cohort_draft_context_hip.hpp",  # HIP body of the deferred wide draft context.
    "include/strix/serve/pair_sampled_windows_hip.hpp",  # HIP binding of the paired sampled-window exchange.
    "src/core/hip_tile_resources.hpp",
    "src/core/resident_q8_rows.hpp",  # Per-backend resident Q8 row launches; its CUDA branch binds the SP4 MMA1 rows.
    "src/core/wmma_tiled_panel_hip.hpp",
    "src/moe_core/slot_owner_join.hpp",  # HIP slot owner join of the split-weight pair pass.
    "src/xport/tp_rows_join_hip.hpp",
    "include/strix/device/hip_completion_wait.hpp",  # HIP event/stream completion wait (cx-gpupoll).
    "include/strix/spec/mtp/hip_mtp_target_window.hpp",  # HIP resident draft handoff event (cx-sw01).
    "src/attn_core/select_mark_radix_hip.hpp",  # HIP radix selection body shared by the MSA kernels.
    "src/moe_core/hip_h32.hpp",  # HIP H32 IQ4_NL expert lane exchange.
    "src/core/hc_prompt_wmma.hpp",  # HIP launch of the ragged FP32 HC dense WMMA projections (cx-pf-mmglm).
    "src/core/packed_f16_prefill.hpp",  # HIP launch of the packed FP16 prompt weight staging (cx-pf-ink).
    "src/core/mxfp8_quant_hip.hpp",  # HIP expansion of MXFP8 rows (contract: mxfp8_quant.hpp).
    "src/xport/bf16_exchange_hip.hpp",  # HIP stream-ordered BF16 wire conversion.
    # Native HIP/CUDA/device headers and guarded launch bodies.
    "include/strix/core/steering_hook.hpp",  # __HIPCC__/__CUDACC__-guarded steering kernel launch (dim3).
    "include/strix/dist/mapped_reduction_hip.hpp",  # HIP mapped reduction kernels and stream/event helpers.
    "include/strix/exec/cuda_prompt_graph.hpp",  # CUDA graph capture/exec helpers for prompts.
    "include/strix/exec/dense_step_device.hpp",  # Device __half dense step helpers.
    "include/strix/exec/gqa_step_device.hpp",  # Device __half GQA step helpers.
    "include/strix/weight/formats/fractional_wmma.hpp",  # HIP WMMA fractional format kernels and launches.
    "include/strix/weight/formats/packed_four_device.hpp",  # HIP/CUDA packed-four device codecs.
    "include/strix/weight/formats/packed_four_tile.hpp",  # CUDA BF16/FP8 packed-four tile helpers.
    "src/core/streaming_weight_load.hpp",  # HIP runtime streaming weight load helper.
    "src/moe_core/hip_e2m1.hpp",  # HIP E2M1 MoE helper.
    "src/moe_core/hip_moe_int4_g128_w4a4.hpp",  # HIP INT4 g128 W4A4 MoE kernels and launches.
    "src/moe_core/hip_router_bf16_hilo_wmma.hpp",  # HIP BF16 hi/lo WMMA router kernels and launches.
    "src/xport/prefill_join_hip.hpp",  # HIP prefill join runtime helpers.
}
# Only the explicit device branches of these headers may use SDK declarations.
# Keep checking host helpers and fallback branches in the same file.
MIXED_HEADERS = {
    "include/strix/core/batch_norm_kernels.cuh",
    "include/strix/core/bf16_cast_kernels.cuh",
    "include/strix/core/gdp_state_fp16.hpp",
    "include/strix/core/hc_write_kernels.cuh",
    "include/strix/core/moe_wave32_gemv.cuh",
    "include/strix/core/nvfp4_gemv.cuh",
    "include/strix/core/screen_head_iu4_device.cuh",
    "include/strix/core/screen_head_rot.hpp",
    "include/strix/core/screen_head_rot_device.cuh",
    "include/strix/core/strided_batched_gemm.hpp",
    "include/strix/core/warp_reduce_inline.cuh",
    "include/strix/hip/core/argmax_reduce_final.cuh",
    "include/strix/hip/core/b17_decode.cuh",
    "include/strix/hip/core/dsa_index_select.cuh",
    "include/strix/hip/core/dsa_selected_pf.cuh",
    "include/strix/hip/core/dsa_union_pf.cuh",
    "include/strix/hip/core/f32_to_x16_fast.cuh",
    "include/strix/hip/core/gather_f32_rows.cuh",
    "include/strix/hip/core/gdp6_conv_l2_epilogue.cuh",
    "include/strix/hip/core/gdp_direct_pf.cuh",
    "include/strix/hip/core/hc_x16_writer.cuh",
    "include/strix/hip/core/hw_queue_probe.hpp",
    "include/strix/hip/core/iu4_col_sparse_wide.cuh",
    "include/strix/hip/core/iu4_k4096.cuh",
    "include/strix/hip/core/iu4_k4096_col_sparse.cuh",
    "include/strix/hip/core/iu4_regw_pf.cuh",
    "include/strix/hip/core/moe_regw_pf.cuh",
    "include/strix/hip/core/moe_w2_pair_sparse.cuh",
    "include/strix/hip/core/nvfp4_plane_gemm.cuh",
    "include/strix/hip/core/rms_norm_rows.cuh",
    "include/strix/hip/core/shortcut_overlap_hip.cuh",
    "include/strix/models/nemochonk/nano_shortcut_overlap_runtime.hpp",
    "include/strix/models/nemochonk/nano_w2_pair_sparse_bind.hpp",
    "include/strix/moe/bitplane_w1_cuda.cuh",
    "include/strix/moe/w2_pair_binding.hpp",
    "include/strix/moe/w2_pair_block.cuh",
    "include/strix/tinyasr/zipformer_device.cuh",
}
COMMENT_OR_LITERAL = re.compile(
    r"""(?P<comment>//[^\r\n]*|/\*[\s\S]*?\*/)|"(?:\\.|[^"\\\r\n])*"|'(?:\\.|[^'\\\r\n])*'"""
)
SDK_INCLUDE = re.compile(
    r'^[ \t]*#[ \t]*include[ \t]*[<"](?:hip/|cuda[/_.]|driver_types\.h|vector_types\.h|'
    r'device_launch_parameters\.h|(?:CL/)?sycl[/_.]|hipblas|rocblas|cublas|cufft|'
    r'nvrtc|hiprtc|level_zero/)[^>"\r\n]*[>"]',
    re.MULTILINE,
)
SDK_TYPE = re.compile(
    r"\b(?:hip[A-Z]\w*_t|hipDeviceptr_t|hipMemcpyKind|hipStreamCaptureMode|"
    r"hipMemAllocation\w*|hipMemLocation|cuda[A-Z]\w*_t|cudaDeviceProp|cudaMemcpyKind|"
    r"CU(?:device|stream|event|context|result|module|function|deviceptr|graph\w*|"
    r"uuid|linkState|mem\w+)|dim3|__half2?|__hip_bfloat16|__nv_bfloat162?)\b|\bsycl[ \t]*::"
)


def blank(match):
    return re.sub(r"[^\r\n]", " ", match[0])


def device_lines(source):
    guards = []
    for number, line in enumerate(source.splitlines(), 1):
        directive = re.match(r"\s*#\s*(if|ifdef|ifndef|elif|else|endif)\b(.*)", line)
        if directive:
            kind, condition = directive.groups()
            if kind in ("endif", "elif", "else") and guards:
                guards.pop()
            if kind != "endif":
                guards.append(condition.strip() in {
                    "defined(__HIP_PLATFORM_AMD__) && defined(__HIPCC__)",
                    "__HIPCC__", "__CUDACC__", "defined(__HIPCC__)", "defined(__CUDACC__)",
                    "defined(__CUDA_ARCH__)", "defined(__HIP_DEVICE_COMPILE__)",
                    "defined(__HIPCC__) || defined(__CUDACC__)",
                    "defined(__CUDACC__) || defined(__HIPCC__)",
                    "defined(__HIPCC__) && __has_include(<hipblas/hipblas.h>)",
                    "defined(__CUDACC__) && !defined(__HIPCC__) && __has_include(<cublas_v2.h>)",
                } and kind in ("if", "ifdef", "elif"))
        elif any(guards):
            yield number


def main(root):
    violations = []
    for directory in SHARED_ROOTS:
        tree = root / directory
        if not tree.is_dir():
            raise ValueError(f"Missing header directory {tree}")
        for path in sorted(tree.rglob("*")):
            relative = path.relative_to(root).as_posix()
            if path.suffix not in HEADER_SUFFIXES or relative.startswith(NATIVE_PREFIXES) or relative in NATIVE_HEADERS:
                continue
            source = path.read_text(encoding="utf-8-sig")
            without_comments = COMMENT_OR_LITERAL.sub(
                lambda match: blank(match) if match["comment"] else match[0], source
            )
            without_literals = COMMENT_OR_LITERAL.sub(blank, source)
            native = set(device_lines(without_literals)) if relative in MIXED_HEADERS else set()
            for pattern, code in ((SDK_INCLUDE, without_comments), (SDK_TYPE, without_literals)):
                for match in pattern.finditer(code):
                    line = source.count("\n", 0, match.start()) + 1
                    if line in native:
                        continue
                    violations.append(f"{relative}:{line}: {match[0].strip()}")
    if violations:
        print("SDK declarations in shared headers:", *violations, sep="\n", file=sys.stderr)
    return bool(violations)


if __name__ == "__main__":
    sys.exit(main(Path(sys.argv[1])))
