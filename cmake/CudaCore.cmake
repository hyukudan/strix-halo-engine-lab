# Shared CUDA core (model-agnostic kernels: dense rows, norms, rope, decode attention, GDN decode).
# Usable from the full build (-DSTRIX_CUDA_CORE=ON) and standalone (-DSTRIX_CUDA_CORE_ONLY=ON, CUDA language only).
if(TARGET strix_cuda_core_kernels)
    return()
endif()
include("${CMAKE_CURRENT_LIST_DIR}/StrixCudaArchs.cmake")
strix_cuda_arch_defaults()
enable_language(CUDA)
# A mixed build can load a pre-SM90 image where PDL instructions are absent.
if(CMAKE_CUDA_ARCHITECTURES MATCHES "(^|;)([0-8][0-9]|all|all-major|native)(-real|-virtual)?(;|$)")
    add_compile_definitions(STRIX_CUDA_CHECK_PDL_IMAGE=1)
endif()
include(CTest)
if(STRIX_CUDA_CORE_ONLY AND BUILD_TESTING)
    add_compile_definitions("$<$<COMPILE_LANGUAGE:CUDA>:STRIX_STRICT_GRAPH_CAPTURE=1>")
endif()
include("${CMAKE_CURRENT_LIST_DIR}/CudaTokenSampling.cmake")
include("${CMAKE_CURRENT_LIST_DIR}/CoreRowsPlan.cmake")
include("${CMAKE_CURRENT_LIST_DIR}/CoreTieredHead.cmake")
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CUDA_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
if(WIN32)
    add_compile_definitions(NOMINMAX WIN32_LEAN_AND_MEAN _CRT_SECURE_NO_WARNINGS)
endif()
if(MSVC)
    add_compile_options($<$<COMPILE_LANGUAGE:CXX>:/EHsc> $<$<COMPILE_LANGUAGE:CXX>:/utf-8> $<$<COMPILE_LANGUAGE:CXX>:/Zc:preprocessor>)
endif()
get_filename_component(_cc_root "${CMAKE_CURRENT_LIST_DIR}/.." ABSOLUTE)
# The portable object keeps host planning and generic rows available without
# native NVFP4 images.
if(STRIX_CUDA_NVFP4_ARCHITECTURES)
    set(_cc_fp4_sources ${_cc_root}/src/cuda/core/nvfp4_tile.cu ${_cc_root}/src/cuda/core/grouped_w4a4.cu)
else()
    set(_cc_fp4_sources ${_cc_root}/src/cuda/core/nvfp4_refusal.cu)
endif()
add_library(strix_cuda_core_fp4 OBJECT ${_cc_root}/src/cuda/core/dense/nvfp4.cu ${_cc_fp4_sources})
strix_cuda_nvfp4_images(strix_cuda_core_fp4 TRUE)
target_include_directories(strix_cuda_core_fp4 PUBLIC ${_cc_root}/include)
target_include_directories(strix_cuda_core_fp4 PRIVATE ${_cc_root}/src)
target_compile_options(strix_cuda_core_fp4 PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--fmad=false;--prec-div=true;--prec-sqrt=true;--ftz=false>)
if(MSVC)
    target_compile_options(strix_cuda_core_fp4 PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/EHsc,/Zc:preprocessor,/utf-8>)
endif()
# The H64 pair formats on the shared warp32 walks: rot-lut325, rot-lut275 and rot-lut225.
if(NOT TARGET strix_cuda_rot_lut325)
    add_library(strix_cuda_rot_lut325 STATIC ${_cc_root}/src/cuda/core/rot_lut325_cuda.cu ${_cc_root}/src/cuda/core/rot_lut275_cuda.cu
        ${_cc_root}/src/cuda/core/rot_lut225_cuda.cu)
    target_include_directories(strix_cuda_rot_lut325 PUBLIC ${_cc_root}/include PRIVATE ${_cc_root}/src)
    target_compile_options(strix_cuda_rot_lut325 PRIVATE
        $<$<COMPILE_LANGUAGE:CUDA>:--fmad=false;--prec-div=true;--prec-sqrt=true;--ftz=false>)
endif()
add_executable(strix-cuda-rot-lut325-bench EXCLUDE_FROM_ALL ${_cc_root}/tools/bench/rot_lut325_bandwidth.cpp)
target_compile_definitions(strix-cuda-rot-lut325-bench PRIVATE STRIX_ROT325_BENCH_CUDA=1)
target_link_libraries(strix-cuda-rot-lut325-bench PRIVATE strix_cuda_rot_lut325 strix-weight CUDA::cudart)
if(BUILD_TESTING)
    add_executable(strix-cuda-rot-lut325-tests ${_cc_root}/tests/cuda_core/rot_lut325_tests.cu)
    target_link_libraries(strix-cuda-rot-lut325-tests PRIVATE strix_cuda_rot_lut325 strix-weight)
    add_test(NAME strix-cuda-rot-lut325-tests COMMAND strix-cuda-rot-lut325-tests)
    set_tests_properties(strix-cuda-rot-lut325-tests PROPERTIES SKIP_RETURN_CODE 77 LABELS "gpu;cuda")
    add_executable(strix-cuda-rot-lut275-tests ${_cc_root}/tests/cuda_core/rot_lut275_tests.cu)
    target_link_libraries(strix-cuda-rot-lut275-tests PRIVATE strix_cuda_rot_lut325 strix-weight)
    add_test(NAME strix-cuda-rot-lut275-tests COMMAND strix-cuda-rot-lut275-tests)
    set_tests_properties(strix-cuda-rot-lut275-tests PROPERTIES SKIP_RETURN_CODE 77 LABELS "gpu;cuda")
    add_executable(strix-cuda-rot-lut225-tests ${_cc_root}/tests/cuda_core/rot_lut225_tests.cu)
    target_link_libraries(strix-cuda-rot-lut225-tests PRIVATE strix_cuda_rot_lut325 strix-weight)
    add_test(NAME strix-cuda-rot-lut225-tests COMMAND strix-cuda-rot-lut225-tests)
    set_tests_properties(strix-cuda-rot-lut225-tests PROPERTIES SKIP_RETURN_CODE 77 LABELS "gpu;cuda")
    add_executable(strix-cuda-rot-lut325-moe-tests ${_cc_root}/tests/cuda_core/rot_lut325_moe_tests.cpp)
    target_link_libraries(strix-cuda-rot-lut325-moe-tests PRIVATE strix_cuda_rot_lut325 strix-weight CUDA::cudart)
    strix_apply_target_warnings(strix-cuda-rot-lut325-moe-tests)
    add_test(NAME strix-cuda-rot-lut325-moe-tests COMMAND strix-cuda-rot-lut325-moe-tests)
    set_tests_properties(strix-cuda-rot-lut325-moe-tests PROPERTIES SKIP_RETURN_CODE 77 LABELS "gpu;cuda;exactness")
    add_executable(strix-cuda-rot-lut275-moe-tests ${_cc_root}/tests/cuda_core/rot_lut275_moe_tests.cpp)
    target_link_libraries(strix-cuda-rot-lut275-moe-tests PRIVATE strix_cuda_rot_lut325 strix-weight CUDA::cudart)
    strix_apply_target_warnings(strix-cuda-rot-lut275-moe-tests)
    add_test(NAME strix-cuda-rot-lut275-moe-tests COMMAND strix-cuda-rot-lut275-moe-tests)
    set_tests_properties(strix-cuda-rot-lut275-moe-tests PROPERTIES SKIP_RETURN_CODE 77 LABELS "gpu;cuda;exactness")
    add_executable(strix-cuda-rot-lut225-moe-tests ${_cc_root}/tests/cuda_core/rot_lut225_moe_tests.cpp)
    target_link_libraries(strix-cuda-rot-lut225-moe-tests PRIVATE strix_cuda_rot_lut325 strix-weight CUDA::cudart)
    strix_apply_target_warnings(strix-cuda-rot-lut225-moe-tests)
    add_test(NAME strix-cuda-rot-lut225-moe-tests COMMAND strix-cuda-rot-lut225-moe-tests)
    set_tests_properties(strix-cuda-rot-lut225-moe-tests PROPERTIES SKIP_RETURN_CODE 77 LABELS "gpu;cuda;exactness")
endif()

add_library(strix_cuda_core_kernels STATIC
    $<TARGET_OBJECTS:strix_cuda_core_fp4>
    ${_cc_root}/src/cuda/core/dense/dense.cu
    ${_cc_root}/src/cuda/core/head_tiered.cu
    ${_cc_root}/src/cuda/core/dense/chunk16_linear.cu
    ${_cc_root}/src/cuda/core/dense/dense_mma.cu
    ${_cc_root}/src/cuda/core/dense/controller_block_wide_cuda.cu
    ${_cc_root}/src/cuda/core/dense/q8_a8_packed.cu
    ${_cc_root}/src/cuda/core/dense/q8_a8_decode.cu
    ${_cc_root}/src/cuda/core/dense/q8_a8_imma.cu
    ${_cc_root}/src/cuda/core/dense/dense_big.cu
    ${_cc_root}/src/cuda/core/norms/norms.cu
    ${_cc_root}/src/cuda/core/norms/rope.cu
    ${_cc_root}/src/cuda/core/vision/vision_tower.cu  # FP32 vision tower kernels (vision::CudaEncoder)
    ${_cc_root}/src/cuda/core/attn_production.cu
    ${_cc_root}/src/cuda/core/attn_flash.cu
    ${_cc_root}/src/cuda/core/attn_flash_decode_split.cu  # FAST decode key split of the prepared D128 flash
    ${_cc_root}/src/cuda/core/attn_flash8.cu
    ${_cc_root}/src/cuda/core/recur_parity.cu
    ${_cc_root}/src/cuda/core/recur_chunk.cu  # FAST chunked GDN prefill (gdn-chunk16-f32-v1)
    ${_cc_root}/src/cuda/core/attn_decode.cu  # decode_position_split (attn_core/position_split.hpp) and the decode kernels
    ${_cc_root}/src/cuda/core/recur_decode.cu  # enqueue_decode_replay_step (GDN decode replay step)
    ${_cc_root}/src/cuda/core/mamba2_decode.cu  # Cascade-3 Mamba-2 fused decode + transactional replay
    ${_cc_root}/src/cuda/core/mamba2_chunk.cu  # Cascade-3 Mamba-2 chunked SSD prefill
    ${_cc_root}/src/cuda/core/moe_grouped_csr.cu  # Sync-free device CSR + grouped BF16/FP8/NVFP4 MoE GEMM
    ${_cc_root}/src/cuda/core/amd_math_tables.cu  # gfx1151 math tables read by recur_decode.cu
    ${_cc_root}/src/cuda/core/step_inputs.cu  # X3 step-input scatter (plain / tree / fed rows / slots)
    ${_cc_root}/src/cuda/core/lookup_cuda.cu  # K10c token lookup family
    ${_cc_root}/src/cuda/core/spec_accept.cu  # STRIX_SPEC_DEVICE_ACCEPT greedy accept + token ring
    ${_cc_root}/src/cuda/core/embed_splice.cu  # provided embedding rows (session/embed_splice_device.hpp)
    ${_cc_root}/src/cuda/core/spec_kv_rollback.cu  # device commit by accepted length (session/kv_row_append.hpp)
    ${_cc_root}/src/cuda/core/int4_g128.cu  # native 68 B/group symmetric INT4 g128 MoE decode/union/prefill + A8
    ${_cc_root}/src/cuda/core/hc_collapse_rms.cu  # fused HC mix_partial + mix_final + collapse + RMSNorm + expand
    ${_cc_root}/src/cuda/core/engram_row_prep.cu  # Engram row_prep (bf16, i8_bf16_per_row, e4m3) + normalized_bf16 inject
    ${_cc_root}/src/cuda/core/block_chain.cu  # parallel block-drafter (DFly2) BF16 fusion & logit correction
    ${_cc_root}/src/cuda/core/mla_ops.cu)  # absorbed MLA, compressed group indexer, Q8_0 GEMV, ascending sigmoid router
option(STRIX_CUDA_EXPERIMENTAL_MMA_PDL_PREFETCH "Prefetch dense MMA weights before the PDL wait" OFF)
if(STRIX_CUDA_EXPERIMENTAL_MMA_PDL_PREFETCH)
    target_compile_definitions(strix_cuda_core_kernels PRIVATE STRIX_CUDA_EXPERIMENTAL_MMA_PDL_PREFETCH=1)
endif()
target_link_libraries(strix_cuda_core_kernels PUBLIC strix_cuda_token_sampling strix_core_rows_plan strix_tiered_head_plan strix_cuda_rot_lut325)
target_compile_definitions(strix_cuda_core_kernels PRIVATE STRIX_CUDA_HAS_SHARED_FLASH=1)
target_include_directories(strix_cuda_core_kernels PUBLIC ${_cc_root}/include PRIVATE ${_cc_root}/src)
# Identity: no FMA contraction, IEEE division and sqrt, no flush-to-zero (as the existing Qwen CUDA build).
target_compile_options(strix_cuda_core_kernels PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--fmad=false;--prec-div=true;--prec-sqrt=true;--ftz=false>)
if(MSVC)
    target_compile_options(strix_cuda_core_kernels PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/EHsc,/Zc:preprocessor,/utf-8>)
endif()

include(${CMAKE_CURRENT_LIST_DIR}/StrixDevice.cmake)
# qwen35 CUDA engine (reusable library: forward_rows / commit / MTP) + the decode CLI.
add_library(strix_qwen35_cuda STATIC
    ${_cc_root}/src/qwen35/cuda/engine.cu
    ${_cc_root}/src/qwen35/cuda/engine_decode.cu
    ${_cc_root}/src/qwen35/cuda/engine_prefill.cu
    ${_cc_root}/src/qwen35/cuda/engine_verify.cu
    ${_cc_root}/src/gguf_reader.cpp
    ${_cc_root}/src/qwen35/config.cpp ${_cc_root}/src/qwen35/family.cpp ${_cc_root}/src/model_family_registry.cpp)
target_link_libraries(strix_qwen35_cuda PUBLIC strix_cuda_core_kernels)
target_include_directories(strix_qwen35_cuda PUBLIC ${_cc_root}/include PRIVATE ${_cc_root}/src)
target_compile_options(strix_qwen35_cuda PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--fmad=false;--prec-div=true;--prec-sqrt=true;--ftz=false>)
if(MSVC)
    target_compile_options(strix_qwen35_cuda PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/EHsc,/Zc:preprocessor,/utf-8>)
endif()
include(${CMAKE_CURRENT_LIST_DIR}/StrixStateCache.cmake)  # strix_state_cache in the CUDA-core-only configuration too
# strix_session target (not a raw -lstrix_session) in the CUDA-core-only configuration too; include_guard(GLOBAL)
# makes this a no-op in the full build, which includes it earlier.
include(${CMAKE_CURRENT_LIST_DIR}/StrixSession.cmake)
add_executable(strix-magi2-prompt-export ${_cc_root}/apps/magi2_prompt_export_main.cu
    ${_cc_root}/src/serve/bpe_tokenizer.cpp)
target_link_libraries(strix-magi2-prompt-export PRIVATE strix_qwen35_cuda strix-weight strix_device strix_spec strix_state_cache)
if(MSVC)
    target_compile_options(strix-magi2-prompt-export PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/EHsc,/Zc:preprocessor,/utf-8>)
endif()

add_executable(strix-cuda-qwen35-decode ${_cc_root}/apps/cuda_qwen35_decode_main.cu)
target_link_libraries(strix-cuda-qwen35-decode PRIVATE strix_qwen35_cuda strix_device strix_spec strix_state_cache)  # promotion_scope.hpp: pack content identity
target_compile_options(strix-cuda-qwen35-decode PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--fmad=false;--prec-div=true;--prec-sqrt=true;--ftz=false>)
if(MSVC)
    target_compile_options(strix-cuda-qwen35-decode PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/EHsc,/Zc:preprocessor,/utf-8>)
endif()

# Shared multi-request decoder (serve/cohort_decode) bound to the qwen35 slots: N requests per forward, ids == solo.
add_executable(strix-cuda-qwen35-cohort ${_cc_root}/apps/cuda_qwen35_cohort_main.cu ${_cc_root}/src/serve/cohort_decode.cpp
    ${_cc_root}/src/serve/cohort_passes.cpp
    ${_cc_root}/src/spec/lane/lane_speculation.cpp ${_cc_root}/src/spec/cost/cost_table_cache.cpp ${_cc_root}/src/serve/row_budget.cpp ${_cc_root}/src/serve/step_planner.cpp
    ${_cc_root}/src/serve/conversation_keep.cpp ${_cc_root}/src/serve/prefix_directory.cpp
    ${_cc_root}/src/token_sampling.cpp ${_cc_root}/src/spec/verify/speculation_rng.cpp
    ${_cc_root}/src/spec/verify/mtp_selection_transaction.cpp)  # shared window selection (sampled/constrained lanes)
target_link_libraries(strix-cuda-qwen35-cohort PRIVATE strix_qwen35_cuda strix_spec strix_state_cache
    strix_session)  # cohort_decode retains named state through session::NamedStateCache
if(MSVC)
    target_compile_options(strix-cuda-qwen35-cohort PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/EHsc,/Zc:preprocessor,/utf-8>)
endif()

add_executable(cuda_core_test ${_cc_root}/tests/cuda_core/cuda_core_test.cu)
target_link_libraries(cuda_core_test PRIVATE strix_cuda_core_kernels)
target_compile_options(cuda_core_test PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--fmad=false;--prec-div=true;--prec-sqrt=true;--ftz=false>)
if(MSVC)
    target_compile_options(cuda_core_test PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/EHsc,/Zc:preprocessor,/utf-8>)
endif()

add_executable(spec_kv_rollback_test ${_cc_root}/tests/cuda_core/spec_kv_rollback_test.cu)
target_link_libraries(spec_kv_rollback_test PRIVATE strix_cuda_core_kernels)
target_include_directories(spec_kv_rollback_test PRIVATE ${_cc_root}/src)
target_compile_options(spec_kv_rollback_test PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--fmad=false;--prec-div=true;--prec-sqrt=true;--ftz=false>)

add_executable(qwen35_cuda_engine_test ${_cc_root}/tests/qwen35/cuda_engine_test.cu)
target_link_libraries(qwen35_cuda_engine_test PRIVATE strix_qwen35_cuda strix_spec)  # strix_spec: token-tree walk (accept_tree)
target_compile_options(qwen35_cuda_engine_test PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--fmad=false;--prec-div=true;--prec-sqrt=true;--ftz=false>)
if(MSVC)
    target_compile_options(qwen35_cuda_engine_test PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/EHsc,/Zc:preprocessor,/utf-8>)
endif()

include(${CMAKE_CURRENT_LIST_DIR}/Qwen35Spec.cmake)
add_executable(cuda_core_nvfp4_test ${_cc_root}/tests/cuda_core/nvfp4_test.cu)
target_link_libraries(cuda_core_nvfp4_test PRIVATE strix_cuda_core_kernels)
target_compile_options(cuda_core_nvfp4_test PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--fmad=false;--prec-div=true;--prec-sqrt=true;--ftz=false>)
if(MSVC)
    target_compile_options(cuda_core_nvfp4_test PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/EHsc,/Zc:preprocessor,/utf-8>)
endif()

# Fused attention decode prologue (q/k rmsnorm + rope + K/V store): bitwise vs the five launches, eager and graph replays.
add_executable(cuda_core_qk_rope_store_test ${_cc_root}/tests/cuda_core/qk_rope_store_test.cu)
target_link_libraries(cuda_core_qk_rope_store_test PRIVATE strix_cuda_core_kernels)
if(MSVC)
    target_compile_options(cuda_core_qk_rope_store_test PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/EHsc,/Zc:preprocessor,/utf-8>)
endif()

# One-row GDN window with the conv folded into the delta window: bitwise vs conv_pre + delta_window, eager and graph replays.
add_executable(cuda_core_gdn_conv_fold_test ${_cc_root}/tests/cuda_core/gdn_conv_fold_test.cu)
target_link_libraries(cuda_core_gdn_conv_fold_test PRIVATE strix_cuda_core_kernels)
if(MSVC)
    target_compile_options(cuda_core_gdn_conv_fold_test PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/EHsc,/Zc:preprocessor,/utf-8>)
endif()

# Shared R1 MoE decode kernels over launch geometries (columns per warp, runs in flight): bits vs the one-column one-run
# geometry + us per launch on synthetic top-8 experts (--check-only is the identity form).
add_executable(cuda_core_moe_r1_geometry_bench ${_cc_root}/tests/cuda_core/moe_r1_geometry_bench.cu)
target_include_directories(cuda_core_moe_r1_geometry_bench PRIVATE ${_cc_root}/src ${_cc_root}/include)
target_compile_features(cuda_core_moe_r1_geometry_bench PRIVATE cxx_std_20)
target_compile_options(cuda_core_moe_r1_geometry_bench PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--fmad=false;--prec-div=true;--prec-sqrt=true;--ftz=false>)
if(MSVC)
    target_compile_options(cuda_core_moe_r1_geometry_bench PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/EHsc,/Zc:preprocessor,/utf-8,/wd4702>)
endif()

# Shared R1 MoE decode route + plan forms: inline-routed gate_up and the expert-union rows launches, bitwise vs the
# route launch + rows launches, then graph-captured visit timings (--check-only is the identity form).
add_executable(cuda_core_moe_r1_route_union_bench ${_cc_root}/tests/cuda_core/moe_r1_route_union_bench.cu)
target_include_directories(cuda_core_moe_r1_route_union_bench PRIVATE ${_cc_root}/src ${_cc_root}/include)
target_compile_features(cuda_core_moe_r1_route_union_bench PRIVATE cxx_std_20)
target_compile_options(cuda_core_moe_r1_route_union_bench PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--fmad=false;--prec-div=true;--prec-sqrt=true;--ftz=false>)
if(MSVC)
    target_compile_options(cuda_core_moe_r1_route_union_bench PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/EHsc,/Zc:preprocessor,/utf-8,/wd4702>)
endif()

# Shared greedy head pick: identity vs the host reference + us per call (--check-only is the ctest form).
add_executable(cuda_core_head_argmax_bench ${_cc_root}/tests/cuda_core/head_argmax_bench.cu)
target_include_directories(cuda_core_head_argmax_bench PRIVATE ${_cc_root}/include)
target_compile_features(cuda_core_head_argmax_bench PRIVATE cxx_std_20)
if(MSVC)
    target_compile_options(cuda_core_head_argmax_bench PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/EHsc,/Zc:preprocessor,/utf-8>)
endif()

# Synthetic per-class CUDA decode cost table (timing only).
add_executable(strix-cuda-step-tr-bench ${_cc_root}/tests/cuda_core/step_tr_bench.cu)
target_link_libraries(strix-cuda-step-tr-bench PRIVATE strix_cuda_core_kernels)
target_include_directories(strix-cuda-step-tr-bench PRIVATE ${_cc_root}/include ${_cc_root}/src)
target_compile_features(strix-cuda-step-tr-bench PRIVATE cxx_std_20)
target_compile_options(strix-cuda-step-tr-bench PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:--fmad=false;--prec-div=true;--prec-sqrt=true;--ftz=false>)
if(MSVC)
    target_compile_options(strix-cuda-step-tr-bench PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/EHsc,/Zc:preprocessor,/utf-8>)
endif()

if(BUILD_TESTING)
    add_executable(cuda_core_tiered_head_test ${_cc_root}/tests/cuda_core/tiered_head_cuda.cu)
    target_link_libraries(cuda_core_tiered_head_test PRIVATE strix_cuda_core_kernels)
    target_include_directories(cuda_core_tiered_head_test PRIVATE ${_cc_root}/src)
    target_compile_options(cuda_core_tiered_head_test PRIVATE
        $<$<COMPILE_LANGUAGE:CUDA>:--fmad=false;--prec-div=true;--prec-sqrt=true;--ftz=false>)
    if(MSVC)
        target_compile_options(cuda_core_tiered_head_test PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/EHsc,/Zc:preprocessor,/utf-8>)
    endif()
    add_test(NAME cuda_core_tiered_head_test COMMAND cuda_core_tiered_head_test)
    set_tests_properties(cuda_core_tiered_head_test PROPERTIES LABELS "cuda;core;exactness" TIMEOUT 600
        ENVIRONMENT "STRIX_TIERED_HEAD=1;STRIX_SCREENED_HEAD=1")
endif()

# EXACT screened greedy LM head (src/cuda/core/head_screened.cuh): device test (monotone G, mapped-row identity vs the incumbent
# R=1 kernel, screened Pick == full head) and, with --bench, full vs screened timing (refused unless the tests PASS).
add_executable(cuda_core_screened_head_test ${_cc_root}/tests/cuda_core/screened_head_cuda.cu)
target_link_libraries(cuda_core_screened_head_test PRIVATE strix_cuda_core_kernels)
target_include_directories(cuda_core_screened_head_test PRIVATE ${_cc_root}/include ${_cc_root}/src)
target_compile_options(cuda_core_screened_head_test PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--fmad=false;--prec-div=true;--prec-sqrt=true;--ftz=false>)
if(MSVC)
    target_compile_options(cuda_core_screened_head_test PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/EHsc,/Zc:preprocessor,/utf-8>)
endif()

# Low-rank controller BF16 operand image on CUDA: normalize_pair_image + enqueue_bf16_dense_rows_plane vs the FP32
# operand route (one plane, three planes) bitwise, pad rows, refusals. Device test, run by the operator.
add_executable(cuda_core_controller_operand_image_test ${_cc_root}/tests/cuda_core/controller_operand_image_cuda.cu)
target_link_libraries(cuda_core_controller_operand_image_test PRIVATE strix_cuda_core_kernels)
target_include_directories(cuda_core_controller_operand_image_test PRIVATE ${_cc_root}/include ${_cc_root}/src)
target_compile_features(cuda_core_controller_operand_image_test PRIVATE cxx_std_20)
target_compile_options(cuda_core_controller_operand_image_test PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--fmad=false;--prec-div=true;--prec-sqrt=true;--ftz=false>)
if(MSVC)
    target_compile_options(cuda_core_controller_operand_image_test PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/EHsc,/Zc:preprocessor,/utf-8>)
endif()

# Long-context prefill attention bench + pipe identity check (scripts: --check-only is the ctest form).
add_executable(strix-cuda-f16-residual-decode-tests ${_cc_root}/tests/cuda_core/f16_residual_decode_tests.cu)
target_link_libraries(strix-cuda-f16-residual-decode-tests PRIVATE strix_cuda_core_kernels)
if(MSVC)
    target_compile_options(strix-cuda-f16-residual-decode-tests PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/EHsc,/Zc:preprocessor,/utf-8>)
endif()

add_executable(cuda_core_flash_bench ${_cc_root}/tests/cuda_core/flash_bench.cu)
target_link_libraries(cuda_core_flash_bench PRIVATE strix_cuda_core_kernels)
if(MSVC)
    target_compile_options(cuda_core_flash_bench PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/EHsc,/Zc:preprocessor,/utf-8>)
endif()
# Prepared D128 decode key split vs the prepared flash step path: tolerance vs a double reference, determinism, timing.
add_executable(cuda_core_decode_split_bench ${_cc_root}/tests/cuda_core/decode_split_bench.cu)
target_link_libraries(cuda_core_decode_split_bench PRIVATE strix_cuda_core_kernels)
if(MSVC)
    target_compile_options(cuda_core_decode_split_bench PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/EHsc,/Zc:preprocessor,/utf-8>)
endif()
# Lanes form of the decode key split: every lane bitwise equal to the one-row launch of that row (no model).
add_executable(cuda_core_decode_split_lanes_fixture ${_cc_root}/tests/cuda_core/decode_split_lanes_fixture.cu)
target_link_libraries(cuda_core_decode_split_lanes_fixture PRIVATE strix_cuda_core_kernels)
if(MSVC)
    target_compile_options(cuda_core_decode_split_lanes_fixture PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/EHsc,/Zc:preprocessor,/utf-8>)
endif()
# Device fixture: the planes enqueue_bf16_dense_rows reports are the planes of the tall split that ran (tall tile, FP32 row grid,
# mixed, short rows, device profile, rejected), never the requested count or a stale value.
add_executable(cuda_core_bf16_plane_report_test ${_cc_root}/tests/cuda_core/bf16_plane_report_test.cu)
target_link_libraries(cuda_core_bf16_plane_report_test PRIVATE strix_cuda_core_kernels)
target_include_directories(cuda_core_bf16_plane_report_test PRIVATE ${_cc_root}/include ${_cc_root}/src)
target_compile_options(cuda_core_bf16_plane_report_test PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--fmad=false;--prec-div=true;--prec-sqrt=true;--ftz=false>)
if(MSVC)
    target_compile_options(cuda_core_bf16_plane_report_test PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/EHsc,/Zc:preprocessor,/utf-8>)
endif()
add_executable(cuda_core_dense_big_test ${_cc_root}/tests/cuda_core/dense_big_test.cu)
target_link_libraries(cuda_core_dense_big_test PRIVATE strix_cuda_core_kernels)
target_compile_options(cuda_core_dense_big_test PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--fmad=false;--prec-div=true;--prec-sqrt=true;--ftz=false>)
if(MSVC)
    target_compile_options(cuda_core_dense_big_test PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/EHsc,/Zc:preprocessor,/utf-8>)
endif()

# Device fixture: grouped F1 rows launch (8 jobs, different inputs) == separate legacy launches, bitwise.
add_executable(cuda_core_rows_grouped_test ${_cc_root}/tests/rows/rows_grouped_test.cu)
target_link_libraries(cuda_core_rows_grouped_test PRIVATE strix_cuda_core_kernels)
target_include_directories(cuda_core_rows_grouped_test PRIVATE ${_cc_root}/include ${_cc_root}/src)
target_compile_options(cuda_core_rows_grouped_test PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--fmad=false;--prec-div=true;--prec-sqrt=true;--ftz=false>)
if(MSVC)
    target_compile_options(cuda_core_rows_grouped_test PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/EHsc,/Zc:preprocessor,/utf-8>)
endif()

# Host-only: converted-pack GGUF writer round trip (no GPU).
add_executable(gguf_pack_writer_test ${_cc_root}/tests/gguf_pack_writer_test.cpp ${_cc_root}/src/gguf_reader.cpp)
target_include_directories(gguf_pack_writer_test PRIVATE ${_cc_root}/include)

if(MSVC)
    # The host pass keeps the root MSVC exemptions of CXX targets (CMakeLists.txt: C4702 after inlined constant
    # branches, conversions enforced by the GCC -Werror build); every other /W4 warning stays an error.
    set(_cc_mini_warnings -Xcompiler=/W4,/wd4068,/wd4324,/wd4702,/wd4244,/wd4267,/wd4389,/wd4459)
    set(_cc_mini_host_werror -Xcompiler=/WX)
else()
    # nvcc emits GNU line markers in its generated host C++; -Wpedantic rejects that output.
    # Ordinary CXX targets retain the full warning set, and CUDA keeps conversion/shadow and Werror.
    set(_cc_mini_warnings -Xcompiler=-Wall,-Wextra,-Wconversion,-Wshadow)
    set(_cc_mini_host_werror -Xcompiler=-Werror)
endif()
if(NOT DEFINED STRIX_WARNINGS_AS_ERRORS OR STRIX_WARNINGS_AS_ERRORS)
    list(APPEND _cc_mini_warnings ${_cc_mini_host_werror} -Werror=all-warnings)
endif()
target_compile_options(cuda_core_bf16_plane_report_test PRIVATE "$<$<COMPILE_LANGUAGE:CUDA>:${_cc_mini_warnings}>")
target_compile_options(strix_cuda_rot_lut325 PRIVATE "$<$<COMPILE_LANGUAGE:CUDA>:${_cc_mini_warnings}>")
if(MSVC)
    target_compile_options(strix_cuda_rot_lut325 PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/EHsc,/Zc:preprocessor,/utf-8>)
endif()
if(BUILD_TESTING)
    foreach(_rl_t strix-cuda-rot-lut325-tests strix-cuda-rot-lut275-tests strix-cuda-rot-lut225-tests)
        target_compile_options(${_rl_t} PRIVATE "$<$<COMPILE_LANGUAGE:CUDA>:${_cc_mini_warnings}>")
        if(MSVC)
            target_compile_options(${_rl_t} PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/EHsc,/Zc:preprocessor,/utf-8>)
        endif()
    endforeach()
endif()

if(TARGET strix_inkling2_mini_checkpoint)
    add_library(strix_inkling2_mini_forward_cuda STATIC
        ${_cc_root}/src/inkling2/inkling2_mini_forward_attention_cuda.cu
        ${_cc_root}/src/inkling2/inkling2_mini_forward_decode_cuda.cu
        ${_cc_root}/src/inkling2/inkling2_mini_forward_prefill_cuda.cu)
    target_include_directories(strix_inkling2_mini_forward_cuda PRIVATE ${_cc_root}/src)
    target_link_libraries(strix_inkling2_mini_forward_cuda PRIVATE
        strix_cuda_core_kernels strix_inkling2_mini_checkpoint strix_core)

    add_executable(strix-inkling2-mini-cuda ${_cc_root}/apps/inkling2_mini_cuda.cu)
    target_include_directories(strix-inkling2-mini-cuda PRIVATE ${_cc_root}/src)
    target_link_libraries(strix-inkling2-mini-cuda PRIVATE strix_cuda_core_kernels strix_inkling2_mini_checkpoint strix_core strix_serve
        strix_spec_dflash strix_draft_runner strix_inkling2_mini_forward_cuda)
    if(MSVC)
        # The generated host code for this entry point exceeds the standard COFF section limit.
        target_compile_options(strix-inkling2-mini-cuda PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/bigobj>)
    endif()
    foreach(t strix-inkling2-mini-cuda strix_inkling2_mini_forward_cuda)
        target_compile_options(${t} PRIVATE
            $<$<COMPILE_LANGUAGE:CUDA>:--fmad=false;--prec-div=true;--prec-sqrt=true;--ftz=false;--expt-relaxed-constexpr>)
        target_compile_options(${t} PRIVATE "$<$<COMPILE_LANGUAGE:CUDA>:${_cc_mini_warnings}>")
        if(MSVC)
            target_compile_options(${t} PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/EHsc,/Zc:preprocessor,/utf-8>)
        endif()
    endforeach()
endif()

if(TARGET strix_spec_dflash)
    # Resident block drafter over a post-mix tap target (strix/spec/dflash/post_mix_drafter.hpp): the one CUDA
    # instantiation of the shared drafter for a target that lends its tables in their checkpoint layout (Q8_0, Q5_1,
    # Q4_K, Q6_K, BF16, F16, F32 rows read in place). An entry point binds it through the host interface and compiles
    # no drafter kernel itself.
    add_library(strix_spec_dflash_post_mix_cuda STATIC ${_cc_root}/src/spec/dflash/post_mix_drafter.cu)
    target_include_directories(strix_spec_dflash_post_mix_cuda PUBLIC ${_cc_root}/include PRIVATE ${_cc_root}/src)
    target_link_libraries(strix_spec_dflash_post_mix_cuda PUBLIC strix_spec_dflash
        PRIVATE strix_cuda_core_kernels strix_draft_runner)
    target_compile_features(strix_spec_dflash_post_mix_cuda PUBLIC cxx_std_20 cuda_std_20)
    target_compile_options(strix_spec_dflash_post_mix_cuda PRIVATE
        $<$<COMPILE_LANGUAGE:CUDA>:--fmad=false;--prec-div=true;--prec-sqrt=true;--ftz=false;--expt-relaxed-constexpr>)
    target_compile_options(strix_spec_dflash_post_mix_cuda PRIVATE "$<$<COMPILE_LANGUAGE:CUDA>:${_cc_mini_warnings}>")
    if(MSVC)
        target_compile_options(strix_spec_dflash_post_mix_cuda PRIVATE
            $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/EHsc,/Zc:preprocessor,/utf-8,/bigobj>)
    endif()
    if(BUILD_TESTING)
        add_executable(strix-cuda-dflash-post-mix-tests ${_cc_root}/tests/cuda/dflash_post_mix_tests.cu)
        target_include_directories(strix-cuda-dflash-post-mix-tests PRIVATE ${_cc_root}/include ${_cc_root}/src)
        target_link_libraries(strix-cuda-dflash-post-mix-tests PRIVATE
            strix_spec_dflash_post_mix_cuda strix_cuda_core_kernels)
        target_compile_features(strix-cuda-dflash-post-mix-tests PRIVATE cxx_std_20 cuda_std_20)
        target_compile_options(strix-cuda-dflash-post-mix-tests PRIVATE
            $<$<COMPILE_LANGUAGE:CUDA>:--fmad=false;--prec-div=true;--prec-sqrt=true;--ftz=false;--expt-relaxed-constexpr>)
        target_compile_options(strix-cuda-dflash-post-mix-tests PRIVATE "$<$<COMPILE_LANGUAGE:CUDA>:${_cc_mini_warnings}>")
        if(MSVC)
            target_compile_options(strix-cuda-dflash-post-mix-tests PRIVATE
                $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/EHsc,/Zc:preprocessor,/utf-8>)
        endif()
        add_test(NAME strix-cuda-dflash-post-mix-tests COMMAND strix-cuda-dflash-post-mix-tests)
        set_tests_properties(strix-cuda-dflash-post-mix-tests PROPERTIES SKIP_RETURN_CODE 77
            LABELS "gpu;cuda;spec;exactness")
    endif()
endif()

if(BUILD_TESTING)
    # STRIX_SPEC_DEVICE_ACCEPT kernel entry: compile-only (the host test checks the shared accept body).
    add_executable(cuda_core_spec_accept_compile ${_cc_root}/tests/cuda_core/spec_accept_compile.cu)
    target_link_libraries(cuda_core_spec_accept_compile PRIVATE strix_cuda_core_kernels)
    target_compile_options(cuda_core_spec_accept_compile PRIVATE "$<$<COMPILE_LANGUAGE:CUDA>:${_cc_mini_warnings}>")

    add_executable(cuda_core_prepared_kv_view_test ${_cc_root}/tests/cuda_core/prepared_kv_view_test.cu)
    target_link_libraries(cuda_core_prepared_kv_view_test PRIVATE strix_cuda_core_kernels)
    target_include_directories(cuda_core_prepared_kv_view_test PRIVATE ${_cc_root}/src)
    target_compile_options(cuda_core_prepared_kv_view_test PRIVATE "$<$<COMPILE_LANGUAGE:CUDA>:${_cc_mini_warnings}>")
    add_test(NAME cuda_core_prepared_kv_view_test COMMAND cuda_core_prepared_kv_view_test)
    set_tests_properties(cuda_core_prepared_kv_view_test PROPERTIES LABELS "gpu;cuda;attention;exactness")

    # Grouped BF16 expert projection, tall slab schedule: device fixture (every form bitwise the staged schedule) + no-model
    # bench (--bench [tokens]).
    add_executable(strix-cuda-grouped-tall-test ${_cc_root}/tests/moe_core/grouped_tall_cuda.cu)
    target_include_directories(strix-cuda-grouped-tall-test PRIVATE ${_cc_root}/src ${_cc_root}/include)
    target_compile_options(strix-cuda-grouped-tall-test PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--fmad=false;--prec-div=true;--prec-sqrt=true;--ftz=false>)
    target_compile_options(strix-cuda-grouped-tall-test PRIVATE "$<$<COMPILE_LANGUAGE:CUDA>:${_cc_mini_warnings}>")
    if(MSVC)
        target_compile_options(strix-cuda-grouped-tall-test PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/EHsc,/Zc:preprocessor,/utf-8>)
    endif()
    add_test(NAME strix-cuda-grouped-tall-test COMMAND strix-cuda-grouped-tall-test)
    set_tests_properties(strix-cuda-grouped-tall-test PROPERTIES LABELS "gpu;cuda;moe;exactness")
    # The default narrow decode body (r16 form, STRIX_MOE_CUDA_NARROW default 1): R1/R2/R8/R16 bits against the decode body.
    if(STRIX_CUDA_NVFP4_ARCHITECTURES)
        add_test(NAME strix-cuda-grouped-tall-narrow-smoke COMMAND strix-cuda-grouped-tall-test --narrow-smoke)
        set_tests_properties(strix-cuda-grouped-tall-narrow-smoke PROPERTIES LABELS "gpu;cuda;moe;exactness" TIMEOUT 60)
    endif()
    # Grouped W4A4 expert tile: device fixture (quantiser bitwise, projection bound) + no-model bench (--bench). sm_120a only.
    if(STRIX_CUDA_NVFP4_ARCHITECTURES)
        add_executable(strix-cuda-grouped-w4a4-test ${_cc_root}/tests/moe_core/grouped_w4a4_cuda.cu)
        target_link_libraries(strix-cuda-grouped-w4a4-test PRIVATE strix_cuda_core_kernels)
        target_include_directories(strix-cuda-grouped-w4a4-test PRIVATE ${_cc_root}/src ${_cc_root}/include)
        strix_cuda_nvfp4_images(strix-cuda-grouped-w4a4-test TRUE)
        target_compile_options(strix-cuda-grouped-w4a4-test PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--fmad=false;--prec-div=true;--prec-sqrt=true;--ftz=false>)
        if(MSVC)
            target_compile_options(strix-cuda-grouped-w4a4-test PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/EHsc,/Zc:preprocessor,/utf-8>)
        endif()
        # Small-M expert-tile policy (moeport B): plan descriptors + TilePolicy launches, rows 1..512 x TopK 8. sm_120a only.
        add_executable(strix-cuda-grouped-w4a4-small-m-test ${_cc_root}/tests/moe_core/grouped_w4a4_small_m_cuda.cu)
        target_link_libraries(strix-cuda-grouped-w4a4-small-m-test PRIVATE strix_cuda_core_kernels)
        target_include_directories(strix-cuda-grouped-w4a4-small-m-test PRIVATE ${_cc_root}/src ${_cc_root}/include)
        strix_cuda_nvfp4_images(strix-cuda-grouped-w4a4-small-m-test TRUE)
        target_compile_options(strix-cuda-grouped-w4a4-small-m-test PRIVATE "$<$<COMPILE_LANGUAGE:CUDA>:${_cc_mini_warnings}>")
        target_compile_options(strix-cuda-grouped-w4a4-small-m-test PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--fmad=false;--prec-div=true;--prec-sqrt=true;--ftz=false>)
        if(MSVC)
            target_compile_options(strix-cuda-grouped-w4a4-small-m-test PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/EHsc,/Zc:preprocessor,/utf-8>)
        endif()
        add_test(NAME strix-cuda-mxfp8-gate-quantize-test COMMAND strix-cuda-grouped-w4a4-small-m-test --fused-only)
        set_tests_properties(strix-cuda-mxfp8-gate-quantize-test PROPERTIES LABELS "gpu;cuda;moe;exactness"
            ENVIRONMENT "STRIX_CUDA_MOE_MXFP8_GATE_QUANTIZE=1" SKIP_RETURN_CODE 77 TIMEOUT 120)
        # Device vs host expert tile plan (moeport D): build kernel bytes == expert_tile_plan::build_host. Skip = 77.
        add_executable(strix-cuda-expert-tile-plan-test ${_cc_root}/tests/moe_core/expert_tile_plan_cuda.cu)
        target_include_directories(strix-cuda-expert-tile-plan-test PRIVATE ${_cc_root}/src ${_cc_root}/include)
        target_link_libraries(strix-cuda-expert-tile-plan-test PRIVATE strix_cuda_core_kernels)
        strix_cuda_nvfp4_images(strix-cuda-expert-tile-plan-test TRUE)
        target_compile_options(strix-cuda-expert-tile-plan-test PRIVATE "$<$<COMPILE_LANGUAGE:CUDA>:${_cc_mini_warnings}>")
        if(MSVC)
            target_compile_options(strix-cuda-expert-tile-plan-test PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/EHsc,/Zc:preprocessor,/utf-8>)
        endif()
        add_test(NAME strix-cuda-expert-tile-plan-test COMMAND strix-cuda-expert-tile-plan-test)
        set_tests_properties(strix-cuda-expert-tile-plan-test PROPERTIES LABELS "gpu;cuda;moe;exactness" SKIP_RETURN_CODE 77 TIMEOUT 60)
    endif()
    # Small-M grouped MXFP8 expert tile (moeport F): plan-driven m16n8k32 block-scaled E4M3 body, quantiser, rows 1..512. sm_120a only.
    if(STRIX_CUDA_NVFP4_ARCHITECTURES)
        add_executable(strix-cuda-grouped-mxfp8-small-m-test ${_cc_root}/tests/moe_core/grouped_mxfp8_small_m_cuda.cu)
        target_include_directories(strix-cuda-grouped-mxfp8-small-m-test PRIVATE ${_cc_root}/src ${_cc_root}/include)
        strix_cuda_nvfp4_images(strix-cuda-grouped-mxfp8-small-m-test TRUE)
        target_compile_options(strix-cuda-grouped-mxfp8-small-m-test PRIVATE "$<$<COMPILE_LANGUAGE:CUDA>:${_cc_mini_warnings}>")
        target_compile_options(strix-cuda-grouped-mxfp8-small-m-test PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--fmad=false;--prec-div=true;--prec-sqrt=true;--ftz=false>)
        if(MSVC)
            target_compile_options(strix-cuda-grouped-mxfp8-small-m-test PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/EHsc,/Zc:preprocessor,/utf-8>)
        endif()
    endif()
    # Low-precision GEMM and quantised KV read bodies (src/cuda/core/lowprec) against the CPU oracle; skip = 77.
    if(NOT TARGET strix_lowprec_ref)
        add_library(strix_lowprec_ref STATIC ${_cc_root}/src/cpu/lowprec_ref.cpp ${_cc_root}/src/moe_q4k_a8_contract.cpp
            ${_cc_root}/src/moe_a8_down_contract.cpp)
        target_include_directories(strix_lowprec_ref PUBLIC ${_cc_root}/include ${_cc_root}/src)
        target_link_libraries(strix_lowprec_ref PUBLIC strix-weight)
        target_compile_features(strix_lowprec_ref PUBLIC cxx_std_20)
        if(MSVC)
            target_compile_options(strix_lowprec_ref PRIVATE /fp:strict)
        else()
            target_compile_options(strix_lowprec_ref PRIVATE -fno-fast-math -ffp-contract=off)
        endif()
    endif()
    add_executable(strix-cuda-q4-kv-prelude-test ${_cc_root}/tests/attn_core/q4_kv_prelude_cuda.cu)
    target_include_directories(strix-cuda-q4-kv-prelude-test PRIVATE ${_cc_root}/include ${_cc_root}/src)
    target_compile_options(strix-cuda-q4-kv-prelude-test PRIVATE
        $<$<COMPILE_LANGUAGE:CUDA>:--fmad=false;--prec-div=true;--prec-sqrt=true;--ftz=false>)
    # KV writer variants: device reciprocal-scale NVFP4 / unit-E4M3 writers == host codecs (tests/attn_core/kv_pack_variants_cuda.cu).
    add_executable(strix-cuda-kv-pack-variants-test ${_cc_root}/tests/attn_core/kv_pack_variants_cuda.cu)
    target_include_directories(strix-cuda-kv-pack-variants-test PRIVATE ${_cc_root}/include ${_cc_root}/src)
    target_compile_options(strix-cuda-kv-pack-variants-test PRIVATE
        $<$<COMPILE_LANGUAGE:CUDA>:--fmad=false;--prec-div=true;--prec-sqrt=true;--ftz=false>)
    # Native 68 B/group int4_g128 MoE + fused HC/RMSNorm + Engram row_prep + DFly2 block_chain parity & sm_120a bench.
    add_executable(strix-cuda-hy4-kernels-tests ${_cc_root}/tests/cuda_core/hy4_kernels_tests.cu)
    if(TARGET strix_hc)
        target_link_libraries(strix-cuda-hy4-kernels-tests PRIVATE strix_hc)
    else()
        target_sources(strix-cuda-hy4-kernels-tests PRIVATE ${_cc_root}/src/hc/hc_ref.cpp)
        if(MSVC)
            set_source_files_properties(${_cc_root}/src/hc/hc_ref.cpp PROPERTIES COMPILE_OPTIONS "/fp:strict")
        else()
            set_source_files_properties(${_cc_root}/src/hc/hc_ref.cpp PROPERTIES COMPILE_OPTIONS "-fno-fast-math;-ffp-contract=off")
        endif()
    endif()
    target_link_libraries(strix-cuda-hy4-kernels-tests PRIVATE strix_cuda_core_kernels strix_lowprec_ref strix-weight)
    target_include_directories(strix-cuda-hy4-kernels-tests PRIVATE ${_cc_root}/include ${_cc_root}/src)
    target_compile_features(strix-cuda-hy4-kernels-tests PRIVATE cxx_std_20 cuda_std_20)
    target_compile_options(strix-cuda-hy4-kernels-tests PRIVATE
        $<$<COMPILE_LANGUAGE:CUDA>:--fmad=false;--prec-div=true;--prec-sqrt=true;--ftz=false;--expt-relaxed-constexpr>)
    if(MSVC)
        target_compile_options(strix-cuda-hy4-kernels-tests PRIVATE
            $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/EHsc,/Zc:preprocessor,/utf-8,/wd4702>)
    endif()
    add_test(NAME strix-cuda-hy4-kernels-tests COMMAND strix-cuda-hy4-kernels-tests --check-only)
    set_tests_properties(strix-cuda-hy4-kernels-tests PROPERTIES SKIP_RETURN_CODE 77 LABELS "gpu;cuda;exactness")
    foreach(_lp_case lowprec-gemm kv-q-read kv-q-resident row-weight row-weight-mma kv-nvfp4-decode w6-post-scale)
        if(_lp_case STREQUAL "lowprec-gemm")
            set(_lp_src ${_cc_root}/tests/cuda_lowprec_tests.cu)
        elseif(_lp_case STREQUAL "kv-q-read")
            set(_lp_src ${_cc_root}/tests/attn_core/kv_q_read_cuda.cu)
        elseif(_lp_case STREQUAL "kv-q-resident")
            set(_lp_src ${_cc_root}/tests/attn_core/kv_q_resident_cuda.cu)
        elseif(_lp_case STREQUAL "kv-nvfp4-decode")
            set(_lp_src ${_cc_root}/tests/cuda_core/kv_nvfp4_decode_cuda.cu)
        elseif(_lp_case STREQUAL "w6-post-scale")
            # W6 q6p32 pre (EXACT) vs post-scale against FP64; sm_120 only (skip = 77). --bench is for tk_runner tickets.
            set(_lp_src ${_cc_root}/tests/cuda_core/w6_post_scale_cuda.cu)
        elseif(_lp_case STREQUAL "row-weight-mma")
            # Row-band W8A8 tensor-core body: quantiser bytes, FP64 host reference, bits vs the staged tile; sm_120 only.
            set(_lp_src ${_cc_root}/tests/cuda_core/row_weight_mma_cuda.cu)
        else()
            set(_lp_src ${_cc_root}/tests/cuda_core/row_weight_cuda.cu)
        endif()
        add_executable(strix-cuda-${_lp_case}-test ${_lp_src})
        target_link_libraries(strix-cuda-${_lp_case}-test PRIVATE strix_lowprec_ref)
        if(_lp_case STREQUAL "kv-q-resident" OR _lp_case STREQUAL "kv-nvfp4-decode")
            # The resident page fixture compares the paged reads with the incumbent prepared BF16 attention bodies.
            target_link_libraries(strix-cuda-${_lp_case}-test PRIVATE strix_cuda_core_kernels)
        endif()
        if(_lp_case STREQUAL "row-weight")
            target_link_libraries(strix-cuda-${_lp_case}-test PRIVATE strix_cuda_core_kernels)
        endif()
        target_include_directories(strix-cuda-${_lp_case}-test PRIVATE ${_cc_root}/src ${_cc_root}/include)
        target_compile_features(strix-cuda-${_lp_case}-test PRIVATE cxx_std_20 cuda_std_20)
        if(STRIX_CUDA_NVFP4_ARCHITECTURES)
            strix_cuda_nvfp4_images(strix-cuda-${_lp_case}-test TRUE)
        endif()
        target_compile_options(strix-cuda-${_lp_case}-test PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--fmad=false;--ftz=false;--expt-relaxed-constexpr>)
        target_compile_options(strix-cuda-${_lp_case}-test PRIVATE "$<$<COMPILE_LANGUAGE:CUDA>:${_cc_mini_warnings}>")
        if(MSVC)
            target_compile_options(strix-cuda-${_lp_case}-test PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/EHsc,/Zc:preprocessor,/utf-8>)
        endif()
        add_test(NAME strix-cuda-${_lp_case}-test COMMAND strix-cuda-${_lp_case}-test)
        set_tests_properties(strix-cuda-${_lp_case}-test PROPERTIES SKIP_RETURN_CODE 77 LABELS "gpu;cuda;lowprec;exactness")
        if(_lp_case STREQUAL "row-weight")
            # The packed INT8 candidate screen through the five screened-head stages (the bench runs the same path
            # at the 200058 x 2304 head shape).
            add_test(NAME strix-cuda-row-weight-packed-head-test COMMAND strix-cuda-${_lp_case}-test --packed-head)
            set_tests_properties(strix-cuda-row-weight-packed-head-test PROPERTIES SKIP_RETURN_CODE 77
                LABELS "gpu;cuda;lowprec;exactness")
        endif()
    endforeach()
endif()
if(BUILD_TESTING)
    add_executable(strix-cuda-inkling2-mini-dense-test ${_cc_root}/tests/inkling2/mini_dense_cuda.cu
        ${_cc_root}/src/weight/types.cpp)
    target_link_libraries(strix-cuda-inkling2-mini-dense-test PRIVATE strix_cuda_core_kernels)
    add_executable(strix-cuda-inkling2-mini-controller-operand-test ${_cc_root}/tests/inkling2/mini_controller_operand_cuda.cu)
    target_link_libraries(strix-cuda-inkling2-mini-controller-operand-test PRIVATE strix_cuda_core_kernels)
    add_executable(strix-cuda-inkling2-mini-residual-test ${_cc_root}/tests/inkling2/mini_residual_device.cu)
    target_link_libraries(strix-cuda-inkling2-mini-residual-test PRIVATE strix_cuda_core_kernels)
    add_executable(strix-cuda-inkling2-mini-short-conv-test ${_cc_root}/tests/inkling2/mini_short_conv_cuda.cu)
    add_executable(strix-cuda-inkling2-mini-step-graph-test ${_cc_root}/tests/inkling2/step_graph_cuda.cu)
    add_executable(strix-cuda-inkling2-mini-attention-test ${_cc_root}/tests/inkling2/mini_attention_reference_cuda.cu)
    target_link_libraries(strix-cuda-inkling2-mini-attention-test PRIVATE strix_cuda_core_kernels)
    add_executable(strix-cuda-inkling2-mini-projected-bias-test ${_cc_root}/tests/inkling2/mini_projected_bias_cuda.cu)
    target_link_libraries(strix-cuda-inkling2-mini-projected-bias-test PRIVATE strix_cuda_core_kernels)
    add_executable(strix-cuda-resident-lowbit-refusal-test ${_cc_root}/tests/cuda/resident_lowbit_refusal_tests.cu)
    target_link_libraries(strix-cuda-resident-lowbit-refusal-test PRIVATE strix_cuda_core_kernels strix-weight)
    add_executable(strix-cuda-resident-async-decode-tests ${_cc_root}/tests/resident_async_decode_tests.cu)
    target_link_libraries(strix-cuda-resident-async-decode-tests PRIVATE strix_cuda_core_kernels)
    set(_cc_mini_tests strix-cuda-inkling2-mini-short-conv-test strix-cuda-inkling2-mini-attention-test
        strix-cuda-inkling2-mini-dense-test strix-cuda-inkling2-mini-residual-test strix-cuda-inkling2-mini-step-graph-test
        strix-cuda-inkling2-mini-projected-bias-test
        strix-cuda-inkling2-mini-controller-operand-test strix-cuda-resident-lowbit-refusal-test
        strix-cuda-resident-async-decode-tests)
    if(TARGET strix_inkling2_mini_checkpoint)
        add_executable(strix-cuda-inkling2-mini-dspark-test ${_cc_root}/tests/inkling2/mini_dspark_device.cu)
        target_link_libraries(strix-cuda-inkling2-mini-dspark-test PRIVATE
            strix_cuda_core_kernels strix_inkling2_mini_checkpoint strix_core strix_serve)
        list(APPEND _cc_mini_tests strix-cuda-inkling2-mini-dspark-test)
    endif()
    if(TARGET strix_core)
        # Match the configured CUDA images, as for the other Inkling fixtures.
        add_executable(strix-cuda-inkling2-mini-moe-test
            ${_cc_root}/tests/inkling2/mini_moe_cuda.cu
            ${_cc_root}/tests/inkling2/mini_moe_cuda_r1.cu)
        target_link_libraries(strix-cuda-inkling2-mini-moe-test PRIVATE strix_core strix_cuda_core_kernels)
        # Same C4702 exemption as the root CXX flags: inlined constant format branches are unreachable in the host pass.
        if(MSVC)
            target_compile_options(strix-cuda-inkling2-mini-moe-test PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/wd4702>)
        endif()
        list(APPEND _cc_mini_tests strix-cuda-inkling2-mini-moe-test)
    endif()
    if(TARGET strix_inkling2_mini_checkpoint)
        set(_cc_mini_verify_target strix-cuda-inkling2-mini-verify-rows-test)
        add_executable(${_cc_mini_verify_target} ${_cc_root}/tests/inkling2/mini_verify_rows_cuda.cu)
        target_link_libraries(${_cc_mini_verify_target} PRIVATE
            strix_cuda_core_kernels strix_inkling2_mini_checkpoint strix_core)
        # Serving cohort lanes vs each lane alone: bitwise logits, appended K/V rows, histories + build digests.
        add_executable(strix-cuda-inkling2-mini-cohort-lanes-test ${_cc_root}/tests/inkling2/mini_cohort_lanes_cuda.cu)
        target_link_libraries(strix-cuda-inkling2-mini-cohort-lanes-test PRIVATE
            strix_cuda_core_kernels strix_inkling2_mini_checkpoint strix_core strix_serve strix_spec)
        list(APPEND _cc_mini_verify_target strix-cuda-inkling2-mini-cohort-lanes-test)
        # Grouped prompt prefill (serve::FixedKvCohort::prefill_group) vs each member's solo prefill, bitwise; needs the
        # model checkpoint.
        add_executable(strix-cuda-inkling2-mini-prompt-group-test ${_cc_root}/tests/inkling2/mini_prompt_group_cuda.cu)
        target_link_libraries(strix-cuda-inkling2-mini-prompt-group-test PRIVATE
            strix_cuda_core_kernels strix_inkling2_mini_checkpoint strix_core strix_serve strix_spec
            strix_spec_dflash strix_draft_runner)
        list(APPEND _cc_mini_verify_target strix-cuda-inkling2-mini-prompt-group-test)
        # The verify window program vs the eager verify pass, stage by stage (histories, K/V rows, hidden rows, taps,
        # picks; capture, replay at the same and other positions, after commits 0..K); needs the model checkpoint.
        add_executable(strix-cuda-inkling2-mini-window-program-test ${_cc_root}/tests/inkling2/mini_window_program_cuda.cu)
        target_link_libraries(strix-cuda-inkling2-mini-window-program-test PRIVATE
            strix_cuda_core_kernels strix_inkling2_mini_checkpoint strix_core)
        list(APPEND _cc_mini_verify_target strix-cuda-inkling2-mini-window-program-test)
        # The screened-head lever: greedy picks == the full head, and a sampled serving lane reads the scores of its own
        # (screened) step; needs the model checkpoint.
        add_executable(strix-cuda-inkling2-mini-screened-scores-test
            ${_cc_root}/tests/inkling2/mini_screened_scores_cuda.cu)
        target_link_libraries(strix-cuda-inkling2-mini-screened-scores-test PRIVATE
            strix_cuda_core_kernels strix_inkling2_mini_checkpoint strix_core)
        list(APPEND _cc_mini_verify_target strix-cuda-inkling2-mini-screened-scores-test)
        # The resident attention operand class through the production upload, binding and backend on a checkpoint-shaped
        # staged model (generated in the test: no model file): one plane finite, three planes refused or without scan scratch.
        add_executable(strix-cuda-inkling2-mini-operand-class-test ${_cc_root}/tests/inkling2/mini_operand_class_cuda.cu)
        target_link_libraries(strix-cuda-inkling2-mini-operand-class-test PRIVATE
            strix_cuda_core_kernels strix_inkling2_mini_checkpoint strix_core strix_inkling2_mini_forward_cuda)
        foreach(t IN LISTS _cc_mini_verify_target)
            target_link_libraries(${t} PRIVATE strix_inkling2_mini_forward_cuda)
        endforeach()
        list(APPEND _cc_mini_tests strix-cuda-inkling2-mini-operand-class-test)
        # Block candidate tap (no model file): forced rows at the session end through append_tap, a compiled and
        # executed recipe, and the complete multi-tap BF16 store against a serial reference with canaries.
        add_executable(strix-cuda-inkling2-mini-block-candidate-test ${_cc_root}/tests/inkling2/mini_block_candidate_cuda.cu
            ${_cc_root}/src/inkling2/inkling2_mini_block_candidate_cuda.cu)
        target_link_libraries(strix-cuda-inkling2-mini-block-candidate-test PRIVATE
            strix_cuda_core_kernels strix_inkling2_mini_checkpoint strix_core strix_exec)
        list(APPEND _cc_mini_tests strix-cuda-inkling2-mini-block-candidate-test)
    endif()
    foreach(t IN LISTS _cc_mini_tests _cc_mini_verify_target)
        target_include_directories(${t} PRIVATE ${_cc_root}/src ${_cc_root}/include)
        # Same CUDA numerics and constexpr rule as strix-inkling2-mini-cuda: the fixtures compile its decoder headers.
        target_compile_options(${t} PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--fmad=false;--prec-div=true;--prec-sqrt=true;--ftz=false;--expt-relaxed-constexpr>)
        target_compile_options(${t} PRIVATE "$<$<COMPILE_LANGUAGE:CUDA>:${_cc_mini_warnings}>")
        if(MSVC)
            target_compile_options(${t} PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/EHsc,/Zc:preprocessor,/utf-8>)
        endif()
    endforeach()
    # The verify fixture requires a separately supplied model checkpoint.
    foreach(t IN LISTS _cc_mini_tests)
        add_test(NAME ${t} COMMAND ${t})
        set_tests_properties(${t} PROPERTIES LABELS "gpu;cuda;inkling2")
    endforeach()
    add_test(NAME gguf_pack_writer_test COMMAND gguf_pack_writer_test)
    add_executable(cuda_core_kv_decode_dispatch_host_test ${_cc_root}/tests/cuda_core/kv_decode_dispatch_host_tests.cpp)
    target_include_directories(cuda_core_kv_decode_dispatch_host_test PRIVATE ${_cc_root}/include)
    target_include_directories(cuda_core_kv_decode_dispatch_host_test SYSTEM PRIVATE ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
    add_test(NAME cuda_core_kv_decode_dispatch_host_test COMMAND cuda_core_kv_decode_dispatch_host_test)
    set_tests_properties(cuda_core_kv_decode_dispatch_host_test PROPERTIES LABELS "cpu;cuda")
    foreach(t cuda_core_test qwen35_cuda_engine_test cuda_core_dense_big_test cuda_core_bf16_plane_report_test
              cuda_core_qk_rope_store_test cuda_core_gdn_conv_fold_test)
        add_test(NAME ${t} COMMAND ${t})
        set_tests_properties(${t} PROPERTIES LABELS "gpu;cuda")
    endforeach()
    if(STRIX_CUDA_NVFP4_ARCHITECTURES)
        add_test(NAME cuda_core_nvfp4_test COMMAND cuda_core_nvfp4_test)
        set_tests_properties(cuda_core_nvfp4_test PROPERTIES LABELS "gpu;cuda")
    else()
        add_executable(cuda_core_portable_nvfp4_refusal ${_cc_root}/tests/cuda_core/portable_nvfp4_refusal.cu)
        target_include_directories(cuda_core_portable_nvfp4_refusal PRIVATE ${_cc_root}/src)
        target_link_libraries(cuda_core_portable_nvfp4_refusal PRIVATE strix_cuda_core_kernels)
        add_test(NAME cuda_core_portable_nvfp4_refusal COMMAND cuda_core_portable_nvfp4_refusal)
    endif()
    add_test(NAME cuda_core_flash_bench COMMAND cuda_core_flash_bench --check-only)  # flash pipes bitwise identical, flash8 finite
    # host only (no CUDA call): every launch of the decode split bench is admitted by the engine's launch predicates
    add_test(NAME cuda_core_decode_split_bench_args COMMAND cuda_core_decode_split_bench --check-args)
    set_tests_properties(cuda_core_flash_bench PROPERTIES LABELS "gpu;cuda")
endif()

strix_cuda_module_images(strix_cuda_core_kernels strix_cuda_core_fp4)

# FAST8 needs a feature-specific image and must not select a generic SM120
# image whose MMA helper traps. Other device generations are rejected at runtime.
get_target_property(_cc_archs strix_cuda_core_kernels CUDA_ARCHITECTURES)
foreach(_sm IN ITEMS 120 121)
    if(_cc_archs MATCHES "(^|;)${_sm}a(-real)?(;|$)" AND NOT _cc_archs MATCHES "(^|;)${_sm}(-real|-virtual)?(;|$)")
        target_compile_definitions(strix_cuda_core_kernels PRIVATE STRIX_CUDA_FAST8_SM${_sm}A=1)
    endif()
endforeach()
