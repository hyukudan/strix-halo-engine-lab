cmake_minimum_required(VERSION 3.24)
include("${CMAKE_CURRENT_LIST_DIR}/cmake/StrixHipArchs.cmake")

# Single-config builds default to optimized code; explicit configurations and
# multi-config generators keep their existing selection. Select before project():
# the MSVC platform otherwise supplies its own implicit Debug default.
get_property(strix_multi_config GLOBAL PROPERTY GENERATOR_IS_MULTI_CONFIG)
if(NOT strix_multi_config AND NOT DEFINED CMAKE_BUILD_TYPE AND NOT "$ENV{CMAKE_BUILD_TYPE}" STREQUAL "")
    set(CMAKE_BUILD_TYPE "$ENV{CMAKE_BUILD_TYPE}" CACHE STRING "Build type")
endif()
if(NOT strix_multi_config AND "${CMAKE_BUILD_TYPE}" STREQUAL "")
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type: Debug, Release, RelWithDebInfo or MinSizeRel" FORCE)
    message(STATUS "CMAKE_BUILD_TYPE not set: using Release")
endif()

project(strix_engine_lab VERSION 0.1.0 LANGUAGES CXX)
include(cmake/StrixPython.cmake)
include(cmake/StrixCompilerLauncher.cmake)
include(cmake/StrixJobPools.cmake)
include(cmake/StrixHostFp.cmake)
include(cmake/StrixDist.cmake)
cmake_language(DEFER CALL strix_host_reference_fp)
option(STRIX_REFERENCE_TESTS_ONLY "Build isolated CPU contract tests" OFF)
if(NOT STRIX_REFERENCE_TESTS_ONLY)
    include(cmake/StrixWeight.cmake)
endif()
option(STRIX_WFMT_TESTS "Build shared weight-format contract tests" OFF)
if(STRIX_WFMT_TESTS)
    enable_testing()
    add_subdirectory(tests/wfmt)
endif()
if(MSVC)
    # Portable C library calls (getenv, fopen) are used on purpose; unknown loop pragmas (unroll), padding
    # from alignas and code after Linux-only stubs that throw on Windows (C4702) are expected. Without this,
    # /WX turns them into C2220 errors in every MSVC target. Conversion, sign-compare and shadow checks
    # (C4244 C4267 C4389 C4459) stay enforced by the -Wconversion -Wshadow -Werror GCC build; MSVC also
    # reports them inside standard-library template instantiations, which GCC does not.
    add_compile_definitions(_CRT_SECURE_NO_WARNINGS)
    add_compile_options($<$<COMPILE_LANGUAGE:CXX>:/wd4068> $<$<COMPILE_LANGUAGE:CXX>:/wd4324>
        $<$<COMPILE_LANGUAGE:CXX>:/wd4702> $<$<COMPILE_LANGUAGE:CXX>:/wd4244> $<$<COMPILE_LANGUAGE:CXX>:/wd4267>
        $<$<COMPILE_LANGUAGE:CXX>:/wd4389> $<$<COMPILE_LANGUAGE:CXX>:/wd4459>)
endif()

option(STRIX_WARNINGS_AS_ERRORS "Treat compiler warnings as errors" ON)
function(strix_apply_target_warnings target)
    if(MSVC)
        target_compile_options(${target} PRIVATE /W4)
        if(STRIX_WARNINGS_AS_ERRORS)
            target_compile_options(${target} PRIVATE /WX)
        endif()
    else()
        target_compile_options(${target} PRIVATE -Wall -Wextra -Wpedantic -Wconversion -Wshadow)
        if(STRIX_WARNINGS_AS_ERRORS)
            target_compile_options(${target} PRIVATE -Werror)
        endif()
    endif()
endfunction()

if(STRIX_REFERENCE_TESTS_ONLY)
    include(cmake/StrixReferenceTests.cmake)
    return()
endif()

# Isolated shared CUDA-core qualification, with no model/runtime dependency.
option(STRIX_CUDA_NVFP4_ONLY "Build only shared NVFP4 host/native checks" OFF)
if(STRIX_CUDA_NVFP4_ONLY)
    enable_testing()
    add_subdirectory(tests/nvfp4)
    return()
endif()

include(cmake/StrixCli.cmake)

# Install rules and CPack packages (docs/install.md). Deferred to the end of this file so every target exists,
# also in the CUDA-only modes below that return() early.
cmake_language(DEFER CALL include "${CMAKE_CURRENT_SOURCE_DIR}/packaging/StrixPackaging.cmake")

# OFF: strix-gemma4-serve and strix-minimax-serve stay buildable by name but leave the default build and the packages.
option(STRIX_LEGACY_MAINS "Build legacy Gemma4 and MiniMax serve executables by default" OFF)

# Sampling policy and reference are also used by the standalone CUDA backends.
find_package(Threads REQUIRED)
include(cmake/StrixTokenSampling.cmake)

include(cmake/CoreTieredHead.cmake)

# Standalone CUDA Qwen prefill and host-only scheduling/codec checks.
option(STRIX_CUDA_CORE "Build the shared CUDA core and strix-cuda-qwen35-decode" OFF)
option(STRIX_CUDA_CORE_ONLY "Build only the shared CUDA core (CUDA language, no HIP tree)" OFF)
if(STRIX_CUDA_CORE_ONLY)
    include(cmake/CudaCore.cmake)
    include(cmake/StrixBuildInfo.cmake)
    return()
endif()
option(STRIX_CUDA_QWEN_ONLY "Build only the CUDA Qwen prefill service and gates" OFF)
if(STRIX_CUDA_QWEN_ONLY)
    include(CTest)
    if(BUILD_TESTING)
        add_compile_definitions("$<$<COMPILE_LANGUAGE:CUDA,HIP>:STRIX_STRICT_GRAPH_CAPTURE=1>")
    endif()
    include(cmake/StrixSession.cmake)
    include(cmake/QwenCuda.cmake)
    include(cmake/StrixDenseModels.cmake)
    include(cmake/StrixLevers.cmake)
    return()
endif()

if(WIN32)
    add_compile_definitions(NOMINMAX WIN32_LEAN_AND_MEAN)
endif()

# Evaluate after all optional language/toolchain and STRIX option configuration.
cmake_language(DEFER CALL include "${CMAKE_CURRENT_SOURCE_DIR}/cmake/StrixBuildInfo.cmake")

# Optional evaluated-input export only. No manifest is self-generated or
# admitted by configuration; explicit valid Ninja dependency export is required.
option(STRIX_EXPORT_OFFLINE_TUNING_PROVENANCE "Export Ninja POSIX FileAPI inputs for offline compile provenance" OFF)
if(STRIX_EXPORT_OFFLINE_TUNING_PROVENANCE)
    if(NOT UNIX OR NOT CMAKE_GENERATOR STREQUAL "Ninja")
        message(FATAL_ERROR "Offline compile provenance export supports single-config Ninja POSIX only")
    endif()
    set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
    file(MAKE_DIRECTORY "${CMAKE_BINARY_DIR}/.cmake/api/v1/query")
    file(WRITE "${CMAKE_BINARY_DIR}/.cmake/api/v1/query/codemodel-v2" "")
    file(WRITE "${CMAKE_BINARY_DIR}/.cmake/api/v1/query/toolchains-v1" "")
endif()

option(STRIX_ENABLE_HIP_RUNTIME "Build optional HIP allocation/runtime support" OFF)
option(STRIX_FAMILY_DEEPSEEK41 "Build the deepseek41 model family module" ON)
option(STRIX_FAMILY_QWEN35 "Build the qwen35 (Qwen3.8-27B dense) model family module" ON)
option(STRIX_FAMILY_QWEN35_HIP "Build the qwen35 dense (Qwen3.8-27B) HIP decode app" OFF)
option(STRIX_FAMILY_MINIMAX "Build the minimax-m3 model family modules, apps and tests" ON)
option(STRIX_ENABLE_CUDA_DS41 "Build the deepseek41 CUDA backend (sm_120 / sm_89 / sm_86) and its tests" OFF)
option(STRIX_ENABLE_CUDA "Build optional CUDA accelerators for host tools" OFF)
option(STRIX_ENABLE_CUDA_TRELLIS "Build experimental compressed-weight CUDA linear kernels and probes" OFF)
option(STRIX_DS41_TAP_CAPTURE "Build the host-forward capture tool of the deepseek41 CUDA checks (host only)" OFF)
# Minimal configure for the deepseek41 CUDA backend alone (used for the native Windows build): the host
# libraries it links (a trimmed strix_core, the deepseek41 family, ds41 formats/layer/attention, the host
# forward runtime and the prefill plan), the CUDA libraries, their tests and apps. Everything else (HIP,
# serving, networking, pipeline wire, DSpark) is skipped.
option(STRIX_CUDA_DS41_ONLY "Configure only the deepseek41 CUDA backend and the host libraries it needs" OFF)
if(STRIX_CUDA_DS41_ONLY)
    if(STRIX_ENABLE_HIP_RUNTIME OR NOT STRIX_FAMILY_DEEPSEEK41)
        message(FATAL_ERROR "STRIX_CUDA_DS41_ONLY needs STRIX_FAMILY_DEEPSEEK41=ON and STRIX_ENABLE_HIP_RUNTIME=OFF")
    endif()
    set(STRIX_ENABLE_CUDA_DS41 ON CACHE BOOL "Build the deepseek41 CUDA backend (sm_120 / sm_89 / sm_86) and its tests" FORCE)
    if(MSVC)
        # Host arithmetic as on Linux (-ffp-contract=off): /fp:precise without /fp:contract never contracts
        # into FMA (and x64 SSE2 code has no FMA instruction); float evaluates in float.
        add_compile_options($<$<COMPILE_LANGUAGE:CXX>:/fp:precise> $<$<COMPILE_LANGUAGE:CXX>:/Zc:__cplusplus>
            $<$<COMPILE_LANGUAGE:CXX>:/Zc:preprocessor> $<$<COMPILE_LANGUAGE:CXX>:/permissive->
            $<$<COMPILE_LANGUAGE:CXX>:/utf-8> $<$<COMPILE_LANGUAGE:CXX>:/bigobj>)
        add_compile_definitions(NOMINMAX WIN32_LEAN_AND_MEAN _CRT_SECURE_NO_WARNINGS)
    endif()
endif()
# Optional CUDA accelerators of host tools (the rot-lut325 pack coder). enable_language and find_package are
# idempotent, so a re-configure (CMAKE_CUDA_COMPILER already cached) still defines CUDA::cudart.
if(STRIX_ENABLE_CUDA)
    if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES OR "${CMAKE_CUDA_ARCHITECTURES}" STREQUAL "")
        set(CMAKE_CUDA_ARCHITECTURES "120a;89;86")
    endif()
    enable_language(CUDA)
    if(NOT TARGET CUDA::cudart)
        find_package(CUDAToolkit REQUIRED)
    endif()
endif()
if(STRIX_ENABLE_CUDA_TRELLIS AND (NOT STRIX_ENABLE_CUDA_DS41 OR NOT STRIX_FAMILY_DEEPSEEK41))
    message(FATAL_ERROR "STRIX_ENABLE_CUDA_TRELLIS requires STRIX_ENABLE_CUDA_DS41 and STRIX_FAMILY_DEEPSEEK41")
endif()
option(STRIX_BACKEND_CPU "Build the CPU backend scaffold (src/cpu) and its host tests" OFF)
option(STRIX_USE_OPENSSL_SHA256 "Use OpenSSL for full-file SHA-256 verification" OFF)
option(STRIX_USE_RDMA_TRANSPORT "Build the RoCEv2 RDMA host transport (rdma-listen/rdma-connect); needs the rdma-core headers and libibverbs" ON)
set(STRIX_HAVE_RDMA OFF)
if(STRIX_USE_RDMA_TRANSPORT AND UNIX AND NOT APPLE)
    find_path(STRIX_INFINIBAND_INCLUDE_DIR infiniband/verbs.h)
    find_library(STRIX_IBVERBS_LIBRARY NAMES ibverbs)
    if(STRIX_INFINIBAND_INCLUDE_DIR AND STRIX_IBVERBS_LIBRARY)
        set(STRIX_HAVE_RDMA ON)
    else()
        message(STATUS "rdma-core headers or libibverbs not found: the RDMA transport is stubbed out (TCP and USB4 unaffected)")
    endif()
endif()
option(STRIX_CHECK_KERNEL_SCRATCH "Fail the build when a kernel's private scratch/spills exceed tools/kernel_scratch_allowance.txt (known kernels: their record in tools/kernel_scratch_known.txt)" OFF)
# Post-build check of every amdgcn code object linked into target (tools/check_kernel_scratch.py).
# Records measured on one toolchain only (e.g. tools/kernel_scratch_known_node.txt for the ROCm node build of the
# Q4K A8 options): they cover those kernels, never enter the known-list growth check.
set(STRIX_KERNEL_SCRATCH_TOOLCHAIN_KNOWN "" CACHE STRING "Extra toolchain-only scratch records (list of files)")
function(strix_check_kernel_scratch target)
    strix_find_python_interpreter(REQUIRED)
    set(toolchain_known)
    foreach(file IN LISTS STRIX_KERNEL_SCRATCH_TOOLCHAIN_KNOWN)
        if(NOT IS_ABSOLUTE "${file}")
            set(file "${CMAKE_SOURCE_DIR}/${file}")
        endif()
        list(APPEND toolchain_known --known-toolchain "${file}")
    endforeach()
    add_custom_command(TARGET ${target} POST_BUILD
        COMMAND ${Python3_EXECUTABLE} -B ${CMAKE_SOURCE_DIR}/tools/check_kernel_scratch.py --quiet
            --allowance ${CMAKE_SOURCE_DIR}/tools/kernel_scratch_allowance.txt
            --known ${CMAKE_SOURCE_DIR}/tools/kernel_scratch_known.txt
            --known ${CMAKE_SOURCE_DIR}/tools/kernel_scratch_known_models.txt ${toolchain_known} $<TARGET_FILE:${target}>
        COMMENT "Kernel scratch/spill check: ${target}" VERBATIM)
endfunction()
# The sibling model binaries of tools/kernel_scratch_targets.txt (every blocking line beyond the three Qwen targets,
# which are checked where they are defined). The CI step "Kernel scratch budget" checks the whole list on its image's
# compiler; this option adds the same check to a local build of those targets. OFF by default: their records in
# tools/kernel_scratch_known_models.txt are measured on the CI image only, so a build with another ROCm first records
# its own (STRIX_KERNEL_SCRATCH_TOOLCHAIN_KNOWN).
option(STRIX_CHECK_KERNEL_SCRATCH_MODELS "With STRIX_CHECK_KERNEL_SCRATCH: also check the sibling model binaries of tools/kernel_scratch_targets.txt" OFF)
function(strix_check_kernel_scratch_manifest)
    if(NOT STRIX_CHECK_KERNEL_SCRATCH OR NOT STRIX_CHECK_KERNEL_SCRATCH_MODELS)
        return()
    endif()
    set(checked_in_place strix-hip-decode-token strix-hip-qwen35-decode strix-hip-qwen35-spec)
    file(STRINGS "${CMAKE_SOURCE_DIR}/tools/kernel_scratch_targets.txt" lines)
    foreach(line IN LISTS lines)
        string(REGEX REPLACE "#.*$" "" line "${line}")
        string(STRIP "${line}" line)
        if(line STREQUAL "")
            continue()
        endif()
        string(REGEX REPLACE "[ \t]+" ";" fields "${line}")
        list(GET fields 0 target)
        list(GET fields 2 mode)
        if(mode STREQUAL "blocking" AND TARGET ${target} AND NOT target IN_LIST checked_in_place)
            strix_check_kernel_scratch(${target})
        endif()
    endforeach()
endfunction()
# HIP always contains both prefill workspace forms. The launch policies select
# BF16 through STRIX_QPF2K_COMPACT_INPUTS or STRIX_GDN_PREFILL_BF16_WORKSPACE.
if(STRIX_ENABLE_HIP_RUNTIME)
    add_compile_definitions(STRIX_HIP_COMPACT_PREFILL_STORAGE=1)
endif()
option(STRIX_ENABLE_EXPERIMENTAL_DENSE_TRELLIS "Build the explicit experimental dense trellis pack route" OFF)
option(STRIX_BUILD_EXPERIMENTAL_Q4K_A8_PROBE "Build standalone experimental Q4K A8G32 HIP probe" OFF)
# Default of the run-time switch STRIX_ENABLE_EXPERIMENTAL_Q4K_A8_RUNTIME (the A8 kernels are in every HIP runtime
# build; their known-rows kernels are recorded in tools/kernel_scratch_known.txt). The README build line sets it ON for
# the Qwen default route; with the switch off Qwen refuses the A8 profile by name.
option(STRIX_ENABLE_EXPERIMENTAL_Q4K_A8_RUNTIME "Default of the run-time Q4K A8G32 gate/up selection" OFF)
set(STRIX_HC_REPACKED_ADMITTED_SCHEDULES "" CACHE STRING
    "Externally admitted HC research schedules (canonical ascending comma-separated subset of 31,32,33)")
# This only validates syntax, never compiler/ISA or numerical admission. The
# caller must bind the exact nonempty subset to an external qualification receipt.
set(_strix_hc_repacked_canonical_lists "31" "32" "33" "31,32" "31,33" "32,33" "31,32,33")
if(NOT "${STRIX_HC_REPACKED_ADMITTED_SCHEDULES}" STREQUAL "")
    list(FIND _strix_hc_repacked_canonical_lists "${STRIX_HC_REPACKED_ADMITTED_SCHEDULES}" _strix_hc_repacked_list_index)
    if(_strix_hc_repacked_list_index EQUAL -1)
        message(FATAL_ERROR "STRIX_HC_REPACKED_ADMITTED_SCHEDULES must be an ascending comma-separated subset of 31,32,33")
    endif()
endif()
unset(_strix_hc_repacked_canonical_lists)
unset(_strix_hc_repacked_list_index)
if((STRIX_BUILD_EXPERIMENTAL_Q4K_A8_PROBE OR STRIX_ENABLE_EXPERIMENTAL_Q4K_A8_RUNTIME) AND NOT STRIX_ENABLE_HIP_RUNTIME)
    message(FATAL_ERROR "Experimental Q4K A8 probe requires HIP runtime support")
endif()

function(strix_target_warnings target)
    strix_apply_target_warnings(${target})
endfunction()

# Generated model constants (include/strix/model_data/<ident>.hpp, from models/*.toml) and their binding helpers
# (strix/model/bind.hpp). Header only and backend neutral: every target whose translation units include an engine
# header bound to the TOML values (for example src/glm/rtxpf/import/glm_dims.hpp) links this one target.
add_library(strix_model_data INTERFACE)
target_include_directories(strix_model_data INTERFACE "${CMAKE_CURRENT_SOURCE_DIR}/include")
target_compile_features(strix_model_data INTERFACE cxx_std_20)

# Named host-table arithmetic: no reassociation or implicit multiply-add.
if(MSVC)
    set_source_files_properties(src/rotary_descriptor.cpp src/qwen_yarn_table.cpp
        PROPERTIES COMPILE_OPTIONS "/fp:strict")
else()
    set_source_files_properties(src/rotary_descriptor.cpp src/qwen_yarn_table.cpp
        PROPERTIES COMPILE_OPTIONS "-fno-fast-math;-ffp-contract=off;-frounding-math")
endif()

include(cmake/StrixStateCache.cmake)

# Prompt-lookup (n-gram) index shared by the engines' drafting (it only proposes draft tokens: verification decides).
include(cmake/StrixSpec.cmake)
# Shared block-diffusion drafter (DFlash family) host reference: the drafter's config.json as data, its safetensors
# file, the forward over the target's committed taps (include/strix/spec/dflash/dflash_drafter.hpp).
add_library(strix_spec_dflash STATIC src/spec/dflash/dflash_drafter.cpp src/spec/dflash/block_drafter_gguf.cpp)
target_include_directories(strix_spec_dflash PRIVATE src)
target_link_libraries(strix_spec_dflash PUBLIC strix_spec strix-weight strix_serve_json Threads::Threads PRIVATE strix_token_sampling)
strix_target_warnings(strix_spec_dflash)
if(NOT MSVC)
    target_compile_options(strix_spec_dflash PRIVATE -fno-fast-math -ffp-contract=off)
endif()

# Host mathematical oracle and candidate adapter; production device paths stay unbound.
add_library(strix_block_candidate STATIC src/spec/block/block_draft_reference.cpp src/spec/block/block_candidate.cpp)
target_link_libraries(strix_block_candidate PUBLIC strix_spec strix-weight)
strix_target_warnings(strix_block_candidate)
if(MSVC)
    set_source_files_properties(src/weight/block_draft.cpp PROPERTIES COMPILE_OPTIONS "/W4;/WX")
    target_compile_options(strix_block_candidate PRIVATE /fp:strict)
else()
    set_source_files_properties(src/weight/block_draft.cpp PROPERTIES COMPILE_OPTIONS "-Wall;-Wextra;-Wpedantic;-Wconversion;-Wshadow;-Werror")
    target_compile_options(strix_block_candidate PRIVATE -ffp-contract=off)
endif()

# One TCP stream socket home (POSIX or Winsock) for the framed request/answer wires over a byte stream (DeepSeek's
# pipeline stages and expert servers): options, gathered writes, bounded exact reads, busy polling, listener, connect.
add_library(strix_dist_stream STATIC ${STRIX_DIST_STREAM_SOURCES})
target_include_directories(strix_dist_stream PUBLIC include)
target_compile_features(strix_dist_stream PUBLIC cxx_std_20)
strix_target_warnings(strix_dist_stream)
if(WIN32)
    target_link_libraries(strix_dist_stream PUBLIC ws2_32)
endif()

# Arithmetic lineage (chunked copy-on-write interval history): its own small library so header-light
# consumers link it without the full core.
add_library(strix_arithmetic_lineage STATIC src/arithmetic_lineage.cpp)
target_include_directories(strix_arithmetic_lineage PUBLIC include)
target_compile_features(strix_arithmetic_lineage PUBLIC cxx_std_20)
strix_target_warnings(strix_arithmetic_lineage)

if(STRIX_CUDA_DS41_ONLY)
# Only what the deepseek41 family and the ds41 libraries link: GGUF reader, manifest, binding, content
# hash and the family registry.
add_library(strix_core STATIC
    src/gguf_reader.cpp
    src/model_manifest.cpp
    src/model_family_registry.cpp
    src/spec/cost/cost_table_cache.cpp
    src/logprob_partials.cpp
    src/token_sampling.cpp  # shared sampler: sampled replica requests
    src/spec/verify/speculation_rng.cpp
)
else()
add_library(strix_core STATIC
    src/qwen_yarn_table.cpp
    src/final_generation_state_export.cpp
    src/greedy_serving_scheduler.cpp
    src/serving_cohort.cpp
    src/generation_output.cpp
    src/logprob_partials.cpp
    src/known_prompt_chunks.cpp
    src/known_prefix_prefill.cpp
    src/known_prefix_prefill_runtime.cpp
    src/offline_tuning_cache.cpp
    src/offline_tuning_preparation.cpp
    src/offline_compile_provenance.cpp
    src/uma_owner_inventory.cpp
    src/linux_uma_observation.cpp
    src/preflight.cpp
    src/moe_fork_join_arena.cpp
    src/moe_token_cost_backend.cpp
    src/prepared_execution.cpp
    src/prepared_tensor_views.cpp
    src/prepared_arena_views.cpp
    src/prepared_serial_session.cpp
    src/execution_telemetry.cpp
    src/qsa_input_prefetch.cpp
    src/model_copy_residency_layout.cpp
    src/lane_chain_hyper_output.cpp
    src/shared_expert_prefetch.cpp
    src/q51_grouped_down_contract.cpp
    src/q51_slot_parallel_contract.cpp
    src/moe_q4k_a8_runtime.cpp
    src/gdn_output_admission.cpp
    src/session_executor_handoff.cpp
    src/graph_eligibility.cpp
    src/graph_inputs.cpp
    src/graph_attention_state.cpp
    src/graph_ple.cpp
    src/graph_operator_control.cpp
    src/integer_projection.cpp
    src/integer_projection_execution.cpp
    src/integer_projection_runtime.cpp
    src/host_upload.cpp
    src/qwen_moe_prepared.cpp
    src/compiled_execution.cpp
    src/direct_transport_gpu_export.cpp
    src/direct_gpu_boundary_staging.cpp
    src/linux_direct_transport_driver.cpp
    src/direct_gpu_stream_commissioning.cpp
    src/raw_baseline_recording.cpp
    src/spec/mtp/compiled_mtp_draft_plan.cpp
    src/spec/verify/compiled_speculative_verify.cpp
    src/spec/verify/compiled_speculation_backend.cpp
    src/spec/verify/compiled_sampled_speculation_backend.cpp
    src/dispatch_resources.cpp
    src/distributed_flow.cpp
    src/distributed_placement.cpp
    src/distributed_data_plane.cpp
    src/distributed_native_backend.cpp
    src/distributed_token_transaction.cpp
    src/distributed_stage_resources.cpp
    src/distributed_stage_state.cpp
    src/distributed_greedy_control.cpp
    src/distributed_remote_control.cpp
    src/distributed_control_wire.cpp
    src/distributed_runtime.cpp
    src/distributed_session.cpp
    src/direct_transport_completion.cpp
    src/direct_transport_driver.cpp
    src/direct_stream_control.cpp
    src/direct_transport_native_backend.cpp
    src/direct_transport_native_session.cpp
    src/direct_transport_frames.cpp
    src/direct_transport_lease.cpp
    src/direct_transport_pool.cpp
    src/direct_transport_pool_memory.cpp
    src/dual_link_runtime.cpp
    src/dual_link_telemetry.cpp
    src/spec/draft/draft_proposal_state.cpp
    src/execution_arena.cpp
    src/execution_binding.cpp
    src/execution_buffers.cpp
    src/execution_io.cpp
    src/execution_memory.cpp
    src/execution_plan.cpp
    src/execution_runtime.cpp
    src/execution_tensor_binding.cpp
    src/execution_tensor_access.cpp
    src/execution_resources.cpp
    src/gguf_reader.cpp
    src/gguf_fused_rows.cpp
    src/model_family_registry.cpp
    src/kernel_registry.cpp
    src/mapped_model_file.cpp
    src/iq4_xs.cpp
    src/indexed_attention_workspace.cpp
    src/indexed_attention_state.cpp
    src/iq4_nl.cpp
    src/ggml_dequant.cpp
    src/q6p_registry.cpp
    src/launch_dispatch.cpp
    src/low_precision.cpp
    src/memory_plan.cpp
    src/model_contract.cpp
    src/spec/mtp/mtp_draft_binding.cpp
    src/spec/mtp/mtp_draft_contract.cpp
    src/spec/mtp/mtp_draft_qualification.cpp
    src/spec/lookup/mtp_ngram_draft.cpp
    src/spec/lookup/mtp_frame_draft.cpp
    src/spec/mtp/mtp_draft_tensor_audit.cpp
    src/spec/mtp/mtp_draft_state_contract.cpp
    src/spec/mtp/mtp_draft_state_memory.cpp
    src/spec/mtp/mtp_draft_readiness.cpp
    src/spec/mtp/mtp_draft_activation.cpp
    src/spec/mtp/mtp_draft_cycle_input.cpp
    src/spec/mtp/mtp_forward_replay.cpp
    src/spec/mtp/mtp_forward_contract.cpp
    src/spec/mtp/mtp_forward_golden_file.cpp
    src/spec/verify/mtp_target_window_policy.cpp
    src/spec/verify/mtp_selection_transaction.cpp
    src/spec/mtp/mtp_window_controller.cpp
    src/spec/cost/cost_table_cache.cpp
    src/spec/mtp/mtp_cost_table_session.cpp
    src/spec/mtp/mtp_depth_window_controller.cpp
    src/spec/mtp/mtp_decode_policy.cpp
    src/qwen35/mtp/mtp_sidecar_binding.cpp
    src/spec/mtp/mtp_forward_semantics.cpp
    src/spec/mtp/mtp_forward_runtime.cpp
    src/spec/mtp/mtp_input_fusion.cpp
    src/spec/mtp/mtp_output_contract.cpp
    src/spec/mtp/mtp_attention_contract.cpp
    src/sparse_key_selection_plan.cpp
    src/spec/mtp/qualified_mtp_draft_backend.cpp
    src/spec/mtp/qualified_mtp_forward_runtime.cpp
    src/model_manifest.cpp
    src/model_tensor_index.cpp
    src/moe_plan.cpp
    src/moe_layer_schedule.cpp
    src/moe_layer_runtime.cpp
    src/partition_search.cpp
    src/oracles.cpp
    src/packed_projection.cpp
    src/recurrent_plan.cpp
    src/runtime_allocator.cpp
    src/runtime_launchers.cpp
    src/serial_decode_reference.cpp
    src/serial_decode_replay.cpp
    src/serial_prefix_cache.cpp
    src/serial_prefix_lifecycle.cpp
    src/serial_request.cpp
    src/serial_session.cpp
    src/session_state_layout.cpp
    src/session_state_memory.cpp
    src/session_snapshot.cpp
    src/session_snapshot_memory.cpp
    src/session_snapshot_transfer.cpp
    src/spec/verify/mtp_target_checkpoint_plan.cpp
    src/spec/mtp/mtp_draft_vocabulary.cpp
    src/session_restore.cpp
    src/sparse_lookup.cpp
    src/sparse_lookup_executor.cpp
    src/spec/verify/speculation.cpp
    src/spec/verify/speculation_controller.cpp
    src/spec/verify/speculation_measurement.cpp
    src/spec/selector/speculation_multi_draft.cpp
    src/spec/verify/speculation_sampling.cpp
    src/spec/verify/speculation_sampling_cycle.cpp
    src/spec/verify/speculation_sampling_executor.cpp
    src/spec/verify/speculation_cycle.cpp
    src/spec/verify/speculation_executor.cpp
    src/spec/verify/speculative_verify_plan.cpp
    src/spec/verify/speculative_verify_runtime.cpp
    src/spec/verify/speculative_verify_binding.cpp
    src/platform_probe.cpp
    src/spec/lookup/prompt_lookup_draft.cpp
    src/projection_reduction.cpp
    src/ple_embedding_lookup.cpp
    src/ple_reclaim.cpp
    src/ple_rolling.cpp
    src/ple_workspace.cpp
    src/rtx_state_import.cpp
    src/bp_codec.cpp
    src/transport.cpp
)
target_link_libraries(strix_core PRIVATE strix_session)
endif()
target_sources(strix_core PRIVATE src/exec/run_ahead.cpp)
target_include_directories(strix_core PUBLIC include src)
target_link_libraries(strix_core PUBLIC strix_arithmetic_lineage)
target_compile_features(strix_core PUBLIC cxx_std_20)
target_link_libraries(strix_core PUBLIC Threads::Threads strix_state_cache strix_token_sampling strix_tiered_head_plan)
# strix::levers::registry() / find(): the generated switch table, compiled once (src/levers_registry.cpp).
include(cmake/StrixLeversRegistry.cmake)
target_link_libraries(strix_core PUBLIC strix_levers_registry)
if(NOT STRIX_CUDA_DS41_ONLY)
    target_link_libraries(strix_core PRIVATE strix_spec strix_model_description)
    foreach(_model IN ITEMS qwen3.8-flash-next qwen4-35b-a3b)
        set(_declaration "${CMAKE_CURRENT_SOURCE_DIR}/models/${_model}.toml")
        set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${_declaration}")
        file(READ "${_declaration}" _toml)
        if(MSVC)
            # A complete declaration can exceed MSVC's single literal limit.
            # Keep each newline inside its literal and concatenate at compile time.
            string(REPLACE "\n" "\n)strix_toml\" R\"strix_toml(" _toml "${_toml}")
        endif()
        string(APPEND STRIX_MTP_MODEL_DECLARATIONS "    {\"${_model}\", R\"strix_toml(\n${_toml}\n)strix_toml\"},\n")
    endforeach()
    configure_file(cmake/MtpProfileData.hpp.in generated/strix/profiles/mtp_data.hpp @ONLY)
    unset(STRIX_MTP_MODEL_DECLARATIONS)
    unset(_declaration)
    unset(_toml)
    target_include_directories(strix_core PRIVATE "${CMAKE_CURRENT_BINARY_DIR}/generated")
endif()
if(STRIX_USE_OPENSSL_SHA256)
    find_package(OpenSSL REQUIRED COMPONENTS Crypto)
    target_link_libraries(strix_state_cache PRIVATE OpenSSL::Crypto)
    target_compile_definitions(strix_state_cache PRIVATE STRIX_USE_OPENSSL_SHA256=1)
endif()
strix_target_warnings(strix_core)

include(CTest)
# Host-only fixtures with the same include, language and warning contract.
# Use explicit object targets so neither production variants nor tests with
# additional compile requirements can join by matching a source name alone.
if(BUILD_TESTING)
    add_library(strix_test_gguf OBJECT src/gguf_reader.cpp)
    add_library(strix_test_prompt_scorer OBJECT src/pflash/scorer_cpu.cpp)
    add_library(strix_test_prefix_directory OBJECT src/serve/prefix_directory.cpp)
    add_library(strix_test_embed_rows OBJECT src/session/embed_rows.cpp)
    foreach(target strix_test_gguf strix_test_prompt_scorer strix_test_prefix_directory strix_test_embed_rows)
        target_include_directories(${target} PRIVATE include)
        target_compile_features(${target} PRIVATE cxx_std_20)
        strix_target_warnings(${target})
    endforeach()
endif()

if(BUILD_TESTING)
    strix_find_python_interpreter(QUIET)
    if(Python3_Interpreter_FOUND)
        add_test(NAME strix-token-sampling-launch-schedule
            COMMAND "${Python3_EXECUTABLE}" -B
                "${CMAKE_CURRENT_SOURCE_DIR}/tests/token_sampling_launch_schedule_test.py"
                "${CMAKE_CURRENT_SOURCE_DIR}/src/core/token_sampling_device_body.inl")
        set_tests_properties(strix-token-sampling-launch-schedule PROPERTIES
            LABELS "cpu;sampling;contracts" TIMEOUT 30)
        add_test(NAME strix-qwen4-convert-tests
            COMMAND "${Python3_EXECUTABLE}" -B "${CMAKE_CURRENT_SOURCE_DIR}/tests/qwen4_convert_test.py")
        set_tests_properties(strix-qwen4-convert-tests PROPERTIES
            LABELS "cpu;qwen;tools" TIMEOUT 120 SKIP_RETURN_CODE 77)
        add_test(NAME strix-qwen-fast-gate-long-tests
            COMMAND "${Python3_EXECUTABLE}" -B "${CMAKE_CURRENT_SOURCE_DIR}/tests/qwen_fast_gate_long_tests.py")
        set_tests_properties(strix-qwen-fast-gate-long-tests PROPERTIES
            LABELS "cpu;qwen;tools" TIMEOUT 60 SKIP_RETURN_CODE 77)
        # The gate capture test needs numpy + torch; register it only where both import,
        # so the CI evidence step never sees a skipped case.
        execute_process(COMMAND "${Python3_EXECUTABLE}" -c "import numpy, torch"
            RESULT_VARIABLE strix_qwen4_torch_rc OUTPUT_QUIET ERROR_QUIET)
        if(strix_qwen4_torch_rc EQUAL 0)
            add_test(NAME strix-qwen4-gate-capture-tests
                COMMAND "${Python3_EXECUTABLE}" -B "${CMAKE_CURRENT_SOURCE_DIR}/tests/qwen4_gate_capture_test.py")
            set_tests_properties(strix-qwen4-gate-capture-tests PROPERTIES
                LABELS "cpu;qwen;tools;gate" TIMEOUT 300 SKIP_RETURN_CODE 77)
        endif()
        add_test(NAME strix-qwen4-join-tests
            COMMAND "${Python3_EXECUTABLE}" -B "${CMAKE_CURRENT_SOURCE_DIR}/tests/qwen4_join_test.py")
        set_tests_properties(strix-qwen4-join-tests PROPERTIES LABELS "cpu;qwen;tools" TIMEOUT 60)
        add_test(NAME strix-qwen4-mtp-relayout-tests
            COMMAND "${Python3_EXECUTABLE}" -B "${CMAKE_CURRENT_SOURCE_DIR}/tests/qwen4_mtp_relayout_test.py")
        set_tests_properties(strix-qwen4-mtp-relayout-tests PROPERTIES LABELS "cpu;qwen;tools" TIMEOUT 60)
        # Synthetic width-2048 TRLDNS1 fixture for strix-hip-dense-trellis-tests (host part).
        add_test(NAME strix-dense-trellis-synthetic-fixture-tests
            COMMAND "${Python3_EXECUTABLE}" -B "${CMAKE_CURRENT_SOURCE_DIR}/tests/dense_trellis_synthetic_fixture_test.py")
        set_tests_properties(strix-dense-trellis-synthetic-fixture-tests PROPERTIES
            LABELS "cpu;trellis;tools" TIMEOUT 300 SKIP_RETURN_CODE 77)
    endif()
endif()
if(BUILD_TESTING AND CMAKE_EXPORT_COMPILE_COMMANDS AND CMAKE_GENERATOR MATCHES "Ninja|Makefiles"
        AND NOT STRIX_CUDA_DS41_ONLY)
    strix_find_python_interpreter(QUIET)
    if(Python3_Interpreter_FOUND)
        set(strix_host_fp_test_options)
        if(STRIX_HOST_LOGPROB_UNCONTRACTED)
            list(APPEND strix_host_fp_test_options --uncontracted-logprob)
        endif()
        add_test(NAME strix-host-fp-flags-tests COMMAND ${Python3_EXECUTABLE} -B
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/host_fp_flags_test.py"
            "${CMAKE_CURRENT_BINARY_DIR}/compile_commands.json"
            ${strix_host_fp_test_options})
    endif()
endif()
if(BUILD_TESTING)
    add_compile_definitions("$<$<COMPILE_LANGUAGE:CUDA,HIP>:STRIX_STRICT_GRAPH_CAPTURE=1>")
    add_executable(strix-ieee-half-tests tests/ieee_half_tests.cpp)
    target_include_directories(strix-ieee-half-tests PRIVATE include)
    target_compile_features(strix-ieee-half-tests PRIVATE cxx_std_20)
    strix_target_warnings(strix-ieee-half-tests)
    add_test(NAME strix-ieee-half-tests COMMAND strix-ieee-half-tests)
endif()
include(cmake/StrixSession.cmake)
include(cmake/StrixResourceContracts.cmake)
add_library(strix_prefix_ring STATIC src/core/prefix_ring.cpp src/core/sha256.cpp)
target_include_directories(strix_prefix_ring PUBLIC include PRIVATE src)
target_compile_features(strix_prefix_ring PUBLIC cxx_std_20)
if(BUILD_TESTING)
    add_executable(strix-prefix-ring-tests tests/prefix_ring_tests.cpp)
    target_link_libraries(strix-prefix-ring-tests PRIVATE strix_prefix_ring)
    add_test(NAME strix-prefix-ring-tests COMMAND strix-prefix-ring-tests)
endif()
include(cmake/StrixVisionPreprocess.cmake)
# Calibrated low-bit pack tool (host): checkpoint + calibration input statistics -> low-bit pack sidecar.
add_executable(strix-lowbit-calib-pack tools/lowbit_calib_pack.cpp)
target_link_libraries(strix-lowbit-calib-pack PRIVATE strix-weight strix_serve_json)
target_include_directories(strix-lowbit-calib-pack PRIVATE src include)
strix_target_warnings(strix-lowbit-calib-pack)
add_executable(strix-moe-expert-refit tools/moe_expert_refit.cpp)
target_link_libraries(strix-moe-expert-refit PRIVATE strix-weight strix_serve_json)
target_include_directories(strix-moe-expert-refit PRIVATE src)
strix_target_warnings(strix-moe-expert-refit)
# Recorded input rows of a device tap (any engine) -> per-layer calibration statistics for strix-lowbit-calib-pack.
add_executable(strix-calib-moments-from-rows tools/calib_moments_from_rows.cpp)
target_link_libraries(strix-calib-moments-from-rows PRIVATE strix-weight)
target_include_directories(strix-calib-moments-from-rows PRIVATE src include)
strix_target_warnings(strix-calib-moments-from-rows)
# One BF16 safetensors matrix (+ optional input moments) -> rot-lut4-g32-v1 / rot-lut6-g32-v1 image.
add_executable(strix-bf16-rot-lut-pack tools/bf16_rot_lut_pack.cpp)
target_link_libraries(strix-bf16-rot-lut-pack PRIVATE strix-weight Threads::Threads)
target_include_directories(strix-bf16-rot-lut-pack PRIVATE src include)
strix_target_warnings(strix-bf16-rot-lut-pack)
# Optional CUDA accelerators of the rot-lut325 / rot-lut275 plain and calibrated coders (strix/weight/rot_lut_pack_cuda.hpp):
# bitwise the CPU coders' payloads and numbers. Without STRIX_ENABLE_CUDA the library is host only and reports compiled() == false.
add_library(strix_rot_lut_pack_cuda STATIC src/weight/rot_lut_pack_cuda.cpp)
target_link_libraries(strix_rot_lut_pack_cuda PRIVATE strix-weight)
target_include_directories(strix_rot_lut_pack_cuda PUBLIC include PRIVATE src)
target_compile_features(strix_rot_lut_pack_cuda PUBLIC cxx_std_20)
# Host warnings only on the C++ sources (nvcc does not take the host compiler's flags directly).
# The wrapper computes the calibrated coder's block metrics: no contraction, as every packer (/fp:strict).
if(MSVC)
    set(_strix_rlp_warn /W4 /fp:strict)
    if(STRIX_WARNINGS_AS_ERRORS)
        list(APPEND _strix_rlp_warn /WX)
    endif()
else()
    set(_strix_rlp_warn -Wall -Wextra -Wpedantic -Wconversion -Wshadow -ffp-contract=off)
    if(STRIX_WARNINGS_AS_ERRORS)
        list(APPEND _strix_rlp_warn -Werror)
    endif()
endif()
target_compile_options(strix_rot_lut_pack_cuda PRIVATE "$<$<COMPILE_LANGUAGE:CXX>:${_strix_rlp_warn}>")
if(STRIX_ENABLE_CUDA)
    add_library(strix_rot_lut_pack_cuda_fast STATIC src/cuda/core/rot_lut_pair_coder_fast.cu)
    target_include_directories(strix_rot_lut_pack_cuda_fast PRIVATE include src)
    target_link_libraries(strix_rot_lut_pack_cuda_fast PRIVATE CUDA::cudart CUDA::cublas CUDA::cusolver)
    target_compile_options(strix_rot_lut_pack_cuda_fast PRIVATE
        $<$<COMPILE_LANGUAGE:CUDA>:--fmad=true;--expt-relaxed-constexpr>)
    if(STRIX_WARNINGS_AS_ERRORS)
        target_compile_options(strix_rot_lut_pack_cuda_fast PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--Werror=all-warnings>)
    endif()
    set_target_properties(strix_rot_lut_pack_cuda_fast PROPERTIES CUDA_STANDARD 20 CUDA_STANDARD_REQUIRED ON)

    target_sources(strix_rot_lut_pack_cuda PRIVATE src/cuda/core/rot_lut_pair_coder.cu)
    target_compile_definitions(strix_rot_lut_pack_cuda PRIVATE STRIX_ROT_LUT_PACK_CUDA_ENABLED=1)
    target_link_libraries(strix_rot_lut_pack_cuda PRIVATE strix_rot_lut_pack_cuda_fast CUDA::cudart)
    # No contraction: the FP64 scale search must round exactly as the host coder does. The format's codebook is
    # constexpr std::array (strix/core/rot_lut325.hpp), read on the device as the shared CUDA core reads it.
    target_compile_options(strix_rot_lut_pack_cuda PRIVATE
        $<$<COMPILE_LANGUAGE:CUDA>:--fmad=false;--prec-div=true;--prec-sqrt=true;--ftz=false;--expt-relaxed-constexpr>)
    if(STRIX_WARNINGS_AS_ERRORS)
        target_compile_options(strix_rot_lut_pack_cuda PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--Werror=all-warnings>)
    endif()
    set_target_properties(strix_rot_lut_pack_cuda PROPERTIES CUDA_STANDARD 20 CUDA_STANDARD_REQUIRED ON)
endif()
# Optional HIP accelerator of the H64 pair plain coder (strix/weight/rot_lut_pack_hip.hpp, any HIP target incl.
# gfx1151): the host search instantiated on the device, bitwise the CPU coder's payload and error sums. Without
# STRIX_ENABLE_HIP_RUNTIME the library is host only and reports compiled() == false.
add_library(strix_rot_lut_pack_hip STATIC src/weight/rot_lut_pack_hip.cpp)
target_link_libraries(strix_rot_lut_pack_hip PRIVATE strix-weight)
target_include_directories(strix_rot_lut_pack_hip PUBLIC include PRIVATE src)
target_compile_features(strix_rot_lut_pack_hip PUBLIC cxx_std_20)
target_compile_options(strix_rot_lut_pack_hip PRIVATE "$<$<COMPILE_LANGUAGE:CXX>:${_strix_rlp_warn}>")
# Its device half (src/core/rot_lut_pair_coder.hip) is added with the HIP runtime targets below.
# Matrices of a checkpoint (+ optional input moments) -> one checked pack of rot-lut4-g32-v1 / rot-lut6-g32-v1 entries.
add_executable(strix-rot-lut-pack-build tools/rot_lut_pack_build.cpp)
# --family binds each family's own tensor naming map (ERNIE's reads its checkpoint schema inventory).
target_link_libraries(strix-rot-lut-pack-build PRIVATE strix_ernie_inventory strix-weight strix_rot_lut_pack_cuda strix_rot_lut_pack_hip
    Threads::Threads)
target_include_directories(strix-rot-lut-pack-build PRIVATE src include)
strix_target_warnings(strix-rot-lut-pack-build)
# Coder timing on synthetic rows (factor + coding seconds, image hash): no model, no device.
add_executable(strix-rot-lut-calib-bench EXCLUDE_FROM_ALL tools/bench/rot_lut_calib_bench.cpp)
target_include_directories(strix-rot-lut-calib-bench PRIVATE src include)
target_compile_features(strix-rot-lut-calib-bench PRIVATE cxx_std_20)
target_link_libraries(strix-rot-lut-calib-bench PRIVATE Threads::Threads)
strix_target_warnings(strix-rot-lut-calib-bench)
# STRIX_HIP_BF16_FIXED_TRACE files (one per run) -> race / nondet / width findings with the exact call shapes.
add_executable(strix-bf16-fixed-trace-check tools/bf16_fixed_trace_check.cpp)
target_include_directories(strix-bf16-fixed-trace-check PRIVATE src)
target_compile_features(strix-bf16-fixed-trace-check PRIVATE cxx_std_20)
strix_target_warnings(strix-bf16-fixed-trace-check)
add_executable(strix-q6p32-pack tools/weight/q6p32_pack.cpp)
target_link_libraries(strix-q6p32-pack PRIVATE strix_core)
strix_target_warnings(strix-q6p32-pack)

add_executable(strix-lowbit-pack-plan tools/lowbit_pack_plan.cpp)
target_link_libraries(strix-lowbit-pack-plan PRIVATE strix-weight)
strix_target_warnings(strix-lowbit-pack-plan)
add_executable(strix-pack tools/strix_pack.cpp)
target_link_libraries(strix-pack PRIVATE strix-weight)
target_include_directories(strix-pack PRIVATE src)
strix_target_warnings(strix-pack)
# The packers' clip and error-feedback sums choose stored bytes: no floating-point contraction (as strix-weight).
if(MSVC)
    target_compile_options(strix-lowbit-calib-pack PRIVATE /fp:strict)
    target_compile_options(strix-moe-expert-refit PRIVATE /fp:strict)
    target_compile_options(strix-pack PRIVATE /fp:strict)
    target_compile_options(strix-bf16-rot-lut-pack PRIVATE /fp:strict)
    target_compile_options(strix-rot-lut-pack-build PRIVATE /fp:strict)
    target_compile_options(strix-rot-lut-calib-bench PRIVATE /fp:strict)
else()
    target_compile_options(strix-lowbit-calib-pack PRIVATE -ffp-contract=off)
    target_compile_options(strix-moe-expert-refit PRIVATE -ffp-contract=off)
    target_compile_options(strix-pack PRIVATE -ffp-contract=off)
    target_compile_options(strix-bf16-rot-lut-pack PRIVATE -ffp-contract=off)
    target_compile_options(strix-rot-lut-pack-build PRIVATE -ffp-contract=off)
    target_compile_options(strix-rot-lut-calib-bench PRIVATE -ffp-contract=off)
endif()
if(BUILD_TESTING AND STRIX_ENABLE_CUDA)
    # Host C++ only: links the coder library and cudart. --bench prints CPU vs device coder timings.
    add_executable(strix-cuda-rot-lut-pack-coder-tests tests/cuda_core/rot_lut_pack_coder_tests.cpp)
    target_link_libraries(strix-cuda-rot-lut-pack-coder-tests PRIVATE strix_rot_lut_pack_cuda strix-weight CUDA::cudart Threads::Threads)
    target_include_directories(strix-cuda-rot-lut-pack-coder-tests PRIVATE include src)
    strix_target_warnings(strix-cuda-rot-lut-pack-coder-tests)
    if(NOT MSVC)
        target_compile_options(strix-cuda-rot-lut-pack-coder-tests PRIVATE -ffp-contract=off)
    endif()
    add_test(NAME strix-cuda-rot-lut-pack-coder-tests COMMAND strix-cuda-rot-lut-pack-coder-tests)
    set_tests_properties(strix-cuda-rot-lut-pack-coder-tests PROPERTIES SKIP_RETURN_CODE 77)
endif()
if(BUILD_TESTING)
    add_executable(weight_resident_slices_tests tests/weight_resident_slices_tests.cpp)
    target_link_libraries(weight_resident_slices_tests PRIVATE strix-weight)
    strix_target_warnings(weight_resident_slices_tests)
    add_test(NAME weight-resident-slices COMMAND weight_resident_slices_tests)
    add_executable(weight_lowbit_tests tests/weight_lowbit_tests.cpp)
    target_link_libraries(weight_lowbit_tests PRIVATE strix-weight strix_device)
    target_include_directories(weight_lowbit_tests PRIVATE src include)
    strix_target_warnings(weight_lowbit_tests)
    add_test(NAME weight-lowbit COMMAND weight_lowbit_tests)
    add_executable(decoded_f16_staging_tests tests/decoded_f16_staging_tests.cpp)
    target_link_libraries(decoded_f16_staging_tests PRIVATE strix-weight)
    target_include_directories(decoded_f16_staging_tests PRIVATE src include)
    strix_target_warnings(decoded_f16_staging_tests)
    add_test(NAME decoded-f16-staging COMMAND decoded_f16_staging_tests)
    add_executable(weight_e4m3_rows_tests tests/weight_e4m3_rows_tests.cpp)
    target_link_libraries(weight_e4m3_rows_tests PRIVATE strix-weight)
    target_include_directories(weight_e4m3_rows_tests PRIVATE src include)
    strix_target_warnings(weight_e4m3_rows_tests)
    add_test(NAME weight-e4m3-rows COMMAND weight_e4m3_rows_tests)
    add_executable(weight_mxfp4_rows_tests tests/weight_mxfp4_rows_tests.cpp)
    target_link_libraries(weight_mxfp4_rows_tests PRIVATE strix-weight)
    target_include_directories(weight_mxfp4_rows_tests PRIVATE src include)
    strix_target_warnings(weight_mxfp4_rows_tests)
    add_test(NAME weight-mxfp4-rows COMMAND weight_mxfp4_rows_tests)
    add_executable(weight_bf16_band_tests tests/weight_bf16_band_tests.cpp)
    target_link_libraries(weight_bf16_band_tests PRIVATE strix-weight)
    target_include_directories(weight_bf16_band_tests PRIVATE src include)
    strix_target_warnings(weight_bf16_band_tests)
    add_test(NAME weight-bf16-band COMMAND weight_bf16_band_tests)
    add_executable(weight_lowbit_pack_tests tests/weight_lowbit_pack_tests.cpp)
    target_link_libraries(weight_lowbit_pack_tests PRIVATE strix-weight)
    target_include_directories(weight_lowbit_pack_tests PRIVATE src include)
    strix_target_warnings(weight_lowbit_pack_tests)
    add_test(NAME weight-lowbit-pack COMMAND weight_lowbit_pack_tests)
    add_executable(weight_lowbit_gptq_tests tests/weight_lowbit_gptq_tests.cpp)
    target_link_libraries(weight_lowbit_gptq_tests PRIVATE strix-weight)
    target_include_directories(weight_lowbit_gptq_tests PRIVATE src include)
    strix_target_warnings(weight_lowbit_gptq_tests)
    add_test(NAME weight-lowbit-gptq COMMAND weight_lowbit_gptq_tests)
    add_executable(weight_strixpack_tests tests/weight_strixpack_tests.cpp)
    target_link_libraries(weight_strixpack_tests PRIVATE strix-weight)
    target_include_directories(weight_strixpack_tests PRIVATE src include)
    strix_target_warnings(weight_strixpack_tests)
    add_test(NAME weight-strixpack COMMAND weight_strixpack_tests)
    add_executable(moe_expert_sp_chunk_tests tests/moe_expert_sp_chunk_tests.cpp)
    target_link_libraries(moe_expert_sp_chunk_tests PRIVATE strix-weight)
    target_include_directories(moe_expert_sp_chunk_tests PRIVATE src include)
    strix_target_warnings(moe_expert_sp_chunk_tests)
    add_test(NAME moe-expert-sp-chunk COMMAND moe_expert_sp_chunk_tests)
    add_executable(moe_sp_expert_blob_tests tests/moe_sp_expert_blob_tests.cpp)
    target_link_libraries(moe_sp_expert_blob_tests PRIVATE strix-weight)
    target_include_directories(moe_sp_expert_blob_tests PRIVATE src include)
    strix_target_warnings(moe_sp_expert_blob_tests)
    add_test(NAME moe-sp-expert-blob COMMAND moe_sp_expert_blob_tests)
    add_executable(weight_strixpack_conformance tests/weight_strixpack_conformance.cpp src/moe_plan.cpp)
    target_link_libraries(weight_strixpack_conformance PRIVATE strix-weight)
    target_include_directories(weight_strixpack_conformance PRIVATE src)
    strix_target_warnings(weight_strixpack_conformance)
    add_test(NAME weight-strixpack-conformance COMMAND weight_strixpack_conformance
        "${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures/strixpack/v1")
    set_tests_properties(weight-strixpack-conformance PROPERTIES LABELS "cpu" TIMEOUT 120)
    add_executable(strix-weight-host-analysis tools/strixpack_host_analysis.cpp)
    target_link_libraries(strix-weight-host-analysis PRIVATE strix-weight)
    target_include_directories(strix-weight-host-analysis PRIVATE src)
    strix_target_warnings(strix-weight-host-analysis)
    if(MSVC)
        target_compile_options(weight_strixpack_conformance PRIVATE /fp:strict)
        target_compile_options(strix-weight-host-analysis PRIVATE /fp:strict)
    else()
        target_compile_options(weight_strixpack_conformance PRIVATE -ffp-contract=off)
        target_compile_options(strix-weight-host-analysis PRIVATE -ffp-contract=off)
    endif()
    strix_find_python_interpreter(QUIET)
    if(Python3_Interpreter_FOUND)
        add_test(NAME strix-moe-expert-refit-test COMMAND "${Python3_EXECUTABLE}" -I
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/moe_expert_refit_test.py" $<TARGET_FILE:strix-moe-expert-refit>
            $<TARGET_FILE:strix-calib-moments-from-rows>)
        add_test(NAME weight-pack-product COMMAND "${Python3_EXECUTABLE}" -I
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/weight_pack_product_test.py" $<TARGET_FILE:strix-pack>)
        add_test(NAME strix-exact-rows-vopd-host-test COMMAND "${Python3_EXECUTABLE}" -I
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/exact_rows_vopd_test.py")
        add_test(NAME weight-strixpack-export COMMAND "${Python3_EXECUTABLE}" -B
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/weight_strixpack_export_test.py" $<TARGET_FILE:strix-lowbit-calib-pack>)
    endif()
    add_executable(weight_pack_sources_tests tests/weight_pack_sources_tests.cpp src/moe_plan.cpp)
    target_link_libraries(weight_pack_sources_tests PRIVATE strix-weight)
    target_include_directories(weight_pack_sources_tests PRIVATE src)
    strix_target_warnings(weight_pack_sources_tests)
    add_test(NAME weight-pack-sources COMMAND weight_pack_sources_tests)
    if(Python3_Interpreter_FOUND)
        add_test(NAME weight-pack-sharded COMMAND "${Python3_EXECUTABLE}" -I
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/weight_pack_sharded_test.py" $<TARGET_FILE:strix-lowbit-calib-pack>
            $<TARGET_FILE:strix-lowbit-pack-plan> "${CMAKE_CURRENT_SOURCE_DIR}/examples/ernie-pack-description.json")
    endif()
    add_executable(weight_sp4_pack_tests tests/weight_sp4_pack_tests.cpp)
    target_link_libraries(weight_sp4_pack_tests PRIVATE strix-weight)
    target_include_directories(weight_sp4_pack_tests PRIVATE src include)
    strix_target_warnings(weight_sp4_pack_tests)
    add_test(NAME weight-sp4-pack COMMAND weight_sp4_pack_tests)
    add_executable(weight_microscaled_encode_test tests/weight/microscaled_encode_test.cpp)
    target_link_libraries(weight_microscaled_encode_test PRIVATE strix-weight)
    target_include_directories(weight_microscaled_encode_test PRIVATE include)
    target_compile_features(weight_microscaled_encode_test PRIVATE cxx_std_20)
    strix_target_warnings(weight_microscaled_encode_test)
    add_test(NAME weight-microscaled-encode COMMAND weight_microscaled_encode_test)
    add_executable(weight_sp4_slice_test tests/weight/sp4_slice_test.cpp)
    target_include_directories(weight_sp4_slice_test PRIVATE include src)
    target_compile_features(weight_sp4_slice_test PRIVATE cxx_std_20)
    strix_target_warnings(weight_sp4_slice_test)
    add_test(NAME weight-sp4-slice COMMAND weight_sp4_slice_test)
    add_executable(weight_sp4_rank_pack_test tests/weight/sp4_rank_pack_test.cpp)
    target_include_directories(weight_sp4_rank_pack_test PRIVATE include src)
    target_compile_features(weight_sp4_rank_pack_test PRIVATE cxx_std_20)
    strix_target_warnings(weight_sp4_rank_pack_test)
    add_test(NAME weight-sp4-rank-pack COMMAND weight_sp4_rank_pack_test)
    add_executable(weight_row_pitch_tests tests/weight_row_pitch_tests.cpp)
    target_link_libraries(weight_row_pitch_tests PRIVATE strix-weight)
    strix_target_warnings(weight_row_pitch_tests)
    add_test(NAME weight-row-pitch COMMAND weight_row_pitch_tests)
    add_executable(strix-weight-decision-scope-tests tests/weight_decision_scope_tests.cpp)
    target_link_libraries(strix-weight-decision-scope-tests PRIVATE strix-weight)
    strix_target_warnings(strix-weight-decision-scope-tests)
    add_test(NAME weight-decision-scope COMMAND strix-weight-decision-scope-tests)
endif()
if(BUILD_TESTING)
    add_executable(strix-inkling2-mini-nvfp4-table-test tests/inkling2/mini_nvfp4_table_test.cpp)
    target_include_directories(strix-inkling2-mini-nvfp4-table-test PRIVATE src include)
    target_compile_features(strix-inkling2-mini-nvfp4-table-test PRIVATE cxx_std_20)
    strix_target_warnings(strix-inkling2-mini-nvfp4-table-test)
    if(MSVC)
        target_compile_options(strix-inkling2-mini-nvfp4-table-test PRIVATE /fp:strict)
    else()
        target_compile_options(strix-inkling2-mini-nvfp4-table-test PRIVATE -ffp-contract=off -fno-fast-math)
    endif()
    add_test(NAME strix-inkling2-mini-nvfp4-table-test COMMAND strix-inkling2-mini-nvfp4-table-test)
    set_tests_properties(strix-inkling2-mini-nvfp4-table-test PROPERTIES LABELS "cpu;inkling2")
    add_executable(strix-nvfp4-tile-words-test tests/core/nvfp4_tile_words_test.cpp)
    target_include_directories(strix-nvfp4-tile-words-test PRIVATE src include)
    target_compile_features(strix-nvfp4-tile-words-test PRIVATE cxx_std_20)
    strix_target_warnings(strix-nvfp4-tile-words-test)
    if(MSVC)
        target_compile_options(strix-nvfp4-tile-words-test PRIVATE /fp:strict)
    else()
        target_compile_options(strix-nvfp4-tile-words-test PRIVATE -ffp-contract=off -fno-fast-math)
    endif()
    add_test(NAME strix-nvfp4-tile-words-test COMMAND strix-nvfp4-tile-words-test)
    set_tests_properties(strix-nvfp4-tile-words-test PROPERTIES LABELS "cpu;exactness")
endif()
if(NOT STRIX_CUDA_DS41_ONLY)
    add_library(strix_inkling2_mini_checkpoint STATIC
        src/inkling2/inkling2_mini_checkpoint.cpp
        src/inkling2/inkling2_mini_pack_source.cpp
        src/inkling2/inkling2_mini_resident_weights.cpp)
    target_include_directories(strix_inkling2_mini_checkpoint PUBLIC src)
    target_link_libraries(strix_inkling2_mini_checkpoint PUBLIC strix-weight)
    strix_target_warnings(strix_inkling2_mini_checkpoint)
    target_link_libraries(strix-lowbit-calib-pack PRIVATE strix_inkling2_mini_checkpoint)
    target_compile_definitions(strix-lowbit-calib-pack PRIVATE STRIX_PACK_INKLING2_MINI)
    add_executable(strix-inkling2-nvfp4-calibrate tools/weight/nvfp4_calibrate.cpp)
    target_link_libraries(strix-inkling2-nvfp4-calibrate PRIVATE strix_inkling2_mini_checkpoint Threads::Threads)
    strix_target_warnings(strix-inkling2-nvfp4-calibrate)
    if(MSVC)
        target_compile_options(strix-inkling2-nvfp4-calibrate PRIVATE /fp:strict)
    else()
        target_compile_options(strix-inkling2-nvfp4-calibrate PRIVATE -ffp-contract=off)
    endif()
    add_executable(strix-inkling2-mini-inspect apps/inkling2_mini_inspect.cpp)
    target_link_libraries(strix-inkling2-mini-inspect PRIVATE strix_inkling2_mini_checkpoint)
    strix_target_warnings(strix-inkling2-mini-inspect)
    add_executable(strix-inkling2-mini-cpu
        apps/inkling2_mini_cpu.cpp
        apps/inkling2_mini_cpu_pack_study.cpp
        src/inkling2/inkling2_mini_host.cpp
        src/inkling2/inkling2_mini_dspark_reference.cpp)
    target_link_libraries(strix-inkling2-mini-cpu PRIVATE strix_inkling2_mini_checkpoint strix_serve)
    strix_target_warnings(strix-inkling2-mini-cpu)
    # Offline drafter acceptance (teacher-forced on dumped target taps): DFlash 2 vs the bundled DSpark, same taps.
    add_executable(strix-inkling2-mini-dflash-accept
        tests/inkling2/inkling2_mini_dflash_accept.cpp
        src/inkling2/inkling2_mini_dspark_reference.cpp)
    target_link_libraries(strix-inkling2-mini-dflash-accept PRIVATE strix_inkling2_mini_checkpoint strix_serve strix_spec_dflash)
    strix_target_warnings(strix-inkling2-mini-dflash-accept)
    if(MSVC)
        target_compile_options(strix-inkling2-mini-cpu PRIVATE /fp:strict)
    else()
        target_compile_options(strix-inkling2-mini-cpu PRIVATE -ffp-contract=off)
    endif()
    if(BUILD_TESTING)
        add_subdirectory(tests/inkling2)
    endif()
endif()
add_library(strix_ds41_http_session_owner STATIC src/deepseek41/http_session_owner.cpp)
target_include_directories(strix_ds41_http_session_owner PUBLIC src)
target_link_libraries(strix_ds41_http_session_owner PUBLIC strix_session_owner)
strix_target_warnings(strix_ds41_http_session_owner)
if(BUILD_TESTING)
    # CPU-only checks against the real HIP find_library command (toolkit priority and legacy fallback).
    add_test(NAME strix-hip-toolkit-lookup-tests
        COMMAND "${CMAKE_COMMAND}" "-DSTRIX_REPO_ROOT=${CMAKE_SOURCE_DIR}"
                -P "${CMAKE_SOURCE_DIR}/tests/cmake/hip_toolkit_paths_tests.cmake")
    set_tests_properties(strix-hip-toolkit-lookup-tests PROPERTIES LABELS "cpu;build")
    add_executable(strix-hip-hw-contract-tests tests/core/hip_hw_contract_test.cpp)
    target_include_directories(strix-hip-hw-contract-tests PRIVATE include src)
    target_compile_features(strix-hip-hw-contract-tests PRIVATE cxx_std_20)
    strix_target_warnings(strix-hip-hw-contract-tests)
    add_test(NAME strix-hip-hw-contract-tests COMMAND strix-hip-hw-contract-tests)
    set_tests_properties(strix-hip-hw-contract-tests PROPERTIES LABELS "cpu;weight;moe")

    add_executable(strix-moe-exact-grouped-order-tests tests/moe_exact_grouped_order_tests.cpp)
    target_include_directories(strix-moe-exact-grouped-order-tests PRIVATE include)
    target_compile_features(strix-moe-exact-grouped-order-tests PRIVATE cxx_std_20)
    target_link_libraries(strix-moe-exact-grouped-order-tests PRIVATE strix_model_description)
    strix_target_warnings(strix-moe-exact-grouped-order-tests)
    add_test(NAME strix-moe-exact-grouped-order-tests COMMAND strix-moe-exact-grouped-order-tests
        "${CMAKE_CURRENT_SOURCE_DIR}/models")
    set_tests_properties(strix-moe-exact-grouped-order-tests PROPERTIES LABELS "cpu;moe")

    add_executable(strix-moe-exact-plan-tests tests/moe_exact_plan_tests.cpp)
    target_include_directories(strix-moe-exact-plan-tests PRIVATE include)
    target_compile_features(strix-moe-exact-plan-tests PRIVATE cxx_std_20)
    strix_target_warnings(strix-moe-exact-plan-tests)
    add_test(NAME strix-moe-exact-plan-tests COMMAND strix-moe-exact-plan-tests)
    set_tests_properties(strix-moe-exact-plan-tests PROPERTIES LABELS "cpu;moe")

    add_executable(strix-exact-reduce-contract-tests tests/exact_reduce_contract_tests.cpp)
    target_compile_features(strix-exact-reduce-contract-tests PRIVATE cxx_std_20)
    strix_target_warnings(strix-exact-reduce-contract-tests)
    add_test(NAME strix-exact-reduce-contract-tests COMMAND strix-exact-reduce-contract-tests)

    add_executable(strix-sparse-select-policy-tests tests/sparse_select_policy_tests.cpp)
    target_include_directories(strix-sparse-select-policy-tests PRIVATE include)
    target_compile_features(strix-sparse-select-policy-tests PRIVATE cxx_std_20)
    strix_target_warnings(strix-sparse-select-policy-tests)
    add_test(NAME strix-sparse-select-policy-tests COMMAND strix-sparse-select-policy-tests)

    add_executable(strix-head-argmax-tests tests/head_argmax_tests.cpp)
    target_include_directories(strix-head-argmax-tests PRIVATE include)
    target_compile_features(strix-head-argmax-tests PRIVATE cxx_std_20)
    strix_target_warnings(strix-head-argmax-tests)
    add_test(NAME strix-head-argmax-tests COMMAND strix-head-argmax-tests)
    set_tests_properties(strix-head-argmax-tests PROPERTIES LABELS "cpu")
    # Shared multi-row logits pitch (strix/logit_rows.hpp) and the strided greedy pick admission.
    add_executable(strix-logit-rows-tests tests/logit_rows_tests.cpp)
    target_include_directories(strix-logit-rows-tests PRIVATE include)
    target_compile_features(strix-logit-rows-tests PRIVATE cxx_std_20)
    strix_target_warnings(strix-logit-rows-tests)
    add_test(NAME strix-logit-rows-tests COMMAND strix-logit-rows-tests)
    set_tests_properties(strix-logit-rows-tests PROPERTIES LABELS "cpu")

    add_executable(strix-qwen-gdn-prepass-tests tests/qwen_gdn_prepass_tests.cpp)
    target_include_directories(strix-qwen-gdn-prepass-tests PRIVATE include)
    target_compile_features(strix-qwen-gdn-prepass-tests PRIVATE cxx_std_20)
    strix_target_warnings(strix-qwen-gdn-prepass-tests)
    add_test(NAME strix-qwen-gdn-prepass-tests COMMAND strix-qwen-gdn-prepass-tests)
    set_tests_properties(strix-qwen-gdn-prepass-tests PROPERTIES LABELS "cpu")

    add_executable(strix-gdn-prefill-overlap-tests tests/gdn_prefill_overlap_tests.cpp)
    target_include_directories(strix-gdn-prefill-overlap-tests PRIVATE include)
    target_compile_features(strix-gdn-prefill-overlap-tests PRIVATE cxx_std_20)
    strix_target_warnings(strix-gdn-prefill-overlap-tests)
    add_test(NAME strix-gdn-prefill-overlap-tests COMMAND strix-gdn-prefill-overlap-tests)
    set_tests_properties(strix-gdn-prefill-overlap-tests PROPERTIES LABELS "cpu")
    add_executable(strix-qsa-index-rb8-host-tests tests/qsa_index_rb8_host_tests.cpp)
    target_compile_features(strix-qsa-index-rb8-host-tests PRIVATE cxx_std_20)
    strix_target_warnings(strix-qsa-index-rb8-host-tests)
    add_test(NAME strix-qsa-index-rb8-host-tests COMMAND strix-qsa-index-rb8-host-tests)

    add_executable(strix-dist-transport-spec-tests tests/dist_transport_spec_tests.cpp)
    target_include_directories(strix-dist-transport-spec-tests PRIVATE include)
    target_compile_features(strix-dist-transport-spec-tests PRIVATE cxx_std_20)
    strix_target_warnings(strix-dist-transport-spec-tests)
    add_test(NAME strix-dist-transport-spec-tests COMMAND strix-dist-transport-spec-tests)
    # The RoCE v2 backend's wire rules and the zero-copy calls, without RDMA hardware, rdma-core or HIP.
    add_executable(strix-dist-rdma-protocol-tests tests/dist_rdma_protocol_tests.cpp)
    target_include_directories(strix-dist-rdma-protocol-tests PRIVATE include src)
    target_compile_features(strix-dist-rdma-protocol-tests PRIVATE cxx_std_20)
    target_link_libraries(strix-dist-rdma-protocol-tests PRIVATE Threads::Threads)
    strix_target_warnings(strix-dist-rdma-protocol-tests)
    add_test(NAME strix-dist-rdma-protocol-tests COMMAND strix-dist-rdma-protocol-tests)
    add_executable(strix-dist-link-cost-tests tests/dist_link_cost_tests.cpp)
    target_include_directories(strix-dist-link-cost-tests PRIVATE include)
    target_compile_features(strix-dist-link-cost-tests PRIVATE cxx_std_20)
    strix_target_warnings(strix-dist-link-cost-tests)
    add_test(NAME strix-dist-link-cost-tests COMMAND strix-dist-link-cost-tests)
    # GPU-direct part geometry (equal and link-rate weighted cuts) and the pure USB4 pairing / route-calibration rules:
    # header-only arithmetic, no stream and no device.
    add_executable(strix-dist-gpu-direct-parts-tests tests/dist_gpu_direct_parts_tests.cpp)
    target_include_directories(strix-dist-gpu-direct-parts-tests PRIVATE include)
    target_compile_features(strix-dist-gpu-direct-parts-tests PRIVATE cxx_std_20)
    strix_target_warnings(strix-dist-gpu-direct-parts-tests)
    add_test(NAME strix-dist-gpu-direct-parts-tests COMMAND strix-dist-gpu-direct-parts-tests)
    # Fused replay pair plan (one launch for a scatter + gather with nothing between them) and a host model of its
    # bit identity with the two-launch form: header-only, no stream and no device.
    add_executable(strix-dist-gpu-direct-pair-plan-tests tests/dist_gpu_direct_pair_plan_tests.cpp)
    target_include_directories(strix-dist-gpu-direct-pair-plan-tests PRIVATE include)
    target_compile_features(strix-dist-gpu-direct-pair-plan-tests PRIVATE cxx_std_20)
    strix_target_warnings(strix-dist-gpu-direct-pair-plan-tests)
    add_test(NAME strix-dist-gpu-direct-pair-plan-tests COMMAND strix-dist-gpu-direct-pair-plan-tests)
    add_executable(strix-dist-pairing-rules-tests tests/dist_pairing_rules_tests.cpp)
    target_include_directories(strix-dist-pairing-rules-tests PRIVATE src)
    target_compile_features(strix-dist-pairing-rules-tests PRIVATE cxx_std_20)
    strix_target_warnings(strix-dist-pairing-rules-tests)
    add_test(NAME strix-dist-pairing-rules-tests COMMAND strix-dist-pairing-rules-tests)

    add_executable(strix-device-profile-host-tests tests/device_profile_host_tests.cpp src/device_profile.cpp)
    target_include_directories(strix-device-profile-host-tests PRIVATE include)
    target_compile_features(strix-device-profile-host-tests PRIVATE cxx_std_20)
    strix_target_warnings(strix-device-profile-host-tests)
    add_test(NAME strix-device-profile-host-tests COMMAND strix-device-profile-host-tests)
    add_executable(strix-hip-arch-layer-host-tests tests/hip_arch_layer_host_tests.cpp)
    target_include_directories(strix-hip-arch-layer-host-tests PRIVATE tests/stubs/hip_archguard include)
    target_compile_features(strix-hip-arch-layer-host-tests PRIVATE cxx_std_20)
    strix_target_warnings(strix-hip-arch-layer-host-tests)
    add_test(NAME strix-hip-arch-layer-host-tests COMMAND strix-hip-arch-layer-host-tests)
    add_test(NAME strix-hip-arch-dense-a8-target-host-tests COMMAND "${CMAKE_COMMAND}"
        -S "${CMAKE_CURRENT_SOURCE_DIR}/tests/device_profile_host/dense_a8_target"
        -B "${CMAKE_CURRENT_BINARY_DIR}/dense-a8-target-host-test" -G "${CMAKE_GENERATOR}")
    add_executable(strix-split-k-policy-host-tests tests/split_k_policy_host_tests.cpp)
    target_include_directories(strix-split-k-policy-host-tests PRIVATE include)
    target_compile_features(strix-split-k-policy-host-tests PRIVATE cxx_std_20)
    strix_target_warnings(strix-split-k-policy-host-tests)
    add_test(NAME strix-split-k-policy-host-tests COMMAND strix-split-k-policy-host-tests)
    add_executable(strix-scl-host-tests tests/scl_host_tests.cpp)
    target_include_directories(strix-scl-host-tests PRIVATE include)
    target_compile_features(strix-scl-host-tests PRIVATE cxx_std_20)
    strix_target_warnings(strix-scl-host-tests)
    add_test(NAME strix-scl-host-tests COMMAND strix-scl-host-tests)
    add_executable(strix-scl-decode-host-tests tests/scl_decode_host_tests.cpp)
    target_include_directories(strix-scl-decode-host-tests PRIVATE include)
    target_compile_features(strix-scl-decode-host-tests PRIVATE cxx_std_20)
    strix_target_warnings(strix-scl-decode-host-tests)
    add_test(NAME strix-scl-decode-host-tests COMMAND strix-scl-decode-host-tests)
    add_executable(strix-qwen35-dense-profile-host-tests tests/qwen35_dense_profile_host_tests.cpp)
    target_include_directories(strix-qwen35-dense-profile-host-tests PRIVATE include)
    target_compile_features(strix-qwen35-dense-profile-host-tests PRIVATE cxx_std_20)
    strix_target_warnings(strix-qwen35-dense-profile-host-tests)
    add_test(NAME strix-qwen35-dense-profile-host-tests COMMAND strix-qwen35-dense-profile-host-tests)

    add_executable(strix-qwen-prefill-allocation-tests tests/qwen_prefill_allocation_tests.cpp)
    target_include_directories(strix-qwen-prefill-allocation-tests PRIVATE include src)
    target_compile_features(strix-qwen-prefill-allocation-tests PRIVATE cxx_std_20)
    strix_target_warnings(strix-qwen-prefill-allocation-tests)
    add_test(NAME strix-qwen-prefill-allocation-tests COMMAND strix-qwen-prefill-allocation-tests)
    add_executable(strix-qwen-dense-hip-profile-tests tests/qwen_dense_hip_profile_tests.cpp)
    target_include_directories(strix-qwen-dense-hip-profile-tests PRIVATE include)
    target_compile_features(strix-qwen-dense-hip-profile-tests PRIVATE cxx_std_20)
    strix_target_warnings(strix-qwen-dense-hip-profile-tests)
    add_test(NAME strix-qwen-dense-hip-profile-tests COMMAND strix-qwen-dense-hip-profile-tests
        "${CMAKE_CURRENT_SOURCE_DIR}/docs/models/qwen3.8-27b/README.md")
    set_tests_properties(strix-qwen-dense-hip-profile-tests PROPERTIES LABELS "cpu;profile")
    add_executable(strix-qwen35-prefill-windows-tests tests/qwen35_prefill_windows_tests.cpp)
    target_include_directories(strix-qwen35-prefill-windows-tests PRIVATE include)
    target_compile_features(strix-qwen35-prefill-windows-tests PRIVATE cxx_std_20)
    strix_target_warnings(strix-qwen35-prefill-windows-tests)
    add_test(NAME strix-qwen35-prefill-windows-tests COMMAND strix-qwen35-prefill-windows-tests)
    add_executable(strix-wave-fit-host-tests tests/wave_fit_host_tests.cpp)
    target_include_directories(strix-wave-fit-host-tests PRIVATE include)
    target_compile_features(strix-wave-fit-host-tests PRIVATE cxx_std_20)
    strix_target_warnings(strix-wave-fit-host-tests)
    add_test(NAME strix-wave-fit-host-tests COMMAND strix-wave-fit-host-tests)
    add_executable(strix-relative-bias-bound-tests tests/relative_bias_bound_tests.cpp)
    target_include_directories(strix-relative-bias-bound-tests PRIVATE include src)
    target_compile_features(strix-relative-bias-bound-tests PRIVATE cxx_std_20)
    strix_target_warnings(strix-relative-bias-bound-tests)
    add_test(NAME strix-relative-bias-bound-tests COMMAND strix-relative-bias-bound-tests)
    # TURBO prefill attention port (attn_core/bf16_relative_bias_prefill.hpp): block plan, tier admission, host model.
    add_executable(strix-bf16-relative-bias-prefill-tests tests/bf16_relative_bias_prefill_tests.cpp)
    target_include_directories(strix-bf16-relative-bias-prefill-tests PRIVATE include src)
    target_compile_features(strix-bf16-relative-bias-prefill-tests PRIVATE cxx_std_20)
    strix_target_warnings(strix-bf16-relative-bias-prefill-tests)
    add_test(NAME strix-bf16-relative-bias-prefill-tests COMMAND strix-bf16-relative-bias-prefill-tests)
    add_executable(strix-attn-row-share-tests tests/attn_row_share_tests.cpp)
    target_include_directories(strix-attn-row-share-tests PRIVATE include)
    target_compile_features(strix-attn-row-share-tests PRIVATE cxx_std_20)
    strix_target_warnings(strix-attn-row-share-tests)
    add_test(NAME strix-attn-row-share-tests COMMAND strix-attn-row-share-tests)
    add_executable(strix-attn-tagged-block-plan-tests tests/attn_tagged_block_plan_tests.cpp)
    target_include_directories(strix-attn-tagged-block-plan-tests PRIVATE include)
    target_compile_features(strix-attn-tagged-block-plan-tests PRIVATE cxx_std_20)
    strix_target_warnings(strix-attn-tagged-block-plan-tests)
    add_test(NAME strix-attn-tagged-block-plan-tests COMMAND strix-attn-tagged-block-plan-tests)
    add_executable(strix-parked-models-tests tests/parked_models_tests.cpp)
    target_include_directories(strix-parked-models-tests PRIVATE include)
    target_compile_features(strix-parked-models-tests PRIVATE cxx_std_20)
    strix_target_warnings(strix-parked-models-tests)
    add_test(NAME strix-parked-models-tests COMMAND strix-parked-models-tests)
    add_executable(strix-attn-f16-query-host-tests tests/attn_f16_query_host_tests.cpp)
    target_include_directories(strix-attn-f16-query-host-tests PRIVATE include src)
    target_compile_features(strix-attn-f16-query-host-tests PRIVATE cxx_std_20)
    strix_target_warnings(strix-attn-f16-query-host-tests)
    add_test(NAME strix-attn-f16-query-host-tests COMMAND strix-attn-f16-query-host-tests)
    add_executable(strix-prepared-flash-pipeline-host-tests tests/prepared_flash_pipeline_host_tests.cpp)
    target_include_directories(strix-prepared-flash-pipeline-host-tests PRIVATE include)
    target_compile_features(strix-prepared-flash-pipeline-host-tests PRIVATE cxx_std_20)
    strix_target_warnings(strix-prepared-flash-pipeline-host-tests)
    add_test(NAME strix-prepared-flash-pipeline-host-tests COMMAND strix-prepared-flash-pipeline-host-tests)
    add_executable(strix-attn-chunk-decode-tests tests/attn_chunk_decode_tests.cpp)
    target_include_directories(strix-attn-chunk-decode-tests PRIVATE src)
    target_compile_features(strix-attn-chunk-decode-tests PRIVATE cxx_std_20)
    strix_target_warnings(strix-attn-chunk-decode-tests)
    if(MSVC)
        target_compile_options(strix-attn-chunk-decode-tests PRIVATE /fp:strict)
    else()
        target_compile_options(strix-attn-chunk-decode-tests PRIVATE -ffp-contract=off -fno-fast-math)
    endif()
    add_test(NAME strix-attn-chunk-decode-tests COMMAND strix-attn-chunk-decode-tests)
    # The lane arithmetic must not depend on the binder's contraction flags: this TU contracts and enables FMA where it can.
    add_executable(strix-attn-chunk-decode-lane-tests tests/attn_chunk_decode_lane_tests.cpp)
    target_include_directories(strix-attn-chunk-decode-lane-tests PRIVATE src)
    target_compile_features(strix-attn-chunk-decode-lane-tests PRIVATE cxx_std_20)
    strix_target_warnings(strix-attn-chunk-decode-lane-tests)
    if(NOT MSVC)
        if(CMAKE_CXX_COMPILER_ID MATCHES "Clang")
            target_compile_options(strix-attn-chunk-decode-lane-tests PRIVATE -ffp-contract=fast-honor-pragmas)
        else()
            target_compile_options(strix-attn-chunk-decode-lane-tests PRIVATE -ffp-contract=fast)
        endif()
        if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64)$")
            target_compile_options(strix-attn-chunk-decode-lane-tests PRIVATE -mfma)
        endif()
    endif()
    add_test(NAME strix-attn-chunk-decode-lane-tests COMMAND strix-attn-chunk-decode-lane-tests)
    add_executable(strix-fma-rows-policy-tests tests/fma_rows_policy_tests.cpp)
    target_include_directories(strix-fma-rows-policy-tests PRIVATE include)
    target_compile_features(strix-fma-rows-policy-tests PRIVATE cxx_std_20)
    strix_target_warnings(strix-fma-rows-policy-tests)
    add_test(NAME strix-fma-rows-policy-tests COMMAND strix-fma-rows-policy-tests)
    add_executable(strix-fma-rows-blocked16-tests tests/fma_rows_blocked16_tests.cpp)
    target_include_directories(strix-fma-rows-blocked16-tests PRIVATE src)
    target_compile_features(strix-fma-rows-blocked16-tests PRIVATE cxx_std_20)
    strix_target_warnings(strix-fma-rows-blocked16-tests)
    add_test(NAME strix-fma-rows-blocked16-tests COMMAND strix-fma-rows-blocked16-tests)
    add_executable(strix-dense-row-plan-tests tests/dense_row_plan_tests.cpp)
    target_include_directories(strix-dense-row-plan-tests PRIVATE src include)
    target_compile_features(strix-dense-row-plan-tests PRIVATE cxx_std_20)
    strix_target_warnings(strix-dense-row-plan-tests)
    add_test(NAME strix-dense-row-plan-tests COMMAND strix-dense-row-plan-tests)
    # STRIX_HIP_BF16_FIXED_TRACE analyser: digest partition, file round trip, race / nondet / width verdicts.
    add_executable(strix-bf16-fixed-trace-tests tests/bf16_fixed_trace_tests.cpp)
    target_include_directories(strix-bf16-fixed-trace-tests PRIVATE src)
    target_compile_features(strix-bf16-fixed-trace-tests PRIVATE cxx_std_20)
    strix_target_warnings(strix-bf16-fixed-trace-tests)
    add_test(NAME strix-bf16-fixed-trace-tests COMMAND strix-bf16-fixed-trace-tests)

    add_executable(strix-core-resident-q8-tile-tests tests/core_resident_q8_tile_tests.cpp)
    target_include_directories(strix-core-resident-q8-tile-tests PRIVATE include src)
    target_compile_features(strix-core-resident-q8-tile-tests PRIVATE cxx_std_20)
    target_link_libraries(strix-core-resident-q8-tile-tests PRIVATE strix-weight)
    strix_target_warnings(strix-core-resident-q8-tile-tests)
    add_test(NAME strix-core-resident-q8-tile-tests COMMAND strix-core-resident-q8-tile-tests)
    strix_find_python_interpreter(QUIET)
    if(Python3_Interpreter_FOUND)
        # Source form of the shared EXACT dense decode attention (fp contraction pinned, one arithmetic copy).
        add_test(NAME strix-dense-decode-exact-form-tests
            COMMAND ${Python3_EXECUTABLE} -B ${CMAKE_SOURCE_DIR}/tests/dense_decode_exact_form_tests.py)
        # Kernel contract checker (tools/check_kernel_scratch.py): allowance / launch-budget parser, budget check and
        # machine-code identity normalisation against planted controls; no GPU, no binary.
        add_test(NAME strix-kernel-contract-self-test
            COMMAND ${Python3_EXECUTABLE} -B ${CMAKE_SOURCE_DIR}/tools/check_kernel_scratch.py --self-test)
    endif()
    add_executable(strix-a4-tiles-host-tests tests/a4_tiles_host_tests.cpp)
    target_include_directories(strix-a4-tiles-host-tests PRIVATE src)
    target_compile_features(strix-a4-tiles-host-tests PRIVATE cxx_std_20)
    strix_target_warnings(strix-a4-tiles-host-tests)
    add_test(NAME strix-a4-tiles-host-tests COMMAND strix-a4-tiles-host-tests)
    add_executable(strix-attention-split-plan-host-tests tests/attention_split_plan_host_tests.cpp)
    target_include_directories(strix-attention-split-plan-host-tests PRIVATE include)
    target_compile_features(strix-attention-split-plan-host-tests PRIVATE cxx_std_20)
    strix_target_warnings(strix-attention-split-plan-host-tests)
    add_test(NAME strix-attention-split-plan-host-tests COMMAND strix-attention-split-plan-host-tests)
    add_executable(strix-attention-partition-fixed-host-tests tests/attention_partition_fixed_host_tests.cpp)
    target_include_directories(strix-attention-partition-fixed-host-tests PRIVATE include src)
    target_compile_features(strix-attention-partition-fixed-host-tests PRIVATE cxx_std_20)
    strix_target_warnings(strix-attention-partition-fixed-host-tests)
    add_test(NAME strix-attention-partition-fixed-host-tests COMMAND strix-attention-partition-fixed-host-tests)
    add_executable(strix-inkling2-fixed-prompt-moe-route-host-tests tests/inkling2_fixed_prompt_moe_route_host_tests.cpp)
    target_include_directories(strix-inkling2-fixed-prompt-moe-route-host-tests PRIVATE include src)
    target_compile_features(strix-inkling2-fixed-prompt-moe-route-host-tests PRIVATE cxx_std_20)
    strix_target_warnings(strix-inkling2-fixed-prompt-moe-route-host-tests)
    add_test(NAME strix-inkling2-fixed-prompt-moe-route-host-tests COMMAND strix-inkling2-fixed-prompt-moe-route-host-tests)

    add_executable(strix-long-context-attention-host-tests tests/long_context_attention_host_tests.cpp)
    target_include_directories(strix-long-context-attention-host-tests PRIVATE src include)
    target_compile_features(strix-long-context-attention-host-tests PRIVATE cxx_std_20)
    strix_target_warnings(strix-long-context-attention-host-tests)
    if(NOT MSVC)
        target_compile_options(strix-long-context-attention-host-tests PRIVATE -ffp-contract=off)
    endif()
    add_test(NAME strix-long-context-attention-host-tests COMMAND strix-long-context-attention-host-tests)

    add_executable(strix-attention-row-walk-host-tests tests/attention_row_walk_host_tests.cpp)
    target_include_directories(strix-attention-row-walk-host-tests PRIVATE include)
    target_compile_features(strix-attention-row-walk-host-tests PRIVATE cxx_std_20)
    strix_target_warnings(strix-attention-row-walk-host-tests)
    add_test(NAME strix-attention-row-walk-host-tests COMMAND strix-attention-row-walk-host-tests)
    # Vector read of packed BF16 cache rows (attn_core/packed_row_read.hpp) == the scalar per-column read.
    add_executable(strix-attn-core-packed-row-read-host-tests tests/attn_core_packed_row_read_host_tests.cpp)
    target_include_directories(strix-attn-core-packed-row-read-host-tests PRIVATE include src)
    target_compile_features(strix-attn-core-packed-row-read-host-tests PRIVATE cxx_std_20)
    strix_target_warnings(strix-attn-core-packed-row-read-host-tests)
    add_test(NAME strix-attn-core-packed-row-read-host-tests COMMAND strix-attn-core-packed-row-read-host-tests)
    # Transposed butterfly halving of the CUDA decode attention scores: bits == the contract's per-dot xor butterfly.
    add_executable(strix-attention-score-reduce-host-tests tests/attention_score_reduce_host_tests.cpp)
    target_include_directories(strix-attention-score-reduce-host-tests PRIVATE include)
    target_compile_features(strix-attention-score-reduce-host-tests PRIVATE cxx_std_20)
    strix_target_warnings(strix-attention-score-reduce-host-tests)
    target_link_libraries(strix-attention-score-reduce-host-tests PRIVATE Threads::Threads)
    add_test(NAME strix-attention-score-reduce-host-tests COMMAND strix-attention-score-reduce-host-tests)
    # K/V cache storage classes (strix/kv_storage.hpp, the model contract's AttentionKvStorage): bytes, role / tier policy,
    # contract binding, quantiser layouts, draft-cache ids == serial.
    add_executable(strix-kv-storage-tests tests/kv_storage_tests.cpp)
    target_include_directories(strix-kv-storage-tests PRIVATE include)
    target_compile_features(strix-kv-storage-tests PRIVATE cxx_std_20)
    strix_target_warnings(strix-kv-storage-tests)
    add_test(NAME strix-kv-storage-tests COMMAND strix-kv-storage-tests)
    # Reciprocal-scale NVFP4 K/V group codec (strix/attn/nvfp4_group_codec.hpp encode_4o6) == scalar reference.
    add_executable(strix-kv-nvfp4-recip-tests tests/kv_nvfp4_recip_tests.cpp)
    target_include_directories(strix-kv-nvfp4-recip-tests PRIVATE include)
    target_compile_features(strix-kv-nvfp4-recip-tests PRIVATE cxx_std_20)
    strix_target_warnings(strix-kv-nvfp4-recip-tests)
    add_test(NAME strix-kv-nvfp4-recip-tests COMMAND strix-kv-nvfp4-recip-tests)
    # STRIX_SERVE_PRESET: the command line and the server resolve the set through one binder (members, --kv, pages, refusal).
    add_executable(strix-inkling-serve-preset-parity-tests tests/inkling_serve_preset_parity_tests.cpp)
    target_include_directories(strix-inkling-serve-preset-parity-tests PRIVATE include src)
    target_compile_features(strix-inkling-serve-preset-parity-tests PRIVATE cxx_std_20)
    target_compile_definitions(strix-inkling-serve-preset-parity-tests PRIVATE STRIX_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}")
    strix_target_warnings(strix-inkling-serve-preset-parity-tests)
    add_test(NAME strix-inkling-serve-preset-parity-tests COMMAND strix-inkling-serve-preset-parity-tests)
    # NVFP4 K/V shadow decode contract (strix/attn/kv_nvfp4_decode.hpp): layout, BF16 sink / recent tile policy, dequantisation ==
    # the row codec, bytes per step, tile-split merge.
    add_executable(strix-kv-nvfp4-decode-tests tests/kv_nvfp4_decode_tests.cpp)
    target_include_directories(strix-kv-nvfp4-decode-tests PRIVATE include)
    target_compile_features(strix-kv-nvfp4-decode-tests PRIVATE cxx_std_20)
    strix_target_warnings(strix-kv-nvfp4-decode-tests)
    add_test(NAME strix-kv-nvfp4-decode-tests COMMAND strix-kv-nvfp4-decode-tests)
    set_tests_properties(strix-kv-nvfp4-decode-tests PROPERTIES LABELS "cpu;attn")
    # Shared row-weight images (strix/lowprec/row_weight.hpp): bytes, ties, staging, allocation sums, resolver fallback.
    # W4A4 MoE activation policy (strix/lowprec/a4_policy.hpp): words, A8 fallback, identity, smoothing folds.
    add_executable(strix-a4-policy-tests tests/a4_policy_tests.cpp)
    target_include_directories(strix-a4-policy-tests PRIVATE include)
    target_compile_features(strix-a4-policy-tests PRIVATE cxx_std_20)
    strix_target_warnings(strix-a4-policy-tests)
    add_test(NAME strix-a4-policy-tests COMMAND strix-a4-policy-tests)
    add_executable(strix-lowprec-row-weight-tests tests/lowprec_row_weight_tests.cpp)
    target_link_libraries(strix-lowprec-row-weight-tests PRIVATE strix-weight)
    target_include_directories(strix-lowprec-row-weight-tests PRIVATE include src)
    target_compile_features(strix-lowprec-row-weight-tests PRIVATE cxx_std_20)
    strix_target_warnings(strix-lowprec-row-weight-tests)
    add_test(NAME strix-lowprec-row-weight-tests COMMAND strix-lowprec-row-weight-tests)
    # Padded MMA head for narrow widths (STRIX_HEAD_PAD_NARROW): live-only picks, resolver read, route identity.
    add_executable(strix-resident-head-pad-narrow-tests tests/resident_head_pad_narrow_tests.cpp)
    target_link_libraries(strix-resident-head-pad-narrow-tests PRIVATE strix-weight)
    target_include_directories(strix-resident-head-pad-narrow-tests PRIVATE include src)
    target_compile_features(strix-resident-head-pad-narrow-tests PRIVATE cxx_std_20)
    strix_target_warnings(strix-resident-head-pad-narrow-tests)
    add_test(NAME strix-resident-head-pad-narrow-tests COMMAND strix-resident-head-pad-narrow-tests)
    # Resident KV page pool (strix/session/resident_kv_pages.hpp): byte budget, admission, pins, rollback, restore.
    add_executable(strix-session-resident-kv-pages-tests tests/session_resident_kv_pages_tests.cpp)
    target_link_libraries(strix-session-resident-kv-pages-tests PRIVATE strix_session Threads::Threads)
    target_include_directories(strix-session-resident-kv-pages-tests PRIVATE include src)
    target_compile_features(strix-session-resident-kv-pages-tests PRIVATE cxx_std_20)
    strix_target_warnings(strix-session-resident-kv-pages-tests)
    # The fixture checks with assert(): keep them live in Release / RelWithDebInfo.
    if(MSVC)
        target_compile_options(strix-session-resident-kv-pages-tests PRIVATE /UNDEBUG)
    else()
        target_compile_options(strix-session-resident-kv-pages-tests PRIVATE -UNDEBUG)
    endif()
    add_test(NAME strix-session-resident-kv-pages-tests COMMAND strix-session-resident-kv-pages-tests)
    # Shared KV precision toggle (strix/session/kv_precision.hpp): --kv / serve-config kv, per-tier resolution, per-engine
    # refusals, receipts, the CUDA Qwen dense attn8 adapter.
    add_executable(strix-kv-precision-tests tests/kv_precision_tests.cpp)
    target_include_directories(strix-kv-precision-tests PRIVATE include)
    target_compile_features(strix-kv-precision-tests PRIVATE cxx_std_20)
    target_link_libraries(strix-kv-precision-tests PRIVATE strix_serve_config)
    strix_target_warnings(strix-kv-precision-tests)
    add_test(NAME strix-kv-precision-tests COMMAND strix-kv-precision-tests)
    # KV form registry of every engine x backend (strix/session/kv_form_matrix.hpp) and the shared row codec
    # (strix/attn/kv_row_forms.hpp): round trip, read == reference within bound, EXACT unchanged, kKvCaps drift guard.
    add_executable(strix-kv-form-matrix-tests tests/kv_form_matrix_tests.cpp)
    target_include_directories(strix-kv-form-matrix-tests PRIVATE include src)
    target_compile_features(strix-kv-form-matrix-tests PRIVATE cxx_std_20)
    target_link_libraries(strix-kv-form-matrix-tests PRIVATE strix_serve_config strix_model_description)
    strix_target_warnings(strix-kv-form-matrix-tests)
    add_test(NAME strix-kv-form-matrix-tests COMMAND strix-kv-form-matrix-tests)
    set_tests_properties(strix-kv-form-matrix-tests PROPERTIES LABELS "cpu;attn")

    # Streamed-expert run epochs (both CUDA DS41 expert providers): run counters frozen at end_run, idle preload apart.
    add_executable(strix-expert-stream-epoch-tests tests/expert_stream_epoch_tests.cpp)
    target_include_directories(strix-expert-stream-epoch-tests PRIVATE include)
    target_compile_features(strix-expert-stream-epoch-tests PRIVATE cxx_std_20)
    target_link_libraries(strix-expert-stream-epoch-tests PRIVATE Threads::Threads)
    strix_target_warnings(strix-expert-stream-epoch-tests)
    add_test(NAME strix-expert-stream-epoch-tests COMMAND strix-expert-stream-epoch-tests)
    add_executable(strix-iu4a4-rot-host-tests tests/iu4a4_rot_host_tests.cpp)
    target_include_directories(strix-iu4a4-rot-host-tests PRIVATE include src)
    target_compile_features(strix-iu4a4-rot-host-tests PRIVATE cxx_std_20)
    strix_target_warnings(strix-iu4a4-rot-host-tests)
    add_test(NAME strix-iu4a4-rot-host-tests COMMAND strix-iu4a4-rot-host-tests)
    # Streamed W4A4 step search (grouped_iu4a4_csr stream_steps_kernel's per-candidate sums) == rot::weight_step, bitwise.
    add_executable(strix-iu4a4-rot-step-search-tests tests/iu4a4_rot_step_search_tests.cpp)
    target_include_directories(strix-iu4a4-rot-step-search-tests PRIVATE include src)
    target_compile_features(strix-iu4a4-rot-step-search-tests PRIVATE cxx_std_20)
    strix_target_warnings(strix-iu4a4-rot-step-search-tests)
    if(NOT MSVC)
        target_compile_options(strix-iu4a4-rot-step-search-tests PRIVATE -ffp-contract=off -fno-fast-math)
    endif()
    add_test(NAME strix-iu4a4-rot-step-search-tests COMMAND strix-iu4a4-rot-step-search-tests)
    # DS41 prefill flash calls per run of a chunk's windows: every row's addresses == the per-window calls'.
    add_executable(strix-ds41-flash-runs-tests tests/ds41_flash_runs_tests.cpp)
    target_include_directories(strix-ds41-flash-runs-tests PRIVATE include)
    target_compile_features(strix-ds41-flash-runs-tests PRIVATE cxx_std_20)
    strix_target_warnings(strix-ds41-flash-runs-tests)
    add_test(NAME strix-ds41-flash-runs-tests COMMAND strix-ds41-flash-runs-tests)
    # DS41 prefill BF16 mirror of the compressed KV entries: one conversion per (source layer, entries), same words read.
    add_executable(strix-ds41-kv16-mirror-tests tests/ds41_kv16_mirror_tests.cpp)
    target_include_directories(strix-ds41-kv16-mirror-tests PRIVATE include)
    target_compile_features(strix-ds41-kv16-mirror-tests PRIVATE cxx_std_20)
    strix_target_warnings(strix-ds41-kv16-mirror-tests)
    add_test(NAME strix-ds41-kv16-mirror-tests COMMAND strix-ds41-kv16-mirror-tests)
    # DS41 prefill indexer in segment launches (opt-in): groups of windows with different lane scratches, dispatch kept.
    add_executable(strix-ds41-index-segments-tests tests/ds41_index_segments_tests.cpp)
    target_include_directories(strix-ds41-index-segments-tests PRIVATE include)
    target_compile_features(strix-ds41-index-segments-tests PRIVATE cxx_std_20)
    strix_target_warnings(strix-ds41-index-segments-tests)
    add_test(NAME strix-ds41-index-segments-tests COMMAND strix-ds41-index-segments-tests)
    # Cache-aware tile of the scalar index-score scan (STRIX_DS41_IDX_SCAN_TILE): admission, traffic, same stores.
    add_executable(strix-index-scan-plan-tests tests/index_scan_plan_tests.cpp)
    target_include_directories(strix-index-scan-plan-tests PRIVATE include)
    target_compile_features(strix-index-scan-plan-tests PRIVATE cxx_std_20)
    strix_target_warnings(strix-index-scan-plan-tests)
    add_test(NAME strix-index-scan-plan-tests COMMAND strix-index-scan-plan-tests)
    # DS41 decode A8 operands: written only for a reader that takes them (trellis sites read F32).
    add_executable(strix-ds41-a8-readers-tests tests/ds41_a8_readers_tests.cpp)
    target_include_directories(strix-ds41-a8-readers-tests PRIVATE include)
    target_compile_features(strix-ds41-a8-readers-tests PRIVATE cxx_std_20)
    strix_target_warnings(strix-ds41-a8-readers-tests)
    add_test(NAME strix-ds41-a8-readers-tests COMMAND strix-ds41-a8-readers-tests)
    add_executable(strix-iu4a4-projection-layout-tests tests/iu4a4_projection_layout_tests.cpp)
    target_include_directories(strix-iu4a4-projection-layout-tests PRIVATE src)
    target_compile_features(strix-iu4a4-projection-layout-tests PRIVATE cxx_std_20)
    strix_target_warnings(strix-iu4a4-projection-layout-tests)
    add_test(NAME strix-iu4a4-projection-layout-tests COMMAND strix-iu4a4-projection-layout-tests)
    add_executable(strix-grouped-iu4a4-host-tests tests/grouped_iu4a4_host_tests.cpp)
    target_include_directories(strix-grouped-iu4a4-host-tests PRIVATE src include)
    target_compile_features(strix-grouped-iu4a4-host-tests PRIVATE cxx_std_20)
    strix_target_warnings(strix-grouped-iu4a4-host-tests)
    add_test(NAME strix-grouped-iu4a4-host-tests COMMAND strix-grouped-iu4a4-host-tests)
    add_executable(strix-routed-iu4a4-owned-host-tests tests/routed_iu4a4_owned_host_tests.cpp)
    target_include_directories(strix-routed-iu4a4-owned-host-tests PRIVATE src include)
    target_compile_features(strix-routed-iu4a4-owned-host-tests PRIVATE cxx_std_20)
    strix_target_warnings(strix-routed-iu4a4-owned-host-tests)
    add_test(NAME strix-routed-iu4a4-owned-host-tests COMMAND strix-routed-iu4a4-owned-host-tests)
    add_executable(strix-dense-pair-map-host-tests tests/dense_pair_map_host_tests.cpp)
    target_include_directories(strix-dense-pair-map-host-tests PRIVATE src)
    target_compile_features(strix-dense-pair-map-host-tests PRIVATE cxx_std_20)
    strix_target_warnings(strix-dense-pair-map-host-tests)
    add_test(NAME strix-dense-pair-map-host-tests COMMAND strix-dense-pair-map-host-tests)
    add_executable(strix-f16-hilo-host-tests tests/f16_hilo_host_tests.cpp)
    target_include_directories(strix-f16-hilo-host-tests PRIVATE src)
    target_compile_features(strix-f16-hilo-host-tests PRIVATE cxx_std_20)
    strix_target_warnings(strix-f16-hilo-host-tests)
    if(MSVC)
        target_compile_options(strix-f16-hilo-host-tests PRIVATE /fp:strict)
    else()
        target_compile_options(strix-f16-hilo-host-tests PRIVATE -ffp-contract=off -fno-fast-math)
    endif()
    add_test(NAME strix-f16-hilo-host-tests COMMAND strix-f16-hilo-host-tests)
    add_executable(strix-gdn-recurrent-lds-index-tests tests/gdn_recurrent_lds_index_tests.cpp)
    target_include_directories(strix-gdn-recurrent-lds-index-tests PRIVATE include)
    target_compile_features(strix-gdn-recurrent-lds-index-tests PRIVATE cxx_std_20)
    strix_target_warnings(strix-gdn-recurrent-lds-index-tests)
    add_test(NAME strix-gdn-recurrent-lds-index-tests COMMAND strix-gdn-recurrent-lds-index-tests)
    add_executable(strix-gdn-recurrence-rows-tests tests/gdn_recurrence_rows_tests.cpp)
    target_include_directories(strix-gdn-recurrence-rows-tests PRIVATE include)
    target_compile_features(strix-gdn-recurrence-rows-tests PRIVATE cxx_std_20)
    strix_target_warnings(strix-gdn-recurrence-rows-tests)
    add_test(NAME strix-gdn-recurrence-rows-tests COMMAND strix-gdn-recurrence-rows-tests)
    add_executable(strix-controller-block-plan-host-tests tests/core/controller_block_plan_host_test.cpp)
    target_include_directories(strix-controller-block-plan-host-tests PRIVATE include src)
    target_compile_features(strix-controller-block-plan-host-tests PRIVATE cxx_std_20)
    strix_target_warnings(strix-controller-block-plan-host-tests)
    add_test(NAME strix-controller-block-plan-host-tests COMMAND strix-controller-block-plan-host-tests)
    add_executable(strix-launch-overlap-tests tests/launch_overlap_tests.cpp)
    target_include_directories(strix-launch-overlap-tests PRIVATE include)
    target_compile_features(strix-launch-overlap-tests PRIVATE cxx_std_20)
    strix_target_warnings(strix-launch-overlap-tests)
    add_test(NAME strix-launch-overlap-tests COMMAND strix-launch-overlap-tests)
    strix_find_python_interpreter(QUIET)
    if(Python3_Interpreter_FOUND)
        add_test(NAME strix-hip-arch-target-host-tests COMMAND "${Python3_EXECUTABLE}"
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/hip_arch_target_host_tests.py" --compiler "${CMAKE_CXX_COMPILER}")
        set(controller_rms_host_inc "${CMAKE_CURRENT_BINARY_DIR}/controller_rms_launch_host.inc")
        add_custom_command(OUTPUT "${controller_rms_host_inc}"
            COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/tests/core/extract_controller_rms_launch.py"
                "${controller_rms_host_inc}"
            DEPENDS tests/core/extract_controller_rms_launch.py src/core/controller_rms_rows.hpp src/core/fma_bf16_rows.hpp
            VERBATIM)
        add_executable(strix-hip-controller-rms-launch-host-test tests/core/controller_rms_launch_host_test.cpp
            "${controller_rms_host_inc}")
        target_include_directories(strix-hip-controller-rms-launch-host-test PRIVATE
            tests/stubs/hip_archguard include "${CMAKE_CURRENT_BINARY_DIR}")
        target_compile_features(strix-hip-controller-rms-launch-host-test PRIVATE cxx_std_20)
        strix_target_warnings(strix-hip-controller-rms-launch-host-test)
        add_test(NAME strix-hip-controller-rms-launch-host-test COMMAND strix-hip-controller-rms-launch-host-test)
        add_subdirectory(tests/qwen_cuda_graph_host)
        add_test(NAME strix-hip-arch-caps-host-tests COMMAND "${Python3_EXECUTABLE}"
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/hip_arch_caps_host_tests.py" --compiler "${CMAKE_CXX_COMPILER}")
        # Bench kit receipts: request / prefill / decode windows and the shared rejection gates.
        add_test(NAME strix-bench-receipt-window-tests COMMAND "${Python3_EXECUTABLE}" -B -m unittest discover
            -s "${CMAKE_CURRENT_SOURCE_DIR}/scripts/bench/tests" -p test_request_window.py)
        add_test(NAME strix-served-turns-host-tests COMMAND "${Python3_EXECUTABLE}" -B -m unittest discover
            -s "${CMAKE_CURRENT_SOURCE_DIR}/scripts/bench/tests" -p test_serve_turns.py)
        set_tests_properties(strix-served-turns-host-tests PROPERTIES TIMEOUT 30)
        add_test(NAME strix-bench-host-preflight-tests COMMAND "${Python3_EXECUTABLE}" -B -m unittest discover
            -s "${CMAKE_CURRENT_SOURCE_DIR}/scripts/bench/tests" -p test_host_preflight.py)
    endif()
endif()
add_library(strix_xport INTERFACE)
target_include_directories(strix_xport INTERFACE "${CMAKE_CURRENT_SOURCE_DIR}/src" "${CMAKE_CURRENT_SOURCE_DIR}/include")
target_compile_features(strix_xport INTERFACE cxx_std_20)
target_sources(strix_xport INTERFACE
    src/xport/borrowed_transport.hpp include/strix/dist/transport.hpp
    src/xport/channel.hpp src/xport/row_fold.hpp src/xport/channel_communicator.hpp src/xport/channel_device.hpp src/xport/wire.hpp src/xport/small_progress.hpp
    src/xport/transport_backend.hpp src/xport/staging.hpp src/xport/stats.hpp src/xport/backend.hpp src/xport/communicator_backend.hpp
    src/xport/ds41_adapter.hpp src/xport/kvshard_channel.hpp src/xport/kvshard_channel_hip.hpp
    include/strix/dist/host_wait.hpp include/strix/dist/transport_caps.hpp)
if(BUILD_TESTING)
    add_executable(strix-ds41-prefill-structure-tests tests/ds41_prefill_structure_tests.cpp)
    target_link_libraries(strix-ds41-prefill-structure-tests PRIVATE strix_xport)
    strix_target_warnings(strix-ds41-prefill-structure-tests)
    if(MSVC)
        target_compile_options(strix-ds41-prefill-structure-tests PRIVATE /WX /fp:strict)
    else()
        target_compile_options(strix-ds41-prefill-structure-tests PRIVATE -Werror -Wshadow -Wsign-conversion -Wunused-function)
    endif()
    add_test(NAME strix-ds41-prefill-structure-tests COMMAND strix-ds41-prefill-structure-tests)
    set_tests_properties(strix-ds41-prefill-structure-tests PROPERTIES LABELS "cpu;xport;exactness")
    add_executable(strix-xport-borrowed-transport-tests tests/xport_borrowed_transport_tests.cpp)
    target_link_libraries(strix-xport-borrowed-transport-tests PRIVATE strix_xport)
    target_include_directories(strix-xport-borrowed-transport-tests PRIVATE include)
    strix_target_warnings(strix-xport-borrowed-transport-tests)
    if(MSVC)
        target_compile_options(strix-xport-borrowed-transport-tests PRIVATE /WX)
    else()
        target_compile_options(strix-xport-borrowed-transport-tests PRIVATE -Werror -Wshadow -Wsign-conversion -Wunused-function)
    endif()
    add_test(NAME strix-xport-borrowed-transport-tests COMMAND strix-xport-borrowed-transport-tests)
    set_tests_properties(strix-xport-borrowed-transport-tests PROPERTIES LABELS "cpu;xport;exactness")
    add_executable(strix-xport-small-progress-tests tests/xport_small_progress_tests.cpp)
    target_link_libraries(strix-xport-small-progress-tests PRIVATE strix_xport Threads::Threads)
    strix_target_warnings(strix-xport-small-progress-tests)
    if(MSVC)
        target_compile_options(strix-xport-small-progress-tests PRIVATE /WX /fp:strict)
    else()
        target_compile_options(strix-xport-small-progress-tests PRIVATE -Werror -Wshadow -Wsign-conversion -Wunused-function)
    endif()
    add_test(NAME strix-xport-small-progress-tests COMMAND strix-xport-small-progress-tests)
    set_tests_properties(strix-xport-small-progress-tests PROPERTIES LABELS "cpu;xport;exactness")
    add_executable(strix-xport-kvshard-channel-tests tests/xport_kvshard_channel_tests.cpp)
    target_link_libraries(strix-xport-kvshard-channel-tests PRIVATE strix_xport)
    strix_target_warnings(strix-xport-kvshard-channel-tests)
    if(MSVC)
        target_compile_options(strix-xport-kvshard-channel-tests PRIVATE /WX /fp:strict)
    endif()
    add_test(NAME strix-xport-kvshard-channel-tests COMMAND strix-xport-kvshard-channel-tests)
    set_tests_properties(strix-xport-kvshard-channel-tests PROPERTIES LABELS "cpu;xport;kvshard")
    add_executable(strix-xport-kvshard-oracle-tests tests/xport_kvshard_oracle_tests.cpp)
    add_executable(strix-glm-kvshard-layout-tests tests/glm_kvshard_layout_tests.cpp)
    target_link_libraries(strix-glm-kvshard-layout-tests PRIVATE strix_xport)
    target_compile_features(strix-glm-kvshard-layout-tests PRIVATE cxx_std_17)
    strix_target_warnings(strix-glm-kvshard-layout-tests)
    if(MSVC)
        target_compile_options(strix-glm-kvshard-layout-tests PRIVATE /WX /fp:strict)
    else()
        target_compile_options(strix-glm-kvshard-layout-tests PRIVATE -Werror -Wshadow -Wsign-conversion -Wunused-function -ffp-contract=off -fno-fast-math)
    endif()
    add_test(NAME strix-glm-kvshard-layout-tests COMMAND strix-glm-kvshard-layout-tests)
    set_tests_properties(strix-glm-kvshard-layout-tests PROPERTIES LABELS "cpu;glm;kvshard")
    add_executable(strix-glm-kda-gather-tests tests/glm_kda_gather_tests.cpp)
    target_include_directories(strix-glm-kda-gather-tests PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
    target_compile_features(strix-glm-kda-gather-tests PRIVATE cxx_std_20)
    strix_target_warnings(strix-glm-kda-gather-tests)
    if(MSVC)
        target_compile_options(strix-glm-kda-gather-tests PRIVATE /WX)
    else()
        target_compile_options(strix-glm-kda-gather-tests PRIVATE -Werror -Wshadow -Wsign-conversion)
    endif()
    add_test(NAME strix-glm-kda-gather-tests COMMAND strix-glm-kda-gather-tests)
    set_tests_properties(strix-glm-kda-gather-tests PROPERTIES LABELS "cpu;glm")
    add_executable(strix-glm-kvshard-anomaly-tests tests/glm_kvshard_anomaly_tests.cpp)
    target_link_libraries(strix-glm-kvshard-anomaly-tests PRIVATE strix_xport)
    strix_target_warnings(strix-glm-kvshard-anomaly-tests)
    if(MSVC)
        target_compile_options(strix-glm-kvshard-anomaly-tests PRIVATE /WX /fp:strict)
    else()
        target_compile_options(strix-glm-kvshard-anomaly-tests PRIVATE -Werror -Wshadow -Wsign-conversion -Wunused-function -ffp-contract=off -fno-fast-math)
    endif()
    add_test(NAME strix-glm-kvshard-anomaly-tests COMMAND strix-glm-kvshard-anomaly-tests)
    set_tests_properties(strix-glm-kvshard-anomaly-tests PROPERTIES LABELS "cpu;glm;kvshard;oracle")
    # Shared compressed group indexer contract (gated-ape policy; GLM pool bit identity on the host).
    add_library(strix_test_group_indexer OBJECT src/attn/group_indexer_ref.cpp)
    add_executable(strix-group-indexer-tests tests/group_indexer_tests.cpp $<TARGET_OBJECTS:strix_test_group_indexer>)
    # Shared group pool statements (HIP block core src/attn_core/group_pool.hpp): gated-ape lanes == oracle, GLM sites ==
    # the pre-lift statements, tie keys.
    add_executable(strix-group-pool-tests tests/group_pool_tests.cpp $<TARGET_OBJECTS:strix_test_group_indexer>)
    foreach(target strix_test_group_indexer strix-group-indexer-tests strix-group-pool-tests)
        target_include_directories(${target} PRIVATE include src)
        target_compile_features(${target} PRIVATE cxx_std_20)
        strix_target_warnings(${target})
        if(MSVC)
            target_compile_options(${target} PRIVATE /fp:strict)
        else()
            target_compile_options(${target} PRIVATE -ffp-contract=off -fno-fast-math)
        endif()
    endforeach()
    add_test(NAME strix-group-indexer-tests COMMAND strix-group-indexer-tests)
    set_tests_properties(strix-group-indexer-tests PROPERTIES LABELS "cpu;attn;oracle")
    add_test(NAME strix-group-pool-tests COMMAND strix-group-pool-tests)
    set_tests_properties(strix-group-pool-tests PROPERTIES LABELS "cpu;attn;oracle")
    # Shared Threshold select schedule (HIP body src/attn_core/select_threshold.hpp): both threshold schedules, the
    # two-level slice / merge form and the candidate-block pass == the top-k rule of select.hpp; frozen order key.
    add_executable(strix-select-threshold-tests tests/select_threshold_tests.cpp)
    target_include_directories(strix-select-threshold-tests PRIVATE ${CMAKE_SOURCE_DIR}/include ${CMAKE_SOURCE_DIR}/src)
    target_compile_features(strix-select-threshold-tests PRIVATE cxx_std_20)
    strix_target_warnings(strix-select-threshold-tests)
    add_test(NAME strix-select-threshold-tests COMMAND strix-select-threshold-tests)
    set_tests_properties(strix-select-threshold-tests PROPERTIES LABELS "cpu;attn;oracle")
    # Shared eager selected softmax (HIP body src/attn_core/eager_softmax.hpp): strided lane partials, LDS halving trees,
    # failure checks and rounded probabilities (host rule eager_softmax_rule.hpp).
    add_executable(strix-eager-softmax-tests tests/eager_softmax_tests.cpp)
    target_include_directories(strix-eager-softmax-tests PRIVATE ${CMAKE_SOURCE_DIR}/include ${CMAKE_SOURCE_DIR}/src)
    target_compile_features(strix-eager-softmax-tests PRIVATE cxx_std_20)
    strix_target_warnings(strix-eager-softmax-tests)
    add_test(NAME strix-eager-softmax-tests COMMAND strix-eager-softmax-tests)
    set_tests_properties(strix-eager-softmax-tests PROPERTIES LABELS "cpu;attn;oracle")
    # Shared eager selected score / value forms (HIP bodies src/attn_core/eager_selected.hpp): one product per lane +
    # LDS halving tree, ascending fused value chain, gated rounded epilogue (host rule eager_selected_rule.hpp).
    add_executable(strix-eager-selected-tests tests/eager_selected_tests.cpp)
    target_include_directories(strix-eager-selected-tests PRIVATE ${CMAKE_SOURCE_DIR}/include ${CMAKE_SOURCE_DIR}/src)
    target_compile_features(strix-eager-selected-tests PRIVATE cxx_std_20)
    strix_target_warnings(strix-eager-selected-tests)
    if(MSVC)
        target_compile_options(strix-eager-selected-tests PRIVATE /fp:strict)
    else()
        target_compile_options(strix-eager-selected-tests PRIVATE -ffp-contract=off -fno-fast-math)
    endif()
    add_test(NAME strix-eager-selected-tests COMMAND strix-eager-selected-tests)
    set_tests_properties(strix-eager-selected-tests PROPERTIES LABELS "cpu;attn;oracle")
    # Shared Radix3 select schedule (HIP body src/attn_core/select_radix3.hpp): three-pass radix, ordered compaction, zero fill
    # and the candidate-group form == the serial first-k-blocks rule; frozen zero-folding order key.
    add_executable(strix-select-radix3-tests tests/select_radix3_tests.cpp)
    target_include_directories(strix-select-radix3-tests PRIVATE ${CMAKE_SOURCE_DIR}/include ${CMAKE_SOURCE_DIR}/src)
    target_compile_features(strix-select-radix3-tests PRIVATE cxx_std_20)
    strix_target_warnings(strix-select-radix3-tests)
    if(MSVC)
        target_compile_options(strix-select-radix3-tests PRIVATE /fp:strict)
    else()
        target_compile_options(strix-select-radix3-tests PRIVATE -ffp-contract=off -fno-fast-math)
    endif()
    add_test(NAME strix-select-radix3-tests COMMAND strix-select-radix3-tests)
    set_tests_properties(strix-select-radix3-tests PROPERTIES LABELS "cpu;attn;oracle")
    # Shared MLA attention contract (DSA / SWA layers, GLM-5 NoPE): fp64 host oracle, absorbed == reference form.
    add_executable(strix-mla-contract-tests tests/mla_contract_tests.cpp src/attn/mla_ref.cpp)
    target_include_directories(strix-mla-contract-tests PRIVATE ${CMAKE_SOURCE_DIR}/include)
    target_compile_features(strix-mla-contract-tests PRIVATE cxx_std_20)
    strix_target_warnings(strix-mla-contract-tests)
    add_test(NAME strix-mla-contract-tests COMMAND strix-mla-contract-tests)
    set_tests_properties(strix-mla-contract-tests PROPERTIES LABELS "cpu;attn;oracle")
    # Shared EXACT materialised rows-selected latent attention (HIP body src/attn_core/selected_exact_mla.hpp): the lanes
    # o-bar counter tree == the 256-lane halving tree bit for bit; the lane-major probability layout is a bijection.
    add_executable(strix-selected-exact-mla-tests tests/selected_exact_mla_tests.cpp)
    target_include_directories(strix-selected-exact-mla-tests PRIVATE ${CMAKE_SOURCE_DIR}/include ${CMAKE_SOURCE_DIR}/src)
    target_compile_features(strix-selected-exact-mla-tests PRIVATE cxx_std_20)
    strix_target_warnings(strix-selected-exact-mla-tests)
    add_test(NAME strix-selected-exact-mla-tests COMMAND strix-selected-exact-mla-tests)
    set_tests_properties(strix-selected-exact-mla-tests PROPERTIES LABELS "cpu;attn;oracle")
    # Shared EXACT chunk-partial combine (HIP body src/attn_core/chunk_exact_combine.hpp): host rule == lane form ==
    # scalar form, bit for bit.
    add_executable(strix-chunk-exact-combine-tests tests/chunk_exact_combine_tests.cpp)
    target_include_directories(strix-chunk-exact-combine-tests PRIVATE ${CMAKE_SOURCE_DIR}/include ${CMAKE_SOURCE_DIR}/src)
    target_compile_features(strix-chunk-exact-combine-tests PRIVATE cxx_std_20)
    strix_target_warnings(strix-chunk-exact-combine-tests)
    if(MSVC)
        target_compile_options(strix-chunk-exact-combine-tests PRIVATE /fp:strict)
    else()
        target_compile_options(strix-chunk-exact-combine-tests PRIVATE -ffp-contract=off -fno-fast-math)
    endif()
    add_test(NAME strix-chunk-exact-combine-tests COMMAND strix-chunk-exact-combine-tests)
    set_tests_properties(strix-chunk-exact-combine-tests PROPERTIES LABELS "cpu;attn;oracle")
    # Split-KV window block attention (src/attn_core/split_kv_window_decode.hpp): segment
    # layout coverage and the partitioned host statement vs a direct softmax. hipcc -x hip adds the device cases.
    add_executable(strix-split-kv-window-decode-tests tests/split_kv_window_decode_tests.cpp)
    target_include_directories(strix-split-kv-window-decode-tests PRIVATE ${CMAKE_SOURCE_DIR}/include ${CMAKE_SOURCE_DIR}/src)
    target_compile_features(strix-split-kv-window-decode-tests PRIVATE cxx_std_20)
    strix_target_warnings(strix-split-kv-window-decode-tests)
    add_test(NAME strix-split-kv-window-decode-tests COMMAND strix-split-kv-window-decode-tests)
    set_tests_properties(strix-split-kv-window-decode-tests PROPERTIES LABELS "cpu;attn")
    # Staged selected-slot value chain (HIP body attention_value_draft_kernel): the block schedule's bits equal the
    # ascending fma chain for every count, depth and head group.
    add_executable(strix-staged-value-chain-tests tests/staged_value_chain_tests.cpp)
    target_include_directories(strix-staged-value-chain-tests PRIVATE ${CMAKE_SOURCE_DIR}/include)
    target_compile_features(strix-staged-value-chain-tests PRIVATE cxx_std_20)
    strix_target_warnings(strix-staged-value-chain-tests)
    if(MSVC)
        target_compile_options(strix-staged-value-chain-tests PRIVATE /fp:strict)
    else()
        target_compile_options(strix-staged-value-chain-tests PRIVATE -ffp-contract=off -fno-fast-math)
    endif()
    add_test(NAME strix-staged-value-chain-tests COMMAND strix-staged-value-chain-tests)
    set_tests_properties(strix-staged-value-chain-tests PROPERTIES LABELS "cpu;attn;oracle")
    # Shared attention cache-row contract (MLA latent rows, SWA ring, indexer token keys; GLM cache stores bind it).
    # Dense site geometry and selection thresholds derived from the model constants (host, equal to the previous literals).
    add_executable(strix-dense-site-policy-tests tests/dense_site_policy_tests.cpp)
    target_include_directories(strix-dense-site-policy-tests PRIVATE ${CMAKE_SOURCE_DIR}/include)
    target_compile_features(strix-dense-site-policy-tests PRIVATE cxx_std_20)
    strix_target_warnings(strix-dense-site-policy-tests)
    add_test(NAME strix-dense-site-policy-tests COMMAND strix-dense-site-policy-tests)
    set_tests_properties(strix-dense-site-policy-tests PROPERTIES LABELS "cpu;core")
    add_executable(strix-norm-rope-append-host-tests tests/norm_rope_append_host_tests.cpp)
    target_compile_features(strix-norm-rope-append-host-tests PRIVATE cxx_std_20)
    target_include_directories(strix-norm-rope-append-host-tests PRIVATE include)
    strix_apply_target_warnings(strix-norm-rope-append-host-tests)
    add_test(NAME strix-norm-rope-append-host-tests COMMAND strix-norm-rope-append-host-tests)
    set_tests_properties(strix-norm-rope-append-host-tests PROPERTIES LABELS "cpu;attn")

    add_executable(strix-cache-rows-tests tests/cache_rows_tests.cpp)
    target_include_directories(strix-cache-rows-tests PRIVATE ${CMAKE_SOURCE_DIR}/include)
    target_compile_features(strix-cache-rows-tests PRIVATE cxx_std_20)
    strix_target_warnings(strix-cache-rows-tests)
    add_test(NAME strix-cache-rows-tests COMMAND strix-cache-rows-tests)
    set_tests_properties(strix-cache-rows-tests PROPERTIES LABELS "cpu;attn")
    # Backend-neutral decode lane contract (launch blocks and their packed rows, distinct lane caches).
    add_executable(strix-prepared-lanes-tests tests/prepared_lanes_tests.cpp)
    target_include_directories(strix-prepared-lanes-tests PRIVATE ${CMAKE_SOURCE_DIR}/include)
    target_compile_features(strix-prepared-lanes-tests PRIVATE cxx_std_20)
    strix_target_warnings(strix-prepared-lanes-tests)
    add_test(NAME strix-prepared-lanes-tests COMMAND strix-prepared-lanes-tests)
    set_tests_properties(strix-prepared-lanes-tests PROPERTIES LABELS "cpu;attn")
    # Multi-request decode programs per width class: width rule, X3 cohort step block, lane resolution, policy.
    add_executable(strix-step-lanes-tests tests/step_lanes_tests.cpp)
    target_include_directories(strix-step-lanes-tests PRIVATE ${CMAKE_SOURCE_DIR}/include)
    target_compile_features(strix-step-lanes-tests PRIVATE cxx_std_20)
    strix_target_warnings(strix-step-lanes-tests)
    add_test(NAME strix-step-lanes-tests COMMAND strix-step-lanes-tests)
    set_tests_properties(strix-step-lanes-tests PROPERTIES LABELS "cpu;serve")
    # Per-kernel-family device timer (STRIX_STEP_FAMILY_TIMER): stamp arithmetic, window deltas, receipt line.
    add_executable(strix-step-family-timer-tests tests/step_family_timer_tests.cpp)
    target_include_directories(strix-step-family-timer-tests PRIVATE ${CMAKE_SOURCE_DIR}/include)
    target_compile_features(strix-step-family-timer-tests PRIVATE cxx_std_20)
    strix_target_warnings(strix-step-family-timer-tests)
    add_test(NAME strix-step-family-timer-tests COMMAND strix-step-family-timer-tests)
    set_tests_properties(strix-step-family-timer-tests PROPERTIES LABELS "cpu;serve")

    add_executable(strix-cohort-graph-policy-tests tests/cohort_graph_policy_tests.cpp)
    target_include_directories(strix-cohort-graph-policy-tests PRIVATE ${CMAKE_SOURCE_DIR}/include)
    target_compile_features(strix-cohort-graph-policy-tests PRIVATE cxx_std_20)
    strix_target_warnings(strix-cohort-graph-policy-tests)
    add_test(NAME strix-cohort-graph-policy-tests COMMAND "${CMAKE_COMMAND}"
        "-DSTRIX_COHORT_GRAPH_TEST=$<TARGET_FILE:strix-cohort-graph-policy-tests>"
        -P "${CMAKE_SOURCE_DIR}/tests/cohort_graph_policy_cases.cmake")
    set_tests_properties(strix-cohort-graph-policy-tests PROPERTIES LABELS "cpu;serve")
    # Shared KV shadow contract (strix/attn/cache_shadow.hpp: F16 / int8-g16 shadow of an FP32 master, tag check) vs the
    # scalar form of the engine mirror writers and reader conversions it replaces.
    # The scalar mirror writers use the _Float16 extension (GCC / Clang hosts only).
    if(NOT MSVC)
        add_executable(strix-cache-shadow-tests tests/cache_shadow_tests.cpp)
        target_include_directories(strix-cache-shadow-tests PRIVATE ${CMAKE_SOURCE_DIR}/include)
        target_compile_features(strix-cache-shadow-tests PRIVATE cxx_std_20)
        strix_target_warnings(strix-cache-shadow-tests)
        add_test(NAME strix-cache-shadow-tests COMMAND strix-cache-shadow-tests)
        set_tests_properties(strix-cache-shadow-tests PROPERTIES LABELS "cpu;attn")
    endif()
    # Domain of the 8-bit KV forms (kv-int8-tok-v1 steps strix/attn/kv_int8_token.hpp, int8-g16 shadow) on non-finite,
    # extreme-scale and 64K-accumulation inputs; finite kv-int8-tok-v1 rows == the v1 writer statements.
    add_executable(strix-attn-kv8-numeric-tests tests/attn_kv8_numeric_tests.cpp)
    target_include_directories(strix-attn-kv8-numeric-tests PRIVATE ${CMAKE_SOURCE_DIR}/include)
    target_compile_features(strix-attn-kv8-numeric-tests PRIVATE cxx_std_20)
    strix_target_warnings(strix-attn-kv8-numeric-tests)
    add_test(NAME strix-attn-kv8-numeric-tests COMMAND strix-attn-kv8-numeric-tests)
    set_tests_properties(strix-attn-kv8-numeric-tests PROPERTIES LABELS "cpu;attn")
    # Decode lanes of the prepared BF16 flash: per-lane split, workspace region and image rows (batch invariance).
    add_executable(strix-prepared-bf16-lanes-plan-tests tests/prepared_bf16_lanes_plan_tests.cpp)
    target_include_directories(strix-prepared-bf16-lanes-plan-tests PRIVATE ${CMAKE_SOURCE_DIR}/include ${CMAKE_SOURCE_DIR}/src)
    target_compile_features(strix-prepared-bf16-lanes-plan-tests PRIVATE cxx_std_20)
    strix_target_warnings(strix-prepared-bf16-lanes-plan-tests)
    add_test(NAME strix-prepared-bf16-lanes-plan-tests COMMAND strix-prepared-bf16-lanes-plan-tests)
    set_tests_properties(strix-prepared-bf16-lanes-plan-tests PROPERTIES LABELS "cpu;attn")
    # Batch decode split planner (STRIX_HIP_DECODE_SPLIT_FILL): planner values, OFF == incumbent partition, ON covers.
    add_executable(strix-decode-split-fill-tests tests/decode_split_fill_tests.cpp)
    target_include_directories(strix-decode-split-fill-tests PRIVATE ${CMAKE_SOURCE_DIR}/include ${CMAKE_SOURCE_DIR}/src)
    target_compile_features(strix-decode-split-fill-tests PRIVATE cxx_std_20)
    strix_target_warnings(strix-decode-split-fill-tests)
    add_test(NAME strix-decode-split-fill-tests COMMAND strix-decode-split-fill-tests)
    set_tests_properties(strix-decode-split-fill-tests PROPERTIES LABELS "cpu;attn")
    # TURBO plain decode attention: contiguous E4M3 ring pages, 8-bit KV decode vs BF16, step key splits.
    add_executable(strix-fp8-ring-decode-tests tests/fp8_ring_decode_tests.cpp)
    target_include_directories(strix-fp8-ring-decode-tests PRIVATE ${CMAKE_SOURCE_DIR}/include ${CMAKE_SOURCE_DIR}/src)
    target_compile_features(strix-fp8-ring-decode-tests PRIVATE cxx_std_20)
    strix_target_warnings(strix-fp8-ring-decode-tests)
    add_test(NAME strix-fp8-ring-decode-tests COMMAND strix-fp8-ring-decode-tests)
    set_tests_properties(strix-fp8-ring-decode-tests PROPERTIES LABELS "cpu;attn")
    # Qwen decode on the shared prepared BF16 core: route selection, admission, slot / page bindings, lever identities.
    add_executable(strix-qwen35-decode-attn-core-tests tests/qwen35_decode_attn_core_tests.cpp)
    target_include_directories(strix-qwen35-decode-attn-core-tests PRIVATE ${CMAKE_SOURCE_DIR}/include ${CMAKE_SOURCE_DIR}/src)
    target_compile_features(strix-qwen35-decode-attn-core-tests PRIVATE cxx_std_20)
    strix_target_warnings(strix-qwen35-decode-attn-core-tests)
    add_test(NAME strix-qwen35-decode-attn-core-tests COMMAND strix-qwen35-decode-attn-core-tests)
    set_tests_properties(strix-qwen35-decode-attn-core-tests PROPERTIES LABELS "cpu;attn;qwen")
    strix_find_python_interpreter(QUIET)
    if(Python3_Interpreter_FOUND)
        add_test(NAME strix-glm-dsa-policy-identity-tests
            COMMAND ${Python3_EXECUTABLE} -B ${CMAKE_SOURCE_DIR}/tests/glm_dsa_policy_identity_tests.py)
        set_tests_properties(strix-glm-dsa-policy-identity-tests PROPERTIES LABELS "cpu;glm;kvshard;identity")
        add_test(NAME strix-glm-trellis-identity-tests
            COMMAND ${Python3_EXECUTABLE} -B ${CMAKE_SOURCE_DIR}/tests/glm_trellis_identity_tests.py)
    endif()
    target_link_libraries(strix-xport-kvshard-oracle-tests PRIVATE strix_xport)
    target_compile_features(strix-xport-kvshard-oracle-tests PRIVATE cxx_std_17)
    strix_target_warnings(strix-xport-kvshard-oracle-tests)
    if(MSVC)
        target_compile_options(strix-xport-kvshard-oracle-tests PRIVATE /WX /fp:strict)
    else()
        target_compile_options(strix-xport-kvshard-oracle-tests PRIVATE -ffp-contract=off -fno-fast-math)
    endif()
    add_test(NAME strix-xport-kvshard-oracle-tests COMMAND strix-xport-kvshard-oracle-tests)
    set_tests_properties(strix-xport-kvshard-oracle-tests PROPERTIES LABELS "cpu;xport;oracle")
    add_executable(strix-xport-minimax-pfx-tests tests/xport_minimax_pfx_tests.cpp)
    target_link_libraries(strix-xport-minimax-pfx-tests PRIVATE strix_xport)
    strix_target_warnings(strix-xport-minimax-pfx-tests)
    if(MSVC)
        target_compile_options(strix-xport-minimax-pfx-tests PRIVATE /WX)
    endif()
    add_test(NAME strix-xport-minimax-pfx-tests COMMAND strix-xport-minimax-pfx-tests)
    set_tests_properties(strix-xport-minimax-pfx-tests PROPERTIES LABELS "cpu;xport;exactness")
    add_executable(strix-xport-ds41-raw-slots-tests tests/xport_ds41_raw_slots_tests.cpp)
    target_link_libraries(strix-xport-ds41-raw-slots-tests PRIVATE strix_xport)
    strix_target_warnings(strix-xport-ds41-raw-slots-tests)
    if(MSVC)
        target_compile_options(strix-xport-ds41-raw-slots-tests PRIVATE /WX)
    endif()
    add_test(NAME strix-xport-ds41-raw-slots-tests COMMAND strix-xport-ds41-raw-slots-tests)
    set_tests_properties(strix-xport-ds41-raw-slots-tests PROPERTIES LABELS "cpu;xport;exactness")
    add_executable(strix-xport-ds41-half-sum-tests tests/xport_ds41_half_sum_tests.cpp)
    target_link_libraries(strix-xport-ds41-half-sum-tests PRIVATE strix_xport)
    strix_target_warnings(strix-xport-ds41-half-sum-tests)
    add_test(NAME strix-xport-ds41-half-sum-tests COMMAND strix-xport-ds41-half-sum-tests)
    set_tests_properties(strix-xport-ds41-half-sum-tests PROPERTIES LABELS "cpu;xport;exactness")
    add_executable(strix-xport-ds41-adapter-tests tests/xport_ds41_adapter_tests.cpp)
    target_link_libraries(strix-xport-ds41-adapter-tests PRIVATE strix_xport)
    target_include_directories(strix-xport-ds41-adapter-tests PRIVATE include)
    strix_target_warnings(strix-xport-ds41-adapter-tests)
    add_test(NAME strix-xport-ds41-adapter-tests COMMAND strix-xport-ds41-adapter-tests)
    set_tests_properties(strix-xport-ds41-adapter-tests PROPERTIES LABELS "cpu;xport;exactness")
    add_executable(strix-xport-transport-backend-tests tests/xport_transport_backend_tests.cpp)
    target_link_libraries(strix-xport-transport-backend-tests PRIVATE strix_xport)
    strix_target_warnings(strix-xport-transport-backend-tests)
    add_test(NAME strix-xport-transport-backend-tests COMMAND strix-xport-transport-backend-tests)
    set_tests_properties(strix-xport-transport-backend-tests PROPERTIES LABELS "cpu;xport;exactness")
    add_executable(strix-xport-paired-wait-tests tests/xport_paired_wait_tests.cpp)
    target_include_directories(strix-xport-paired-wait-tests PRIVATE src include)
    target_compile_features(strix-xport-paired-wait-tests PRIVATE cxx_std_20)
    target_link_libraries(strix-xport-paired-wait-tests PRIVATE Threads::Threads)
    strix_target_warnings(strix-xport-paired-wait-tests)
    add_test(NAME strix-xport-paired-wait-tests COMMAND strix-xport-paired-wait-tests)
    set_tests_properties(strix-xport-paired-wait-tests PROPERTIES LABELS "cpu;xport" TIMEOUT 15)
    add_executable(strix-xport-staging-tests tests/xport_staging_tests.cpp)
    target_link_libraries(strix-xport-staging-tests PRIVATE strix_xport)
    strix_target_warnings(strix-xport-staging-tests)
    add_test(NAME strix-xport-staging-tests COMMAND strix-xport-staging-tests)
    set_tests_properties(strix-xport-staging-tests PROPERTIES LABELS "cpu;xport;exactness")
    add_executable(strix-xport-glm-wire-tests tests/xport_glm_wire_tests.cpp)
    target_link_libraries(strix-xport-glm-wire-tests PRIVATE strix_xport)
    strix_target_warnings(strix-xport-glm-wire-tests)
    add_test(NAME strix-xport-glm-wire-tests COMMAND strix-xport-glm-wire-tests)
    set_tests_properties(strix-xport-glm-wire-tests PROPERTIES LABELS "cpu;xport;exactness")
    add_executable(strix-xport-row-fold-tests tests/xport_row_fold_tests.cpp)
    target_link_libraries(strix-xport-row-fold-tests PRIVATE strix_xport)
    strix_target_warnings(strix-xport-row-fold-tests)
    add_test(NAME strix-xport-row-fold-tests COMMAND strix-xport-row-fold-tests)
    set_tests_properties(strix-xport-row-fold-tests PROPERTIES LABELS "cpu;xport;exactness")
    add_executable(strix-xport-minimax-wire-tests tests/xport_minimax_wire_tests.cpp)
    target_link_libraries(strix-xport-minimax-wire-tests PRIVATE strix_xport)
    strix_target_warnings(strix-xport-minimax-wire-tests)
    add_test(NAME strix-xport-minimax-wire-tests COMMAND strix-xport-minimax-wire-tests)
    set_tests_properties(strix-xport-minimax-wire-tests PROPERTIES LABELS "cpu;xport;exactness")
    add_executable(strix-xport-pair-exchange-adapter-tests tests/xport_pair_exchange_adapter_tests.cpp)
    target_link_libraries(strix-xport-pair-exchange-adapter-tests PRIVATE strix_xport)
    strix_target_warnings(strix-xport-pair-exchange-adapter-tests)
    add_test(NAME strix-xport-pair-exchange-adapter-tests COMMAND strix-xport-pair-exchange-adapter-tests)
    set_tests_properties(strix-xport-pair-exchange-adapter-tests PROPERTIES LABELS "cpu;xport;exactness")
    include(cmake/StrixMoePairGather.cmake)
    add_executable(strix-moe-grouped-prefill-host-tests tests/moe_grouped_prefill_host_tests.cpp)
    target_include_directories(strix-moe-grouped-prefill-host-tests PRIVATE src include)
    target_compile_features(strix-moe-grouped-prefill-host-tests PRIVATE cxx_std_20)
    strix_target_warnings(strix-moe-grouped-prefill-host-tests)
    add_test(NAME strix-moe-grouped-prefill-host-tests COMMAND strix-moe-grouped-prefill-host-tests)
    set_tests_properties(strix-moe-grouped-prefill-host-tests PROPERTIES LABELS "cpu;moe;exactness")
    add_executable(strix-moe-pipe-input-stage-tests tests/moe_pipe_input_stage_tests.cpp)
    target_include_directories(strix-moe-pipe-input-stage-tests PRIVATE src)
    target_compile_features(strix-moe-pipe-input-stage-tests PRIVATE cxx_std_20)
    strix_target_warnings(strix-moe-pipe-input-stage-tests)
    add_test(NAME strix-moe-pipe-input-stage-tests COMMAND strix-moe-pipe-input-stage-tests)
    set_tests_properties(strix-moe-pipe-input-stage-tests PROPERTIES LABELS "cpu;moe;exactness")
    add_executable(strix-core-exl3-rows-plan-tests tests/core/exl3_rows_plan_test.cpp)
    target_include_directories(strix-core-exl3-rows-plan-tests PRIVATE src)
    target_compile_features(strix-core-exl3-rows-plan-tests PRIVATE cxx_std_20)
    strix_target_warnings(strix-core-exl3-rows-plan-tests)
    add_test(NAME strix-core-exl3-rows-plan-tests COMMAND strix-core-exl3-rows-plan-tests)
    set_tests_properties(strix-core-exl3-rows-plan-tests PROPERTIES LABELS "cpu;core;exactness")
    # EXL3 dense reader: the source side of the trellis -> Strix pack transcoder (docs/engine/trellis-transcode.md).
    add_executable(strix-weight-exl3-dense-tests tests/weight/exl3_dense_test.cpp)
    target_include_directories(strix-weight-exl3-dense-tests PRIVATE include src)
    target_compile_features(strix-weight-exl3-dense-tests PRIVATE cxx_std_20)
    strix_target_warnings(strix-weight-exl3-dense-tests)
    add_test(NAME strix-weight-exl3-dense-tests COMMAND strix-weight-exl3-dense-tests)
    set_tests_properties(strix-weight-exl3-dense-tests PROPERTIES LABELS "cpu;weight")
    add_executable(strix-weight-exl3-pack-tests tests/weight_exl3_pack_tests.cpp)
    target_link_libraries(strix-weight-exl3-pack-tests PRIVATE strix-weight)
    target_include_directories(strix-weight-exl3-pack-tests PRIVATE include src)
    target_compile_features(strix-weight-exl3-pack-tests PRIVATE cxx_std_20)
    strix_target_warnings(strix-weight-exl3-pack-tests)
    if(MSVC)
        target_compile_options(strix-weight-exl3-pack-tests PRIVATE /fp:strict)
    else()
        target_compile_options(strix-weight-exl3-pack-tests PRIVATE -ffp-contract=off)
    endif()
    add_test(NAME strix-weight-exl3-pack-tests COMMAND strix-weight-exl3-pack-tests)
    set_tests_properties(strix-weight-exl3-pack-tests PROPERTIES LABELS "cpu;weight")
    add_executable(strix-numeric-partition-host-tests tests/moe_core/numeric_partition_host_tests.cpp)
    target_include_directories(strix-numeric-partition-host-tests PRIVATE src)
    target_compile_features(strix-numeric-partition-host-tests PRIVATE cxx_std_20)
    strix_target_warnings(strix-numeric-partition-host-tests)
    add_test(NAME strix-numeric-partition-host-tests COMMAND strix-numeric-partition-host-tests)
    set_tests_properties(strix-numeric-partition-host-tests PROPERTIES LABELS "cpu;moe;exactness")
    add_executable(strix-microscaled-tile-host-tests tests/moe_core/microscaled_tile_host_tests.cpp)
    target_include_directories(strix-microscaled-tile-host-tests PRIVATE src)
    target_link_libraries(strix-microscaled-tile-host-tests PRIVATE strix_core)
    strix_target_warnings(strix-microscaled-tile-host-tests)
    add_test(NAME strix-microscaled-tile-host-tests COMMAND strix-microscaled-tile-host-tests)
    set_tests_properties(strix-microscaled-tile-host-tests PROPERTIES LABELS "cpu;moe;exactness")
    add_executable(strix-exl3-rot-codes-residency-host-tests tests/moe_core/exl3_rot_codes_residency_host_tests.cpp)
    target_include_directories(strix-exl3-rot-codes-residency-host-tests PRIVATE include src)
    target_compile_features(strix-exl3-rot-codes-residency-host-tests PRIVATE cxx_std_20)
    strix_target_warnings(strix-exl3-rot-codes-residency-host-tests)
    add_test(NAME strix-exl3-rot-codes-residency-host-tests COMMAND strix-exl3-rot-codes-residency-host-tests)
    set_tests_properties(strix-exl3-rot-codes-residency-host-tests PROPERTIES LABELS "cpu;moe;exactness")
    # exl3_rot_kernel<Build> step search (rot::candidate_error per (lane, round) + rot::pick_step) == rot::weight_step.
    add_executable(strix-exl3-rot-step-search-host-tests tests/moe_core/exl3_rot_step_search_host_tests.cpp)
    target_include_directories(strix-exl3-rot-step-search-host-tests PRIVATE include src)
    target_compile_features(strix-exl3-rot-step-search-host-tests PRIVATE cxx_std_20)
    strix_target_warnings(strix-exl3-rot-step-search-host-tests)
    if(NOT MSVC)
        target_compile_options(strix-exl3-rot-step-search-host-tests PRIVATE -ffp-contract=off -fno-fast-math)
    endif()
    add_test(NAME strix-exl3-rot-step-search-host-tests COMMAND strix-exl3-rot-step-search-host-tests)
    set_tests_properties(strix-exl3-rot-step-search-host-tests PROPERTIES LABELS "cpu;moe;exactness")
    # exl3_rot_kernel pass 1 run form (Fragment reader, 16 states per run) == the element decoder, states / tile / codes bitwise.
    add_executable(strix-exl3-rot-run-decoder-host-tests tests/moe_core/exl3_rot_run_decoder_host_tests.cpp)
    target_include_directories(strix-exl3-rot-run-decoder-host-tests PRIVATE include src)
    target_compile_features(strix-exl3-rot-run-decoder-host-tests PRIVATE cxx_std_20)
    target_compile_definitions(strix-exl3-rot-run-decoder-host-tests PRIVATE STRIX_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}")
    strix_target_warnings(strix-exl3-rot-run-decoder-host-tests)
    add_test(NAME strix-exl3-rot-run-decoder-host-tests COMMAND strix-exl3-rot-run-decoder-host-tests)
    set_tests_properties(strix-exl3-rot-run-decoder-host-tests PROPERTIES LABELS "cpu;moe;exactness")
    add_executable(strix-grouped-row-image-host-tests tests/moe_core/grouped_row_image_host_tests.cpp)
    target_include_directories(strix-grouped-row-image-host-tests PRIVATE src)
    target_link_libraries(strix-grouped-row-image-host-tests PRIVATE strix_core)
    strix_target_warnings(strix-grouped-row-image-host-tests)
    add_test(NAME strix-grouped-row-image-host-tests COMMAND strix-grouped-row-image-host-tests)
    set_tests_properties(strix-grouped-row-image-host-tests PROPERTIES LABELS "cpu;moe;exactness")
    add_executable(strix-grouped-tall-plan-test tests/moe_core/grouped_tall_plan_test.cpp)
    target_include_directories(strix-grouped-tall-plan-test PRIVATE src)
    target_link_libraries(strix-grouped-tall-plan-test PRIVATE strix_core)
    strix_target_warnings(strix-grouped-tall-plan-test)
    add_test(NAME strix-grouped-tall-plan-test COMMAND strix-grouped-tall-plan-test)
    set_tests_properties(strix-grouped-tall-plan-test PROPERTIES LABELS "cpu;moe;exactness")
    add_executable(strix-short-persistent-plan-test tests/moe_core/short_persistent_plan_test.cpp)
    target_include_directories(strix-short-persistent-plan-test PRIVATE src)
    target_compile_features(strix-short-persistent-plan-test PRIVATE cxx_std_20)
    strix_target_warnings(strix-short-persistent-plan-test)
    add_test(NAME strix-short-persistent-plan-test COMMAND strix-short-persistent-plan-test)
    set_tests_properties(strix-short-persistent-plan-test PROPERTIES LABELS "cpu;moe;exactness")
    add_executable(strix-pretile-prompt-rule-test tests/moe_core/pretile_prompt_rule_test.cpp)
    target_include_directories(strix-pretile-prompt-rule-test PRIVATE src)
    target_link_libraries(strix-pretile-prompt-rule-test PRIVATE strix_core)
    strix_target_warnings(strix-pretile-prompt-rule-test)
    add_test(NAME strix-pretile-prompt-rule-test COMMAND strix-pretile-prompt-rule-test)
    set_tests_properties(strix-pretile-prompt-rule-test PROPERTIES LABELS "cpu;moe;exactness")
    add_executable(strix-hip-prefill-wide-tile-test tests/moe_core/hip_prefill_wide_tile_test.cpp)
    target_include_directories(strix-hip-prefill-wide-tile-test PRIVATE src)
    target_link_libraries(strix-hip-prefill-wide-tile-test PRIVATE strix_core)
    strix_target_warnings(strix-hip-prefill-wide-tile-test)
    add_test(NAME strix-hip-prefill-wide-tile-test COMMAND strix-hip-prefill-wide-tile-test)
    set_tests_properties(strix-hip-prefill-wide-tile-test PROPERTIES LABELS "cpu;moe")
    add_executable(strix-microscaled-shift-decode-test tests/weight/microscaled_shift_decode_test.cpp)
    target_link_libraries(strix-microscaled-shift-decode-test PRIVATE strix_core)
    strix_target_warnings(strix-microscaled-shift-decode-test)
    add_test(NAME strix-microscaled-shift-decode-test COMMAND strix-microscaled-shift-decode-test)
    set_tests_properties(strix-microscaled-shift-decode-test PROPERTIES LABELS "cpu;moe;exactness")
    add_executable(strix-expert-tile-plan-host-test tests/moe_core/expert_tile_plan_host_test.cpp)
    target_include_directories(strix-expert-tile-plan-host-test PRIVATE src)
    target_link_libraries(strix-expert-tile-plan-host-test PRIVATE strix_core)
    strix_target_warnings(strix-expert-tile-plan-host-test)
    add_test(NAME strix-expert-tile-plan-host-test COMMAND strix-expert-tile-plan-host-test)
    set_tests_properties(strix-expert-tile-plan-host-test PROPERTIES LABELS "cpu;moe")
    add_executable(strix-grouped-mxfp8-gate-quantize-host-test tests/moe_core/grouped_mxfp8_gate_quantize_host_test.cpp)
    target_include_directories(strix-grouped-mxfp8-gate-quantize-host-test PRIVATE src)
    target_link_libraries(strix-grouped-mxfp8-gate-quantize-host-test PRIVATE strix_core)
    strix_target_warnings(strix-grouped-mxfp8-gate-quantize-host-test)
    add_test(NAME strix-grouped-mxfp8-gate-quantize-host-test COMMAND strix-grouped-mxfp8-gate-quantize-host-test)
    set_tests_properties(strix-grouped-mxfp8-gate-quantize-host-test PROPERTIES LABELS "cpu;moe;exactness")
    add_executable(strix-expert-gemm-select-host-test tests/moe_core/expert_gemm_select_host_test.cpp)
    target_include_directories(strix-expert-gemm-select-host-test PRIVATE src)
    target_link_libraries(strix-expert-gemm-select-host-test PRIVATE strix_core)
    strix_target_warnings(strix-expert-gemm-select-host-test)
    add_test(NAME strix-expert-gemm-select-host-test COMMAND strix-expert-gemm-select-host-test)
    set_tests_properties(strix-expert-gemm-select-host-test PROPERTIES LABELS "cpu;moe")
    # Integer W4A4 g64 grouped expert class: host arithmetic vs independent references, h32 product / outlier properties,
    # image layout, manifest admission, selection rows and pair identity.
    add_executable(strix-grouped-iu4-g64-host-test tests/moe_core/grouped_iu4_g64_host_test.cpp)
    target_include_directories(strix-grouped-iu4-g64-host-test PRIVATE src)
    target_link_libraries(strix-grouped-iu4-g64-host-test PRIVATE strix_core)
    if(MSVC)
        target_compile_options(strix-grouped-iu4-g64-host-test PRIVATE /fp:strict)
    else()
        target_compile_options(strix-grouped-iu4-g64-host-test PRIVATE -ffp-contract=off)
    endif()
    strix_target_warnings(strix-grouped-iu4-g64-host-test)
    add_test(NAME strix-grouped-iu4-g64-host-test COMMAND strix-grouped-iu4-g64-host-test)
    set_tests_properties(strix-grouped-iu4-g64-host-test PROPERTIES LABELS "cpu;moe")
    # H32 IQ4_NL host encoder and the load-time image of a stored expert matrix: converter bytes, error bound, row repack.
    add_executable(strix-h32-encode-host-test tests/moe_core/h32_encode_host_test.cpp)
    target_link_libraries(strix-h32-encode-host-test PRIVATE strix_core)
    target_compile_options(strix-h32-encode-host-test PRIVATE $<IF:$<CXX_COMPILER_ID:MSVC>,/fp:strict,-ffp-contract=off>)
    strix_target_warnings(strix-h32-encode-host-test)
    add_test(NAME strix-h32-encode-host-test COMMAND strix-h32-encode-host-test)
    set_tests_properties(strix-h32-encode-host-test PROPERTIES LABELS "cpu;moe")
    # SwiGLU h epilogue rules (moe_core/swiglu_h_tiles.hpp): LDS max |h| table = per-group atomicMax word; FP16 h rescale.
    add_executable(strix-swiglu-h-tiles-host-test tests/moe_core/swiglu_h_tiles_host_test.cpp)
    target_include_directories(strix-swiglu-h-tiles-host-test PRIVATE src)
    target_compile_features(strix-swiglu-h-tiles-host-test PRIVATE cxx_std_20)
    target_compile_options(strix-swiglu-h-tiles-host-test PRIVATE -ffp-contract=off)
    strix_target_warnings(strix-swiglu-h-tiles-host-test)
    add_test(NAME strix-swiglu-h-tiles-host-test COMMAND strix-swiglu-h-tiles-host-test)
    set_tests_properties(strix-swiglu-h-tiles-host-test PROPERTIES LABELS "cpu;moe")
    add_executable(strix-router-wmma-tiles-host-test tests/moe_core/router_wmma_tiles_host_test.cpp)
    target_include_directories(strix-router-wmma-tiles-host-test PRIVATE src include)
    target_compile_features(strix-router-wmma-tiles-host-test PRIVATE cxx_std_20)
    target_compile_options(strix-router-wmma-tiles-host-test PRIVATE -ffp-contract=off)
    strix_target_warnings(strix-router-wmma-tiles-host-test)
    add_test(NAME strix-router-wmma-tiles-host-test COMMAND strix-router-wmma-tiles-host-test)
    set_tests_properties(strix-router-wmma-tiles-host-test PROPERTIES LABELS "cpu;moe")
    add_executable(strix-router-f16-wmma-host-test tests/moe_core/router_f16_wmma_host_test.cpp)
    target_include_directories(strix-router-f16-wmma-host-test PRIVATE src include)
    target_compile_features(strix-router-f16-wmma-host-test PRIVATE cxx_std_20)
    target_compile_options(strix-router-f16-wmma-host-test PRIVATE -ffp-contract=off)
    strix_target_warnings(strix-router-f16-wmma-host-test)
    add_test(NAME strix-router-f16-wmma-host-test COMMAND strix-router-f16-wmma-host-test)
    set_tests_properties(strix-router-f16-wmma-host-test PROPERTIES LABELS "cpu;moe")
    add_executable(strix-hip-expert-tile-plan-host-test tests/moe_core/hip_expert_tile_plan_host_test.cpp)
    target_include_directories(strix-hip-expert-tile-plan-host-test PRIVATE src)
    target_link_libraries(strix-hip-expert-tile-plan-host-test PRIVATE strix_core)
    strix_target_warnings(strix-hip-expert-tile-plan-host-test)
    add_test(NAME strix-hip-expert-tile-plan-host-test COMMAND strix-hip-expert-tile-plan-host-test)
    set_tests_properties(strix-hip-expert-tile-plan-host-test PROPERTIES LABELS "cpu;moe")
    add_executable(strix-grouped-w4a4-host-test tests/moe_core/grouped_w4a4_host_test.cpp)
    target_include_directories(strix-grouped-w4a4-host-test PRIVATE src)
    target_link_libraries(strix-grouped-w4a4-host-test PRIVATE strix_core)
    strix_target_warnings(strix-grouped-w4a4-host-test)
    if(MSVC)  # C4756: the row-scale checks fold deliberately overflowing caps
        target_compile_options(strix-grouped-w4a4-host-test PRIVATE /wd4756)
    endif()
    add_test(NAME strix-grouped-w4a4-host-test COMMAND strix-grouped-w4a4-host-test)
    # Pins the incumbent cut: the plan-tile default (STRIX_MOE_CUDA_PLAN_TILE=1) re-cuts the plan with the same bits.
    set_tests_properties(strix-grouped-w4a4-host-test PROPERTIES LABELS "cpu;moe" ENVIRONMENT "STRIX_MOE_CUDA_PLAN_TILE=0")
    add_executable(strix-nvfp4-act-rule-test tests/moe_core/nvfp4_act_rule_test.cpp)
    target_include_directories(strix-nvfp4-act-rule-test PRIVATE src)
    target_link_libraries(strix-nvfp4-act-rule-test PRIVATE strix_core)
    strix_target_warnings(strix-nvfp4-act-rule-test)
    add_test(NAME strix-nvfp4-act-rule-test COMMAND strix-nvfp4-act-rule-test)
    set_tests_properties(strix-nvfp4-act-rule-test PROPERTIES LABELS "cpu;moe")
    add_executable(strix-microscaled-r1-columns-test tests/moe_core/microscaled_r1_columns_test.cpp)
    target_include_directories(strix-microscaled-r1-columns-test PRIVATE src)
    target_link_libraries(strix-microscaled-r1-columns-test PRIVATE strix_core)
    strix_target_warnings(strix-microscaled-r1-columns-test)
    add_test(NAME strix-microscaled-r1-columns-test COMMAND strix-microscaled-r1-columns-test)
    set_tests_properties(strix-microscaled-r1-columns-test PROPERTIES LABELS "cpu;moe;exactness")
    add_executable(strix-moe-class-tree-host-test tests/moe_core/class_tree_host_test.cpp)
    target_include_directories(strix-moe-class-tree-host-test PRIVATE src)
    target_compile_features(strix-moe-class-tree-host-test PRIVATE cxx_std_20)
    strix_target_warnings(strix-moe-class-tree-host-test)
    if(MSVC)
        target_compile_options(strix-moe-class-tree-host-test PRIVATE /fp:strict)
    else()
        target_compile_options(strix-moe-class-tree-host-test PRIVATE -ffp-contract=off -fno-fast-math)
    endif()
    add_test(NAME strix-moe-class-tree-host-test COMMAND strix-moe-class-tree-host-test)
    set_tests_properties(strix-moe-class-tree-host-test PROPERTIES LABELS "cpu;moe;exactness")
    add_executable(strix-moe-launch-bounds-test tests/moe_core/launch_bounds_test.cpp)
    target_include_directories(strix-moe-launch-bounds-test PRIVATE src include)
    target_compile_features(strix-moe-launch-bounds-test PRIVATE cxx_std_20)
    strix_target_warnings(strix-moe-launch-bounds-test)
    add_test(NAME strix-moe-launch-bounds-test COMMAND strix-moe-launch-bounds-test)
    set_tests_properties(strix-moe-launch-bounds-test PROPERTIES LABELS "cpu;moe;exactness")
    add_executable(strix-moe-decode-down-frame-test tests/moe_core/decode_down_frame_test.cpp)
    target_include_directories(strix-moe-decode-down-frame-test PRIVATE src)
    target_compile_features(strix-moe-decode-down-frame-test PRIVATE cxx_std_20)
    strix_target_warnings(strix-moe-decode-down-frame-test)
    if(MSVC)
        target_compile_options(strix-moe-decode-down-frame-test PRIVATE /fp:strict)
    else()
        target_compile_options(strix-moe-decode-down-frame-test PRIVATE -ffp-contract=off -fno-fast-math)
    endif()
    add_test(NAME strix-moe-decode-down-frame-test COMMAND strix-moe-decode-down-frame-test)
    set_tests_properties(strix-moe-decode-down-frame-test PROPERTIES LABELS "cpu;moe;exactness")
    add_executable(strix-microscaled-r1-rows-chunk-test tests/moe_core/microscaled_r1_rows_chunk_test.cpp)
    target_include_directories(strix-microscaled-r1-rows-chunk-test PRIVATE src)
    target_link_libraries(strix-microscaled-r1-rows-chunk-test PRIVATE strix_core strix_device)
    strix_target_warnings(strix-microscaled-r1-rows-chunk-test)
    add_test(NAME strix-microscaled-r1-rows-chunk-test COMMAND strix-microscaled-r1-rows-chunk-test)
    set_tests_properties(strix-microscaled-r1-rows-chunk-test PROPERTIES LABELS "cpu;moe;exactness")
    add_executable(strix-microscaled-r1-verify-union-test tests/moe_core/microscaled_r1_verify_union_test.cpp)
    target_include_directories(strix-microscaled-r1-verify-union-test PRIVATE include src)
    target_compile_features(strix-microscaled-r1-verify-union-test PRIVATE cxx_std_20)
    strix_target_warnings(strix-microscaled-r1-verify-union-test)
    if(MSVC)
        target_compile_options(strix-microscaled-r1-verify-union-test PRIVATE /fp:strict)
    else()
        target_compile_options(strix-microscaled-r1-verify-union-test PRIVATE -ffp-contract=off -fno-fast-math)
    endif()
    add_test(NAME strix-microscaled-r1-verify-union-test COMMAND strix-microscaled-r1-verify-union-test)
    set_tests_properties(strix-microscaled-r1-verify-union-test PROPERTIES LABELS "cpu;moe;exactness")
    if(Python3_Interpreter_FOUND)
        add_test(NAME strix-microscaled-r1-bench-status-test
            COMMAND ${Python3_EXECUTABLE} -B ${CMAKE_CURRENT_SOURCE_DIR}/tests/moe_core/microscaled_r1_bench_status_test.py)
        set_tests_properties(strix-microscaled-r1-bench-status-test PROPERTIES LABELS "cpu;moe")
    endif()
    add_executable(strix-dense-linear-group-test tests/core/dense_linear_group_test.cpp)
    target_include_directories(strix-dense-linear-group-test PRIVATE src include)
    target_compile_features(strix-dense-linear-group-test PRIVATE cxx_std_20)
    strix_target_warnings(strix-dense-linear-group-test)
    add_test(NAME strix-dense-linear-group-test COMMAND strix-dense-linear-group-test)
    set_tests_properties(strix-dense-linear-group-test PROPERTIES LABELS "cpu;exactness")
    # Byte-range overlap of launch operands (reads vs writes of one launch).
    add_executable(strix-byte-range-test tests/core/byte_range_test.cpp)
    target_compile_features(strix-byte-range-test PRIVATE cxx_std_17)
    target_include_directories(strix-byte-range-test PRIVATE src)
    target_compile_features(strix-byte-range-test PRIVATE cxx_std_20)
    strix_target_warnings(strix-byte-range-test)
    add_test(NAME strix-byte-range-test COMMAND strix-byte-range-test)
    set_tests_properties(strix-byte-range-test PROPERTIES LABELS "cpu")
    # EXACT screened LM head: plane builder and the error bound (candidate set contains the true argmax and every tie).
    add_executable(strix-screened-head-tests tests/screened_head_tests.cpp)
    target_include_directories(strix-screened-head-tests PRIVATE src include)
    target_link_libraries(strix-screened-head-tests PRIVATE strix_token_sampling)
    target_compile_features(strix-screened-head-tests PRIVATE cxx_std_20)
    strix_target_warnings(strix-screened-head-tests)
    add_test(NAME strix-screened-head-tests COMMAND strix-screened-head-tests)
    set_tests_properties(strix-screened-head-tests PROPERTIES LABELS "cpu;exactness" TIMEOUT 600)
    add_executable(strix-tiered-head-tests tests/tiered_head_tests.cpp)
    target_include_directories(strix-tiered-head-tests PRIVATE src)
    target_link_libraries(strix-tiered-head-tests PRIVATE strix_tiered_head_plan)
    strix_target_warnings(strix-tiered-head-tests)
    add_test(NAME strix-tiered-head-tests COMMAND strix-tiered-head-tests)
    set_tests_properties(strix-tiered-head-tests PROPERTIES LABELS "cpu;exactness" TIMEOUT 600)
    foreach(mode IN ITEMS off on master-off)
        if(mode STREQUAL "on")
            set(expect --expect-enabled)
        else()
            set(expect --expect-disabled)
        endif()
        add_test(NAME strix-tiered-head-${mode} COMMAND strix-tiered-head-tests ${expect})
        set_tests_properties(strix-tiered-head-${mode} PROPERTIES LABELS "cpu;exactness")
    endforeach()
    set_tests_properties(strix-tiered-head-off PROPERTIES ENVIRONMENT "STRIX_TIERED_HEAD=0;STRIX_SCREENED_HEAD=1")
    set_tests_properties(strix-tiered-head-on PROPERTIES ENVIRONMENT "STRIX_TIERED_HEAD=1;STRIX_SCREENED_HEAD=1")
    set_tests_properties(strix-tiered-head-master-off PROPERTIES ENVIRONMENT "STRIX_TIERED_HEAD=1;STRIX_SCREENED_HEAD=0")
    # Q8_0 identity-transform screened head: the screened argmax equals the full Q8_0 argmax.
    add_executable(strix-screened-head-q8-identity-tests tests/screened_head_q8_identity_tests.cpp)
    target_include_directories(strix-screened-head-q8-identity-tests PRIVATE src include)
    target_compile_features(strix-screened-head-q8-identity-tests PRIVATE cxx_std_20)
    strix_target_warnings(strix-screened-head-q8-identity-tests)
    add_test(NAME strix-screened-head-q8-identity-tests COMMAND strix-screened-head-q8-identity-tests)
    set_tests_properties(strix-screened-head-q8-identity-tests PROPERTIES LABELS "cpu;exactness" TIMEOUT 600)
    # Exact top-k through approximate scores (src/core/exact_boundary_rescore.hpp): the band contract against a brute
    # force, the screened head with a coded (A8) activation and sparse block selection through a chained scorer.
    add_executable(strix-exact-boundary-rescore-tests tests/exact_boundary_rescore_tests.cpp)
    target_include_directories(strix-exact-boundary-rescore-tests PRIVATE src include)
    target_compile_features(strix-exact-boundary-rescore-tests PRIVATE cxx_std_20)
    strix_target_warnings(strix-exact-boundary-rescore-tests)
    add_test(NAME strix-exact-boundary-rescore-tests COMMAND strix-exact-boundary-rescore-tests)
    set_tests_properties(strix-exact-boundary-rescore-tests PROPERTIES LABELS "cpu;exactness" TIMEOUT 600)
    # Proposal-only drafter admission (strix/profile/proposal_only_admission.hpp): the class table, the resolver and
    # a host oracle of the three invariants through the shared token decision rules.
    add_executable(strix-proposal-only-admission-tests tests/proposal_only_admission_tests.cpp)
    target_include_directories(strix-proposal-only-admission-tests PRIVATE include)
    target_link_libraries(strix-proposal-only-admission-tests PRIVATE strix_token_sampling)
    target_compile_features(strix-proposal-only-admission-tests PRIVATE cxx_std_20)
    strix_target_warnings(strix-proposal-only-admission-tests)
    add_test(NAME strix-proposal-only-admission-tests COMMAND strix-proposal-only-admission-tests)
    set_tests_properties(strix-proposal-only-admission-tests PROPERTIES LABELS "cpu;profile" TIMEOUT 300)
    # Launch contract of one screened-head enqueue (INT8 packed and BF16 heads at K 2304, lane limits, named faults).
    add_executable(strix-screened-head-launch-plan-tests tests/screened_head_launch_plan_tests.cpp)
    target_include_directories(strix-screened-head-launch-plan-tests PRIVATE src include)
    target_compile_features(strix-screened-head-launch-plan-tests PRIVATE cxx_std_20)
    strix_target_warnings(strix-screened-head-launch-plan-tests)
    add_test(NAME strix-screened-head-launch-plan-tests COMMAND strix-screened-head-launch-plan-tests)
    set_tests_properties(strix-screened-head-launch-plan-tests PROPERTIES LABELS "cpu")
    add_executable(strix-minimax-fast-i4-schedule-tests tests/minimax_fast_i4_schedule_tests.cpp)
    target_include_directories(strix-minimax-fast-i4-schedule-tests PRIVATE include src)
    target_compile_features(strix-minimax-fast-i4-schedule-tests PRIVATE cxx_std_20)
    strix_target_warnings(strix-minimax-fast-i4-schedule-tests)
    add_test(NAME strix-minimax-fast-i4-schedule-tests COMMAND strix-minimax-fast-i4-schedule-tests)
    set_tests_properties(strix-minimax-fast-i4-schedule-tests PROPERTIES LABELS "cpu;minimax;fast-i4")
    add_executable(strix-env-flags-tests tests/env_flags_tests.cpp)
    target_include_directories(strix-env-flags-tests PRIVATE include)
    target_compile_features(strix-env-flags-tests PRIVATE cxx_std_17)
    if(MSVC)
        target_compile_definitions(strix-env-flags-tests PRIVATE _CRT_SECURE_NO_WARNINGS)
    endif()
    strix_target_warnings(strix-env-flags-tests)
    add_test(NAME strix-env-flags-tests COMMAND strix-env-flags-tests)
    set_tests_properties(strix-env-flags-tests PROPERTIES LABELS "cpu;env")
    add_executable(strix-runtime-host-memory-tests tests/runtime_host_memory_tests.cpp)
    target_include_directories(strix-runtime-host-memory-tests PRIVATE include)
    target_compile_features(strix-runtime-host-memory-tests PRIVATE cxx_std_20)
    target_compile_definitions(strix-runtime-host-memory-tests PRIVATE
        STRIX_RUNTIME_HOST_MEMORY_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}")
    if(MSVC)
        target_compile_definitions(strix-runtime-host-memory-tests PRIVATE _CRT_SECURE_NO_WARNINGS)
    endif()
    strix_target_warnings(strix-runtime-host-memory-tests)
    add_test(NAME strix-runtime-host-memory-tests COMMAND strix-runtime-host-memory-tests)
    set_tests_properties(strix-runtime-host-memory-tests PROPERTIES LABELS "cpu;host-memory")
    strix_find_python_interpreter(QUIET)
    find_program(STRIX_PFAB_TEST_BASH NAMES bash)
    if(Python3_Interpreter_FOUND AND STRIX_PFAB_TEST_BASH)
        foreach(case summary pair)
            add_test(NAME strix-pfab-kit-tests-${case} COMMAND "${Python3_EXECUTABLE}"
                "${CMAKE_CURRENT_SOURCE_DIR}/scripts/bench/pfab/tests/test_pfab_kit.py"
                ${case} "${STRIX_PFAB_TEST_BASH}")
            set_tests_properties(strix-pfab-kit-tests-${case} PROPERTIES
                ENVIRONMENT "PYTHONDONTWRITEBYTECODE=1;PFAB_TEST_TMP=${CMAKE_CURRENT_BINARY_DIR}")
        endforeach()
        set_tests_properties(strix-pfab-kit-tests-pair PROPERTIES TIMEOUT 90)
    endif()
    add_executable(strix-chunk-contract-tests tests/chunk_contract_tests.cpp)
    target_include_directories(strix-chunk-contract-tests PRIVATE src)
    target_compile_features(strix-chunk-contract-tests PRIVATE cxx_std_20)
    strix_target_warnings(strix-chunk-contract-tests)
    add_test(NAME strix-chunk-contract-tests COMMAND strix-chunk-contract-tests)
    set_tests_properties(strix-chunk-contract-tests PROPERTIES LABELS "cpu;chunkinv")
    add_executable(strix-gemv-rows-lookahead-tests tests/gemv_rows_lookahead_tests.cpp)
    target_include_directories(strix-gemv-rows-lookahead-tests PRIVATE src)
    target_compile_features(strix-gemv-rows-lookahead-tests PRIVATE cxx_std_20)
    strix_target_warnings(strix-gemv-rows-lookahead-tests)
    # Bitwise schedule check: the host must not contract acc + w * x into FMA in some forms only (-mfma hosts).
    if(NOT MSVC)
        target_compile_options(strix-gemv-rows-lookahead-tests PRIVATE -ffp-contract=off)
    endif()
    add_test(NAME strix-gemv-rows-lookahead-tests COMMAND strix-gemv-rows-lookahead-tests)
    set_tests_properties(strix-gemv-rows-lookahead-tests PROPERTIES LABELS "cpu")
    add_executable(strix-gemv-rows-short-q8-tests tests/gemv_rows_short_q8_tests.cpp)
    target_include_directories(strix-gemv-rows-short-q8-tests PRIVATE src include)
    target_compile_features(strix-gemv-rows-short-q8-tests PRIVATE cxx_std_20)
    strix_target_warnings(strix-gemv-rows-short-q8-tests)
    add_test(NAME strix-gemv-rows-short-q8-tests COMMAND strix-gemv-rows-short-q8-tests)
    set_tests_properties(strix-gemv-rows-short-q8-tests PROPERTIES LABELS "cpu")
    add_executable(strix-lds-rows-tests tests/lds_rows_tests.cpp)
    target_include_directories(strix-lds-rows-tests PRIVATE src)
    target_compile_features(strix-lds-rows-tests PRIVATE cxx_std_20)
    strix_target_warnings(strix-lds-rows-tests)
    add_test(NAME strix-lds-rows-tests COMMAND strix-lds-rows-tests)
    set_tests_properties(strix-lds-rows-tests PROPERTIES LABELS "cpu")
    add_executable(strix-vgpr-budget-tests tests/vgpr_budget_tests.cpp)
    target_include_directories(strix-vgpr-budget-tests PRIVATE src)
    target_compile_features(strix-vgpr-budget-tests PRIVATE cxx_std_20)
    strix_target_warnings(strix-vgpr-budget-tests)
    add_test(NAME strix-vgpr-budget-tests COMMAND strix-vgpr-budget-tests)
    set_tests_properties(strix-vgpr-budget-tests PROPERTIES LABELS "cpu")
    find_program(STRIX_CHUNKINV_BASH NAMES bash)
    if(STRIX_CHUNKINV_BASH)
        add_test(NAME strix-chunkinv-fixtures-tests COMMAND "${STRIX_CHUNKINV_BASH}"
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/chunkinv_fixtures_tests.sh"
            "${CMAKE_CURRENT_SOURCE_DIR}/scripts/bench/chunkinv/fixtures.sh"
            "${CMAKE_CURRENT_BINARY_DIR}/chunkinv-fixtures-host")
        set_tests_properties(strix-chunkinv-fixtures-tests PROPERTIES LABELS "cpu;chunkinv")
    endif()
    add_executable(strix-engine-profile-common-tests tests/engine_profile_common_tests.cpp)
    target_include_directories(strix-engine-profile-common-tests PRIVATE include apps)
    target_compile_features(strix-engine-profile-common-tests PRIVATE cxx_std_20)
    strix_target_warnings(strix-engine-profile-common-tests)
    add_test(NAME strix-engine-profile-common-tests COMMAND strix-engine-profile-common-tests)
    set_tests_properties(strix-engine-profile-common-tests PROPERTIES LABELS "cpu;profile")
    add_executable(strix-profile-identity-variant-tests tests/profile_identity_variant_tests.cpp)
    target_include_directories(strix-profile-identity-variant-tests PRIVATE include)
    target_compile_features(strix-profile-identity-variant-tests PRIVATE cxx_std_20)
    strix_target_warnings(strix-profile-identity-variant-tests)
    add_test(NAME strix-profile-identity-variant-tests COMMAND strix-profile-identity-variant-tests)
    set_tests_properties(strix-profile-identity-variant-tests PROPERTIES LABELS "cpu;profile")
    add_executable(strix-glm5-seqpar-cpu-tests tests/glm_seqpar_cpu_tests.cpp)
    target_include_directories(strix-glm5-seqpar-cpu-tests PRIVATE src)
    target_link_libraries(strix-glm5-seqpar-cpu-tests PRIVATE strix_model_data)
    target_compile_features(strix-glm5-seqpar-cpu-tests PRIVATE cxx_std_20)
    strix_target_warnings(strix-glm5-seqpar-cpu-tests)
    add_test(NAME strix-glm5-seqpar-cpu-tests COMMAND strix-glm5-seqpar-cpu-tests)
    set_tests_properties(strix-glm5-seqpar-cpu-tests PROPERTIES LABELS "cpu;glm;exactness")
    add_executable(strix-glm5-pf-workspace-cpu-tests tests/glm_pf_workspace_cpu_tests.cpp)
    target_include_directories(strix-glm5-pf-workspace-cpu-tests PRIVATE src apps include)
    target_compile_features(strix-glm5-pf-workspace-cpu-tests PRIVATE cxx_std_20)
    if(MSVC)
        target_compile_definitions(strix-glm5-pf-workspace-cpu-tests PRIVATE _CRT_SECURE_NO_WARNINGS)
        target_compile_options(strix-glm5-pf-workspace-cpu-tests PRIVATE /utf-8)
    endif()
    strix_target_warnings(strix-glm5-pf-workspace-cpu-tests)
    add_test(NAME strix-glm5-pf-workspace-cpu-tests COMMAND strix-glm5-pf-workspace-cpu-tests)
    set_tests_properties(strix-glm5-pf-workspace-cpu-tests PROPERTIES LABELS "cpu;glm;exactness")
    add_executable(strix-glm5-kvshard-prefill-cpu-tests tests/glm_kvshard_prefill_cpu_tests.cpp)
    target_include_directories(strix-glm5-kvshard-prefill-cpu-tests PRIVATE src)
    target_link_libraries(strix-glm5-kvshard-prefill-cpu-tests PRIVATE strix_model_data)
    target_compile_features(strix-glm5-kvshard-prefill-cpu-tests PRIVATE cxx_std_20)
    strix_target_warnings(strix-glm5-kvshard-prefill-cpu-tests)
    if(MSVC)
        target_compile_options(strix-glm5-kvshard-prefill-cpu-tests PRIVATE /WX /fp:strict)
    else()
        target_compile_options(strix-glm5-kvshard-prefill-cpu-tests PRIVATE
            -Werror -Wshadow -Wsign-conversion -Wunused-function -ffp-contract=off -fno-fast-math)
    endif()
    add_test(NAME strix-glm5-kvshard-prefill-cpu-tests COMMAND strix-glm5-kvshard-prefill-cpu-tests)
    set_tests_properties(strix-glm5-kvshard-prefill-cpu-tests PROPERTIES LABELS "cpu;glm;exactness")
    add_executable(strix-glm5-kda-fuse-cpu-tests tests/glm_kda_fuse_cpu_tests.cpp)
    target_include_directories(strix-glm5-kda-fuse-cpu-tests PRIVATE src)
    target_link_libraries(strix-glm5-kda-fuse-cpu-tests PRIVATE strix_model_data)
    target_compile_features(strix-glm5-kda-fuse-cpu-tests PRIVATE cxx_std_20)
    strix_target_warnings(strix-glm5-kda-fuse-cpu-tests)
    if(MSVC)
        target_compile_options(strix-glm5-kda-fuse-cpu-tests PRIVATE /WX /fp:strict)
    else()
        target_compile_options(strix-glm5-kda-fuse-cpu-tests PRIVATE
            -Werror -Wshadow -Wsign-conversion -Wunused-function -ffp-contract=off -fno-fast-math)
    endif()
    add_test(NAME strix-glm5-kda-fuse-cpu-tests COMMAND strix-glm5-kda-fuse-cpu-tests)
    set_tests_properties(strix-glm5-kda-fuse-cpu-tests PROPERTIES LABELS "cpu;glm;exactness")
    # Windowed exact index selection: the error bound carried across pool windows (attn_core/index_score_band.hpp).
    add_executable(strix-glm5-idx-stream-bound-tests tests/glm_idx_stream_bound_tests.cpp)
    target_include_directories(strix-glm5-idx-stream-bound-tests PRIVATE src)
    target_compile_features(strix-glm5-idx-stream-bound-tests PRIVATE cxx_std_20)
    strix_target_warnings(strix-glm5-idx-stream-bound-tests)
    if(MSVC)
        target_compile_options(strix-glm5-idx-stream-bound-tests PRIVATE /WX /fp:strict)
    else()
        target_compile_options(strix-glm5-idx-stream-bound-tests PRIVATE
            -Werror -Wshadow -Wsign-conversion -Wunused-function -ffp-contract=off -fno-fast-math)
    endif()
    add_test(NAME strix-glm5-idx-stream-bound-tests COMMAND strix-glm5-idx-stream-bound-tests)
    set_tests_properties(strix-glm5-idx-stream-bound-tests PROPERTIES LABELS "cpu;glm;exactness")
    add_executable(strix-glm5-kda-scratch-cpu-tests tests/glm_kda_scratch_cpu_tests.cpp)
    target_include_directories(strix-glm5-kda-scratch-cpu-tests PRIVATE include src)
    target_compile_features(strix-glm5-kda-scratch-cpu-tests PRIVATE cxx_std_20)
    strix_target_warnings(strix-glm5-kda-scratch-cpu-tests)
    if(MSVC)
        target_compile_options(strix-glm5-kda-scratch-cpu-tests PRIVATE /WX)
    else()
        target_compile_options(strix-glm5-kda-scratch-cpu-tests PRIVATE -Werror -Wshadow -Wsign-conversion -Wunused-function)
    endif()
    add_test(NAME strix-glm5-kda-scratch-cpu-tests COMMAND strix-glm5-kda-scratch-cpu-tests)
    set_tests_properties(strix-glm5-kda-scratch-cpu-tests PROPERTIES LABELS "cpu;glm")
    add_executable(strix-glm5-rank-defaults-common-cpu-tests tests/glm_rank_defaults_common_cpu_tests.cpp)
    target_include_directories(strix-glm5-rank-defaults-common-cpu-tests PRIVATE include apps src)
    target_compile_features(strix-glm5-rank-defaults-common-cpu-tests PRIVATE cxx_std_20)
    if(MSVC)
        target_compile_definitions(strix-glm5-rank-defaults-common-cpu-tests PRIVATE _CRT_SECURE_NO_WARNINGS)
        target_compile_options(strix-glm5-rank-defaults-common-cpu-tests PRIVATE /utf-8)
    endif()
    strix_target_warnings(strix-glm5-rank-defaults-common-cpu-tests)
    add_test(NAME strix-glm5-rank-defaults-common-cpu-tests COMMAND strix-glm5-rank-defaults-common-cpu-tests)
    set_tests_properties(strix-glm5-rank-defaults-common-cpu-tests PROPERTIES LABELS "cpu;profile")
    add_executable(strix-glm5-tree-cols-cpu-tests tests/glm_tree_cols_cpu_tests.cpp)
    target_include_directories(strix-glm5-tree-cols-cpu-tests PRIVATE src)
    target_compile_features(strix-glm5-tree-cols-cpu-tests PRIVATE cxx_std_20)
    if(NOT MSVC)
        target_compile_options(strix-glm5-tree-cols-cpu-tests PRIVATE -ffp-contract=off -fno-fast-math)
    endif()
    strix_target_warnings(strix-glm5-tree-cols-cpu-tests)
    add_test(NAME strix-glm5-tree-cols-cpu-tests COMMAND strix-glm5-tree-cols-cpu-tests)
    set_tests_properties(strix-glm5-tree-cols-cpu-tests PROPERTIES LABELS "cpu;glm;exactness")
    add_executable(strix-glm5-mtp-trim-cpu-tests tests/glm_mtp_trim_cpu_tests.cpp)
    target_include_directories(strix-glm5-mtp-trim-cpu-tests PRIVATE include src)
    target_compile_features(strix-glm5-mtp-trim-cpu-tests PRIVATE cxx_std_20)
    target_compile_definitions(strix-glm5-mtp-trim-cpu-tests PRIVATE STRIX_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}")
    strix_target_warnings(strix-glm5-mtp-trim-cpu-tests)
    add_test(NAME strix-glm5-mtp-trim-cpu-tests COMMAND strix-glm5-mtp-trim-cpu-tests)
    set_tests_properties(strix-glm5-mtp-trim-cpu-tests PROPERTIES LABELS "cpu;glm;exactness")
    add_executable(strix-glm5-sp4-attn-tests tests/glm_sp4_attn_tests.cpp)
    target_include_directories(strix-glm5-sp4-attn-tests PRIVATE include src)
    target_link_libraries(strix-glm5-sp4-attn-tests PRIVATE strix_model_data strix-weight)
    target_compile_features(strix-glm5-sp4-attn-tests PRIVATE cxx_std_20)
    strix_target_warnings(strix-glm5-sp4-attn-tests)
    add_test(NAME strix-glm5-sp4-attn-tests COMMAND strix-glm5-sp4-attn-tests)
    set_tests_properties(strix-glm5-sp4-attn-tests PROPERTIES LABELS "cpu;glm;lowbit")
endif()
set(STRIX_TIERSTREAM_DIR "" CACHE PATH "tierstream source tree (empty: no multi-disk reads)")
include(cmake/StrixTierstream.cmake)

if(BUILD_TESTING)
    add_executable(strix-ds41-file-receipt-tests tests/ds41_file_receipt_tests.cpp)
    target_link_libraries(strix-ds41-file-receipt-tests PRIVATE strix-weight strix_serve_json)
    strix_target_warnings(strix-ds41-file-receipt-tests)
    add_test(NAME strix-ds41-file-receipt-tests COMMAND strix-ds41-file-receipt-tests)
    add_executable(strix-ds41-file-reader-tests tests/ds41_file_reader_multi_tests.cpp src/ds41_file_reader.cpp)
    target_include_directories(strix-ds41-file-reader-tests PRIVATE include)
    target_compile_features(strix-ds41-file-reader-tests PRIVATE cxx_std_20)
    target_link_libraries(strix-ds41-file-reader-tests PRIVATE Threads::Threads)
    if(TARGET strix_tierstream)
        target_link_libraries(strix-ds41-file-reader-tests PRIVATE strix_tierstream)
        target_include_directories(strix-ds41-file-reader-tests PRIVATE "${STRIX_TIERSTREAM_DIR}/src")
    endif()
    add_test(NAME strix-ds41-file-reader-tests COMMAND strix-ds41-file-reader-tests)
    set_tests_properties(strix-ds41-file-reader-tests PROPERTIES LABELS "cpu;io" TIMEOUT 60)
    add_executable(strix-ds41-engram-io-tests tests/ds41_engram_io_tests.cpp src/ds41_file_reader.cpp)
    target_include_directories(strix-ds41-engram-io-tests PRIVATE include)
    target_compile_features(strix-ds41-engram-io-tests PRIVATE cxx_std_20)
    target_link_libraries(strix-ds41-engram-io-tests PRIVATE Threads::Threads)
    if(TARGET strix_tierstream)
        target_link_libraries(strix-ds41-engram-io-tests PRIVATE strix_tierstream)
        target_include_directories(strix-ds41-engram-io-tests PRIVATE "${STRIX_TIERSTREAM_DIR}/src")
    endif()
    strix_target_warnings(strix-ds41-engram-io-tests)
    add_test(NAME strix-ds41-engram-io-tests COMMAND strix-ds41-engram-io-tests)
    set_tests_properties(strix-ds41-engram-io-tests PROPERTIES LABELS "cpu;io" TIMEOUT 60)
endif()
if(TARGET strix_tierstream)
    add_executable(strix-ds41-read-bench apps/ds41_read_bench.cpp src/ds41_file_reader.cpp)
    target_include_directories(strix-ds41-read-bench PRIVATE include)
    target_compile_features(strix-ds41-read-bench PRIVATE cxx_std_20)
    target_link_libraries(strix-ds41-read-bench PRIVATE strix_tierstream Threads::Threads)
    if(BUILD_TESTING)
        strix_find_python_interpreter(QUIET)
        if(Python3_Interpreter_FOUND)
            add_test(NAME strix-ds41-read-tools-tests COMMAND ${Python3_EXECUTABLE} -B
                ${CMAKE_CURRENT_SOURCE_DIR}/tests/ds41_read_tools_tests.py --bench $<TARGET_FILE:strix-ds41-read-bench>)
            set_tests_properties(strix-ds41-read-tools-tests PROPERTIES LABELS "cpu;io" TIMEOUT 60)
        endif()
    endif()
endif()
# Model readers and placement tools need JSON without the POSIX HTTP server.
add_library(strix_serve_json STATIC src/serve/json.cpp)
target_include_directories(strix_serve_json PUBLIC include)
target_compile_features(strix_serve_json PUBLIC cxx_std_20)
strix_target_warnings(strix_serve_json)
target_link_libraries(strix_core PUBLIC strix_serve_json)

# Shared hyper-connection host arithmetic used by both standalone and hybrid engines.
add_library(strix_hc STATIC src/hc/hc_ref.cpp)
target_include_directories(strix_hc PUBLIC include PRIVATE src)
target_compile_features(strix_hc PUBLIC cxx_std_20)
strix_target_warnings(strix_hc)
if(NOT MSVC)
    target_compile_options(strix_hc PRIVATE -ffp-contract=off)
endif()

if(NOT STRIX_CUDA_DS41_ONLY)
if(NOT MSVC)
    set_source_files_properties(src/low_precision.cpp src/projection_reduction.cpp src/integer_projection.cpp src/ggml_dequant.cpp PROPERTIES COMPILE_OPTIONS "-ffp-contract=off")
else()
    set_source_files_properties(src/low_precision.cpp src/projection_reduction.cpp src/integer_projection.cpp PROPERTIES COMPILE_OPTIONS "/fp:strict")
endif()

add_executable(strix-low-precision-reference lab/low_precision/reference_main.cpp)
target_link_libraries(strix-low-precision-reference PRIVATE strix_core)
strix_target_warnings(strix-low-precision-reference)

add_executable(strix-memory-plan apps/memory_plan_main.cpp)
target_link_libraries(strix-memory-plan PRIVATE strix_core)
strix_target_warnings(strix-memory-plan)

# The host package includes the chain planner even when the test suite is disabled.
add_executable(strix-qwen-chain-plan apps/qwen_chain_plan_main.cpp)
target_include_directories(strix-qwen-chain-plan PRIVATE include)
target_compile_features(strix-qwen-chain-plan PRIVATE cxx_std_20)
target_link_libraries(strix-qwen-chain-plan PRIVATE strix_serve_json)
if(MSVC)
    target_compile_options(strix-qwen-chain-plan PRIVATE /W4 /WX /EHsc /wd4996)
else()
    target_compile_options(strix-qwen-chain-plan PRIVATE -Wall -Wextra -Werror -Wshadow -Wsign-conversion)
endif()

# Syntax-only model description reader (models/*.toml); model contracts live in explicit per-engine adapters.
# Backend-neutral descriptive graph; no runtime/device dependencies or global src include.
add_library(strix_model_graph STATIC src/model_graph/model_graph.cpp src/model_graph/plan.cpp)
target_compile_features(strix_model_graph PUBLIC cxx_std_20)
strix_target_warnings(strix_model_graph)
# Stage graph: the one stage declaration a model writes, the launch planner (check mode / fused) and the rows planner.
# Host only, backend neutral; strix_model_graph_stage converts a description into it.
add_library(strix_stage_graph STATIC src/graph/stage_graph.cpp src/graph/launch_plan.cpp src/graph/rows_plan.cpp)
target_include_directories(strix_stage_graph PUBLIC include)
target_compile_features(strix_stage_graph PUBLIC cxx_std_20)
strix_target_warnings(strix_stage_graph)
add_library(strix_model_graph_stage STATIC src/model_graph/stage_bridge.cpp)
target_include_directories(strix_model_graph_stage PUBLIC src/model_graph)
target_link_libraries(strix_model_graph_stage PUBLIC strix_model_graph strix_stage_graph)
strix_target_warnings(strix_model_graph_stage)
if(BUILD_TESTING)
    add_executable(strix-stage-graph-tests tests/stage_graph_tests.cpp)
    target_link_libraries(strix-stage-graph-tests PRIVATE strix_model_graph_stage)
    strix_target_warnings(strix-stage-graph-tests)
    add_test(NAME strix-stage-graph-tests COMMAND strix-stage-graph-tests)
    set_tests_properties(strix-stage-graph-tests PROPERTIES LABELS "cpu;plan" TIMEOUT 30)
endif()
include(cmake/StrixDenseModels.cmake)

if(NOT TARGET strix_model_description)
    add_library(strix_model_description STATIC src/model_description.cpp)
endif()
target_include_directories(strix_model_description PUBLIC include)
target_compile_features(strix_model_description PUBLIC cxx_std_20)
strix_target_warnings(strix_model_description)
# Shared --serve-config TOML expander (every serve CLI binds it with its own option table); reads TOML with the
# model-description reader above.
add_library(strix_serve_config STATIC src/serve/serve_config.cpp)
target_include_directories(strix_serve_config PUBLIC include)
target_compile_features(strix_serve_config PUBLIC cxx_std_20)
target_link_libraries(strix_serve_config PUBLIC strix_model_description)
strix_target_warnings(strix_serve_config)
target_link_libraries(strix_core PUBLIC strix_serve_config)

# Deployment planning is host-only and shares the same device gate with standalone builds.
include(cmake/StrixDeploy.cmake)
add_library(strix_engine_deploy STATIC src/minimax/engine/deployment.cpp src/gemma4/engine/deployment.cpp src/gguf_reader.cpp)
target_include_directories(strix_engine_deploy PUBLIC src)
target_link_libraries(strix_engine_deploy PUBLIC strix_deploy strix_serve_json)
strix_target_warnings(strix_engine_deploy)
if(BUILD_TESTING)
    add_executable(strix-engine-deploy-tests tests/engine_deploy_tests.cpp)
    target_link_libraries(strix-engine-deploy-tests PRIVATE strix_engine_deploy)
    strix_target_warnings(strix-engine-deploy-tests)
    add_test(NAME strix-engine-deploy-tests COMMAND strix-engine-deploy-tests)
endif()
# Intel GPU backend (SYCL / oneAPI, Level Zero): opt-in, host-only unless the C++ compiler is icpx (cmake/StrixIntel.cmake).
option(STRIX_BACKEND_INTEL "Build the Intel GPU backend scaffold (SYCL when the compiler is oneAPI DPC++)" OFF)
if(STRIX_BACKEND_INTEL)
    include(cmake/StrixIntel.cmake)
endif()
# Typed lever declaration and the census of environment switches (host tests).
include(cmake/StrixLevers.cmake)
include(cmake/StrixPairState.cmake)
# Every HIP app calls the start gate first; the core library carries it to all of them.
target_link_libraries(strix_core PUBLIC strix_device_hip)
# strix_core (src/serial_request.cpp) and strix_serve (src/serve/api.cpp) call the shared power sampler themselves
# and link it by name (cmake/StrixPower.cmake), not through the gate.
target_link_libraries(strix_core PUBLIC strix_power)
# Effective-config headers are consumed by the core CLI and its host tests.
target_link_libraries(strix_core PUBLIC strix_deploy)
if(BUILD_TESTING)
    strix_add_deploy_tests()
    add_executable(strix-power-sampler-tests tests/power_sampler_tests.cpp)
    target_link_libraries(strix-power-sampler-tests PRIVATE strix_power strix_serve_json)
    strix_target_warnings(strix-power-sampler-tests)
    add_test(NAME strix-power-sampler-tests COMMAND strix-power-sampler-tests)
    # The serving graph of the standalone CUDA Qwen configuration, linked on the host without the gate or the core.
    include(cmake/StrixServeStandalone.cmake)
    strix_add_standalone_serve(strix_serve_standalone_check strix_serve_standalone_handoff_check)
    add_executable(strix-serve-standalone-link-tests tests/serve_standalone_link_tests.cpp)
    target_link_libraries(strix-serve-standalone-link-tests PRIVATE strix_serve_standalone_check)
    add_test(NAME strix-serve-standalone-link-tests COMMAND strix-serve-standalone-link-tests)
    add_executable(strix-route-receipt-tests tests/route_receipt_tests.cpp)
    target_link_libraries(strix-route-receipt-tests PRIVATE strix_serve_json)
    if(MSVC)
        target_compile_definitions(strix-route-receipt-tests PRIVATE _CRT_SECURE_NO_WARNINGS)
    endif()
    strix_target_warnings(strix-route-receipt-tests)
    add_test(NAME strix-route-receipt-tests COMMAND strix-route-receipt-tests)
    # Resident runner (one load, many runs of the same binary): plan, runner, per-run lever caches, DS41 prefill adapter.
    foreach(_resident_test resident_plan resident_session lever_cache deepseek41_prefill_resident)
        string(REPLACE "_" "-" _resident_name "strix-${_resident_test}-cpu-tests")
        add_executable(${_resident_name} tests/${_resident_test}_cpu_tests.cpp)
        target_link_libraries(${_resident_name} PRIVATE strix_serve_json)
        target_include_directories(${_resident_name} PRIVATE apps include)
        target_compile_definitions(${_resident_name} PRIVATE STRIX_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}")
        if(MSVC)
            target_compile_definitions(${_resident_name} PRIVATE _CRT_SECURE_NO_WARNINGS)
            target_compile_options(${_resident_name} PRIVATE /utf-8)
        endif()
        strix_target_warnings(${_resident_name})
        add_test(NAME ${_resident_name} COMMAND ${_resident_name})
        set_tests_properties(${_resident_name} PROPERTIES LABELS "cpu;serve" TIMEOUT 60)
    endforeach()
    add_executable(strix-deepseek41-deploy-host-tests tests/deepseek41_deploy_host_tests.cpp)
    target_link_libraries(strix-deepseek41-deploy-host-tests PRIVATE strix_deploy)
    if(MSVC)
        target_compile_definitions(strix-deepseek41-deploy-host-tests PRIVATE _CRT_SECURE_NO_WARNINGS)
    endif()
    strix_target_warnings(strix-deepseek41-deploy-host-tests)
    add_test(NAME strix-deepseek41-deploy-host-tests COMMAND strix-deepseek41-deploy-host-tests)
    foreach(engine glm qwen)
        add_executable(strix-${engine}-deploy-host-tests tests/${engine}_deploy_host_tests.cpp)
        target_include_directories(strix-${engine}-deploy-host-tests PRIVATE src)
        target_link_libraries(strix-${engine}-deploy-host-tests PRIVATE strix_deploy)
        strix_target_warnings(strix-${engine}-deploy-host-tests)
        add_test(NAME strix-${engine}-deploy-host-tests COMMAND strix-${engine}-deploy-host-tests)
    endforeach()
endif()

add_library(strix_model_registry STATIC src/model_registry.cpp)
target_link_libraries(strix_model_registry PUBLIC strix_model_description)
strix_target_warnings(strix_model_registry)

add_library(strix_ernie_inventory STATIC src/ernie/inventory.cpp)
target_link_libraries(strix_ernie_inventory PUBLIC strix-weight)
strix_target_warnings(strix_ernie_inventory)
add_executable(strix-ernie-inventory apps/ernie_inventory_main.cpp)
target_link_libraries(strix-ernie-inventory PRIVATE strix_ernie_inventory)
strix_target_warnings(strix-ernie-inventory)
add_library(strix_ernie_engine STATIC
    src/ernie/attention.cpp src/ernie/calibration.cpp src/ernie/checkpoint.cpp src/ernie/engine.cpp
    src/ernie/forward.cpp src/ernie/pair_plan.cpp)
target_include_directories(strix_ernie_engine PRIVATE src)
target_link_libraries(strix_ernie_engine PUBLIC strix_ernie_inventory strix_core PRIVATE strix_hc Threads::Threads)
strix_target_warnings(strix_ernie_engine)
if(MSVC)
    target_compile_options(strix_ernie_engine PRIVATE /fp:strict)
else()
    target_compile_options(strix_ernie_engine PRIVATE -ffp-contract=off)
endif()
add_executable(strix-ernie-engine-plan apps/ernie_engine_plan_main.cpp)
target_link_libraries(strix-ernie-engine-plan PRIVATE strix_ernie_engine)
strix_target_warnings(strix-ernie-engine-plan)
add_executable(strix-ernie-pair-plan apps/ernie_pair_plan_main.cpp)
target_link_libraries(strix-ernie-pair-plan PRIVATE strix_ernie_engine strix_device)
strix_target_warnings(strix-ernie-pair-plan)
add_executable(strix-ernie-cpu apps/ernie_cpu_main.cpp)
target_include_directories(strix-ernie-cpu PRIVATE src)
target_link_libraries(strix-ernie-cpu PRIVATE strix_ernie_engine strix_serve Threads::Threads)
strix_target_warnings(strix-ernie-cpu)
if(MSVC)
    target_compile_options(strix-ernie-cpu PRIVATE /fp:strict)
else()
    target_compile_options(strix-ernie-cpu PRIVATE -ffp-contract=off)
endif()
if(BUILD_TESTING)
    add_executable(strix-ernie-engine-tests tests/ernie_engine_tests.cpp)
    target_link_libraries(strix-ernie-engine-tests PRIVATE strix_ernie_engine)
    strix_target_warnings(strix-ernie-engine-tests)
    add_test(NAME strix-ernie-engine-tests COMMAND strix-ernie-engine-tests)
    set_tests_properties(strix-ernie-engine-tests PROPERTIES LABELS "cpu;model" TIMEOUT 30)
    add_executable(strix-ernie-forward-schedule-tests tests/ernie_forward_schedule_tests.cpp)
    target_include_directories(strix-ernie-forward-schedule-tests PRIVATE src)
    target_link_libraries(strix-ernie-forward-schedule-tests PRIVATE strix_ernie_engine Threads::Threads)
    strix_target_warnings(strix-ernie-forward-schedule-tests)
    if(MSVC)
        target_compile_options(strix-ernie-forward-schedule-tests PRIVATE /fp:strict)
    else()
        target_compile_options(strix-ernie-forward-schedule-tests PRIVATE -ffp-contract=off)
    endif()
    add_test(NAME strix-ernie-forward-schedule-tests COMMAND strix-ernie-forward-schedule-tests)
    set_tests_properties(strix-ernie-forward-schedule-tests PROPERTIES LABELS "cpu;model" TIMEOUT 30)
    set(STRIX_ERNIE_ORACLE_CHECKPOINT "" CACHE PATH "Optional ERNIE checkpoint for the slow host loss test")
    if(STRIX_ERNIE_ORACLE_CHECKPOINT)
        add_test(NAME strix-ernie-host-oracle-slow
            COMMAND ${CMAKE_COMMAND}
                "-DRUNNER=$<TARGET_FILE:strix-ernie-cpu>"
                "-DCHECKPOINT=${STRIX_ERNIE_ORACLE_CHECKPOINT}"
                "-DTEXT=${CMAKE_CURRENT_SOURCE_DIR}/tests/data/ernie/host_oracle.txt"
                -P "${CMAKE_CURRENT_SOURCE_DIR}/tests/ernie_oracle_gate.cmake")
        set_tests_properties(strix-ernie-host-oracle-slow PROPERTIES LABELS "cpu;model;slow" TIMEOUT 1800 RUN_SERIAL TRUE)
    endif()
    add_executable(strix-ernie-weight-slabs-tests tests/ernie_weight_slabs_tests.cpp)
    target_include_directories(strix-ernie-weight-slabs-tests PRIVATE include src)
    target_compile_features(strix-ernie-weight-slabs-tests PRIVATE cxx_std_20)
    strix_target_warnings(strix-ernie-weight-slabs-tests)
    add_test(NAME strix-ernie-weight-slabs-tests COMMAND strix-ernie-weight-slabs-tests)
    set_tests_properties(strix-ernie-weight-slabs-tests PROPERTIES LABELS "cpu;model" TIMEOUT 30)
    add_executable(strix-ernie-calibration-tests tests/ernie_calibration_tests.cpp)
    target_include_directories(strix-ernie-calibration-tests PRIVATE src)
    target_link_libraries(strix-ernie-calibration-tests PRIVATE strix_ernie_engine)
    strix_target_warnings(strix-ernie-calibration-tests)
    add_test(NAME strix-ernie-calibration-tests COMMAND strix-ernie-calibration-tests)
    set_tests_properties(strix-ernie-calibration-tests PROPERTIES LABELS "cpu;model" TIMEOUT 30)
    add_executable(strix-ernie-index-select-tests tests/ernie_index_select_tests.cpp)
    target_include_directories(strix-ernie-index-select-tests PRIVATE src)
    target_link_libraries(strix-ernie-index-select-tests PRIVATE strix_ernie_engine)
    strix_target_warnings(strix-ernie-index-select-tests)
    if(MSVC)
        target_compile_options(strix-ernie-index-select-tests PRIVATE /fp:strict)
    else()
        target_compile_options(strix-ernie-index-select-tests PRIVATE -ffp-contract=off)
    endif()
    add_test(NAME strix-ernie-index-select-tests COMMAND strix-ernie-index-select-tests)
    set_tests_properties(strix-ernie-index-select-tests PROPERTIES LABELS "cpu;model" TIMEOUT 60)
    add_executable(strix-ernie-attention-tests tests/ernie_attention_tests.cpp)
    target_include_directories(strix-ernie-attention-tests PRIVATE src)
    target_link_libraries(strix-ernie-attention-tests PRIVATE strix_ernie_engine)
    strix_target_warnings(strix-ernie-attention-tests)
    if(MSVC)
        target_compile_options(strix-ernie-attention-tests PRIVATE /fp:strict)
    else()
        target_compile_options(strix-ernie-attention-tests PRIVATE -ffp-contract=off)
    endif()
    add_test(NAME strix-ernie-attention-tests COMMAND strix-ernie-attention-tests)
    set_tests_properties(strix-ernie-attention-tests PROPERTIES LABELS "cpu;model" TIMEOUT 30)
    add_executable(strix-expert-window-tests tests/expert_window_tests.cpp)
    target_link_libraries(strix-expert-window-tests PRIVATE strix_spec)
    strix_target_warnings(strix-expert-window-tests)
    add_test(NAME strix-expert-window-tests COMMAND strix-expert-window-tests)

    add_executable(strix-ernie-dspark-tests tests/ernie_dspark_tests.cpp)
    target_link_libraries(strix-ernie-dspark-tests PRIVATE strix_spec)
    strix_target_warnings(strix-ernie-dspark-tests)
    if(MSVC)
        target_compile_options(strix-ernie-dspark-tests PRIVATE /fp:strict)
    else()
        target_compile_options(strix-ernie-dspark-tests PRIVATE -ffp-contract=off)
    endif()
    add_test(NAME strix-ernie-dspark-tests COMMAND strix-ernie-dspark-tests)
    set_tests_properties(strix-ernie-dspark-tests PROPERTIES LABELS "cpu;model" TIMEOUT 30)
    add_executable(strix-ernie-expert-rows-plan-tests tests/ernie_expert_rows_plan_tests.cpp)
    target_include_directories(strix-ernie-expert-rows-plan-tests PRIVATE include src)
    target_link_libraries(strix-ernie-expert-rows-plan-tests PRIVATE strix_ernie_engine)
    strix_target_warnings(strix-ernie-expert-rows-plan-tests)
    if(MSVC)
        target_compile_options(strix-ernie-expert-rows-plan-tests PRIVATE /fp:strict)
    else()
        target_compile_options(strix-ernie-expert-rows-plan-tests PRIVATE -ffp-contract=off)
    endif()
    add_test(NAME strix-ernie-expert-rows-plan-tests COMMAND strix-ernie-expert-rows-plan-tests)
    set_tests_properties(strix-ernie-expert-rows-plan-tests PROPERTIES LABELS "cpu;model" TIMEOUT 60)
    add_executable(strix-ernie-pair-session-tests tests/ernie_pair_session_tests.cpp)
    target_include_directories(strix-ernie-pair-session-tests PRIVATE src)
    target_link_libraries(strix-ernie-pair-session-tests PRIVATE strix_ernie_engine strix_serve Threads::Threads)
    strix_target_warnings(strix-ernie-pair-session-tests)
    add_test(NAME strix-ernie-pair-session-tests COMMAND strix-ernie-pair-session-tests)
    set_tests_properties(strix-ernie-pair-session-tests PROPERTIES LABELS "cpu;model" TIMEOUT 30)
    add_executable(strix-ernie-step-graph-plan-tests tests/ernie_step_graph_plan_tests.cpp)
    target_include_directories(strix-ernie-step-graph-plan-tests PRIVATE src)
    target_link_libraries(strix-ernie-step-graph-plan-tests PRIVATE strix_ernie_engine strix_serve Threads::Threads)
    strix_target_warnings(strix-ernie-step-graph-plan-tests)
    add_test(NAME strix-ernie-step-graph-plan-tests COMMAND strix-ernie-step-graph-plan-tests)
    set_tests_properties(strix-ernie-step-graph-plan-tests PROPERTIES LABELS "cpu;model" TIMEOUT 30)
    add_executable(strix-ernie-step-graph-cache-tests tests/ernie_step_graph_cache_tests.cpp)
    target_include_directories(strix-ernie-step-graph-cache-tests PRIVATE src)
    target_link_libraries(strix-ernie-step-graph-cache-tests PRIVATE strix_ernie_engine strix_serve Threads::Threads)
    strix_target_warnings(strix-ernie-step-graph-cache-tests)
    add_test(NAME strix-ernie-step-graph-cache-tests COMMAND strix-ernie-step-graph-cache-tests)
    set_tests_properties(strix-ernie-step-graph-cache-tests PROPERTIES LABELS "cpu;model" TIMEOUT 30)
    if(WIN32)
        # Full-vocabulary wire tests and the sampled serial controls run on the CPU.
        set_property(TEST strix-ernie-pair-session-tests PROPERTY TIMEOUT 180)
    endif()
    add_executable(strix-ernie-tp-speculation-tests tests/ernie_tp_speculation_tests.cpp)
    target_include_directories(strix-ernie-tp-speculation-tests PRIVATE src)
    target_link_libraries(strix-ernie-tp-speculation-tests PRIVATE strix_ernie_engine strix_serve Threads::Threads)
    strix_target_warnings(strix-ernie-tp-speculation-tests)
    add_test(NAME strix-ernie-tp-speculation-tests COMMAND strix-ernie-tp-speculation-tests)
    set_tests_properties(strix-ernie-tp-speculation-tests PROPERTIES LABELS "cpu;model" TIMEOUT 30)
    add_executable(strix-ernie-pair-plan-tests tests/ernie_pair_plan_tests.cpp)
    target_link_libraries(strix-ernie-pair-plan-tests PRIVATE strix_ernie_engine Threads::Threads)
    strix_target_warnings(strix-ernie-pair-plan-tests)
    add_test(NAME strix-ernie-pair-plan-tests COMMAND strix-ernie-pair-plan-tests)
    set_tests_properties(strix-ernie-pair-plan-tests PROPERTIES LABELS "cpu;model" TIMEOUT 30)
    # Shared rank split planner (include/strix/plan/rank_split.hpp): legacy cuts of every pair engine, unequal profiles.
    add_executable(strix-rank-split-tests tests/rank_split_tests.cpp)
    target_include_directories(strix-rank-split-tests PRIVATE include src)
    target_link_libraries(strix-rank-split-tests PRIVATE strix_ernie_engine Threads::Threads)
    strix_target_warnings(strix-rank-split-tests)
    add_test(NAME strix-rank-split-tests COMMAND strix-rank-split-tests)
    set_tests_properties(strix-rank-split-tests PROPERTIES LABELS "cpu;plan" TIMEOUT 30)
    add_executable(strix-pair-rank-image-tests tests/pair_rank_image_tests.cpp)
    target_include_directories(strix-pair-rank-image-tests PRIVATE include)
    target_link_libraries(strix-pair-rank-image-tests PRIVATE strix-weight)
    strix_target_warnings(strix-pair-rank-image-tests)
    add_test(NAME strix-pair-rank-image-tests COMMAND strix-pair-rank-image-tests)
    add_executable(strix-ernie-host-tests tests/ernie_host_tests.cpp)
    target_link_libraries(strix-ernie-host-tests PRIVATE strix_ernie_inventory strix_model_description)
    strix_target_warnings(strix-ernie-host-tests)
    target_include_directories(strix-ernie-host-tests PRIVATE src)
    add_test(NAME strix-ernie-host-tests COMMAND strix-ernie-host-tests
        "${CMAKE_CURRENT_SOURCE_DIR}/models/ernie-5.5-flash-preview.toml")
    set_tests_properties(strix-ernie-host-tests PROPERTIES LABELS "cpu;model" TIMEOUT 30)
endif()

# Model constants derived from models/*.toml (strix/model/constants.hpp). The headers under include/strix/model_data
# are generated by strix-model-gen and committed; strix-model-constants-tests fails on any drift from the TOML.
add_library(strix_model_constants STATIC src/model/constants.cpp)
target_link_libraries(strix_model_constants PUBLIC strix_model_description)
strix_target_warnings(strix_model_constants)
add_executable(strix-model-gen tools/model_gen_main.cpp)
target_link_libraries(strix-model-gen PRIVATE strix_model_constants)
strix_target_warnings(strix-model-gen)
add_executable(strix-moe-tile-replay tools/moe_tile_replay.cpp)
target_link_libraries(strix-moe-tile-replay PRIVATE strix_core strix_model_description)
strix_target_warnings(strix-moe-tile-replay)
if(BUILD_TESTING)
    add_executable(strix-model-constants-tests tests/model_constants_tests.cpp)
    target_link_libraries(strix-model-constants-tests PRIVATE strix_model_constants strix_model_registry)
    target_compile_definitions(strix-model-constants-tests PRIVATE STRIX_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}")
    strix_target_warnings(strix-model-constants-tests)
    add_test(NAME strix-model-constants-tests COMMAND strix-model-constants-tests)
    set_tests_properties(strix-model-constants-tests PROPERTIES LABELS "cpu" TIMEOUT 30)
    add_executable(strix-pack-residency-tests tests/pack_residency_tests.cpp)
    target_include_directories(strix-pack-residency-tests PRIVATE include)
    target_compile_features(strix-pack-residency-tests PRIVATE cxx_std_20)
    strix_target_warnings(strix-pack-residency-tests)
    add_test(NAME strix-pack-residency-tests COMMAND strix-pack-residency-tests)
    set_tests_properties(strix-pack-residency-tests PROPERTIES LABELS "cpu" TIMEOUT 30)
    add_executable(strix-serve-ready-warm-tests tests/serve_ready_warm_tests.cpp)
    target_include_directories(strix-serve-ready-warm-tests PRIVATE include)
    target_compile_features(strix-serve-ready-warm-tests PRIVATE cxx_std_20)
    strix_target_warnings(strix-serve-ready-warm-tests)
    add_test(NAME strix-serve-ready-warm-tests COMMAND strix-serve-ready-warm-tests)
    set_tests_properties(strix-serve-ready-warm-tests PROPERTIES LABELS "cpu" TIMEOUT 30)
    add_executable(strix-weight-data-tests tests/weight_data_tests.cpp)
    target_link_libraries(strix-weight-data-tests PRIVATE strix-weight strix_model_description)
    strix_target_warnings(strix-weight-data-tests)
    add_test(NAME strix-weight-data-tests COMMAND strix-weight-data-tests)
    set_tests_properties(strix-weight-data-tests PROPERTIES LABELS "cpu" TIMEOUT 30)
endif()
include(cmake/StrixSupport.cmake)
include(cmake/StrixVulkan.cmake)
include(cmake/StrixMetal.cmake)

add_library(strix_qwen_model_description STATIC
    src/qwen_model_description.cpp src/model_contract.cpp src/gguf_reader.cpp
    src/model_graph/qwen_adapter.cpp src/execution_plan.cpp)
target_link_libraries(strix_qwen_model_description PUBLIC strix_model_description strix_model_graph)
strix_target_warnings(strix_qwen_model_description)
add_executable(strix-model-describe apps/strix-model-describe.cpp)
target_link_libraries(strix-model-describe PRIVATE strix_qwen_model_description)
strix_target_warnings(strix-model-describe)

add_executable(strix-inspect-gguf apps/inspect_gguf_main.cpp)
target_link_libraries(strix-inspect-gguf PRIVATE strix_core)
strix_target_warnings(strix-inspect-gguf)
# Split-pack header check against the shared tensor naming map (inspect a partial download / verify a complete one).
if(NOT TARGET strix-gguf-pack-check)
    add_executable(strix-gguf-pack-check apps/gguf_pack_check_main.cpp)
    target_link_libraries(strix-gguf-pack-check PRIVATE strix-weight)
    strix_target_warnings(strix-gguf-pack-check)
endif()

# Hy4-flash host reference (CPU oracle): the declared arithmetic of src/hy4/ref/hy4_host_ref.hpp over the pack's tensors.
# It calls the shared host references (hyper-connection, group indexer, RoPE, SwiGLU, route) where they compute its bits.
add_library(strix_hy4_ref STATIC src/hy4/ref/hy4_host_ref.cpp src/attn/group_indexer_ref.cpp)
target_include_directories(strix_hy4_ref PUBLIC include src)
target_compile_features(strix_hy4_ref PUBLIC cxx_std_20)
target_link_libraries(strix_hy4_ref PUBLIC strix_weight_archive strix_hc strix_hy4_engram Threads::Threads)
if(NOT MSVC)
    target_compile_options(strix_hy4_ref PRIVATE -fno-fast-math -ffp-contract=off)
endif()
strix_target_warnings(strix_hy4_ref)
# The oracle on the real pack: prompt ids + greedy ids, top-K and logits digests per position (device identity receipts).
add_executable(strix-iu4-gptq tools/iu4_gptq.cpp src/gguf_reader.cpp)
target_include_directories(strix-iu4-gptq PRIVATE src include)
target_link_libraries(strix-iu4-gptq PRIVATE strix_core Threads::Threads)
strix_target_warnings(strix-iu4-gptq)
add_executable(strix-hy4-ref apps/hy4_ref_main.cpp)
target_link_libraries(strix-hy4-ref PRIVATE strix_hy4_ref)
include(cmake/StrixIntelHy4.cmake)
strix_target_warnings(strix-hy4-ref)
# DFly2 drafter tools on the oracle: target-state taps of a greedy run (the drafter's KV-share / hidden inputs).
add_library(strix_hy4_dfly_ref STATIC src/hy4/ref/hy4_dfly_ref.cpp src/hy4/ref/hy4_dfly_pack.cpp)
target_link_libraries(strix_hy4_dfly_ref PUBLIC strix_hy4_ref)
strix_target_warnings(strix_hy4_dfly_ref)
add_executable(strix-hy4-dfly apps/hy4_dfly_main.cpp)
target_link_libraries(strix-hy4-dfly PRIVATE strix_hy4_dfly_ref)
strix_target_warnings(strix-hy4-dfly)

# Host-only serving front end (no GPU): JSON, tokenizer, chat template, HTTP and the API mapping.
include(cmake/StrixServeSources.cmake)
strix_serve_frontend_sources(_serve_frontend)
add_library(strix_serve STATIC
    ${_serve_frontend}
    src/serve/prompt_stream.cpp
    src/serve/glm_chat.cpp
    src/serve/chat_template_kit.cpp
    src/serve/hy4_chat.cpp
    src/serve/inkling2_chat.cpp
    src/serve/ernie_chat.cpp
    src/serve/serial_generation_cli.cpp
    src/serve/qgate_runner.cpp
    src/core/sha256.cpp
    src/serve/file_key.cpp
)
target_include_directories(strix_serve PUBLIC include PRIVATE src/serve src)
target_compile_features(strix_serve PUBLIC cxx_std_20)
target_link_libraries(strix_serve PUBLIC Threads::Threads strix_core strix_serve_json strix_power)
if(WIN32)
    target_link_libraries(strix_serve PUBLIC ws2_32)
endif()
strix_target_warnings(strix_serve)

option(STRIX_SERVE_HOST_PCH "Precompile standard C++ headers for strix_serve" OFF)
if(STRIX_SERVE_HOST_PCH)
    target_precompile_headers(strix_serve PRIVATE
        <algorithm> <array> <chrono> <cstdint> <memory> <optional> <span>
        <string> <string_view> <unordered_map> <utility> <vector>)
endif()

if(BUILD_TESTING AND TARGET strix_inkling2_mini_checkpoint)
    add_executable(inkling2-mini-tokenizer-test tests/inkling2/mini_tokenizer_test.cpp)
    target_include_directories(inkling2-mini-tokenizer-test PRIVATE src)
    target_link_libraries(inkling2-mini-tokenizer-test PRIVATE strix_serve)
    strix_target_warnings(inkling2-mini-tokenizer-test)
    if(MSVC)
        target_compile_options(inkling2-mini-tokenizer-test PRIVATE /utf-8)
    endif()
    set(STRIX_INKLING2_TOKENIZER_JSON "" CACHE FILEPATH "Optional official Inkling 2 Mini tokenizer.json for fixture checks")
    add_test(NAME inkling2-mini-tokenizer COMMAND inkling2-mini-tokenizer-test ${STRIX_INKLING2_TOKENIZER_JSON})
    add_executable(inkling2-mini-chat-test tests/inkling2/mini_chat_test.cpp)
    target_link_libraries(inkling2-mini-chat-test PRIVATE strix_serve)
    strix_target_warnings(inkling2-mini-chat-test)
    add_test(NAME inkling2-mini-chat COMMAND inkling2-mini-chat-test)
    set_tests_properties(inkling2-mini-tokenizer inkling2-mini-chat PROPERTIES LABELS "cpu;inkling2")
endif()
strix_session_add_runtime()
include(cmake/StrixQwenServe.cmake)

# Example family for docs/adding-an-engine.md: served by the shared shell with the CPU reference backend.
# GLM request ownership on the shared session runtime (host-only code: one closure for the server and its fixtures)
add_library(strix_glm_session_owner STATIC src/glm/serve/glm_session_owner.cpp)
target_include_directories(strix_glm_session_owner PUBLIC src)
target_link_libraries(strix_glm_session_owner PUBLIC strix_session_owner)
strix_target_warnings(strix_glm_session_owner)
# strix-skeleton-serve is defined with strix-serve in cmake/StrixSession.cmake (every build mode).
if(BUILD_TESTING)
    add_executable(skeleton_engine_tests tests/skeleton_engine_tests.cpp)
    target_link_libraries(skeleton_engine_tests PRIVATE strix_session_shell)
    strix_target_warnings(skeleton_engine_tests)
    add_test(NAME skeleton_engine COMMAND skeleton_engine_tests "${CMAKE_CURRENT_SOURCE_DIR}/examples/skeleton_engine")
    set_tests_properties(skeleton_engine PROPERTIES LABELS "cpu;session" TIMEOUT 30)
endif()

add_executable(strix-tokenize apps/tokenize_main.cpp)
target_link_libraries(strix-tokenize PRIVATE strix_serve)
strix_target_warnings(strix-tokenize)

add_executable(strix-mtp-manifest-audit apps/mtp_manifest_audit_main.cpp)
target_link_libraries(strix-mtp-manifest-audit PRIVATE strix_core)
strix_target_warnings(strix-mtp-manifest-audit)

# These clients compile JSON with the core's usage requirements. The standalone
# strix_serve_json library keeps its separate, narrower contract.
add_library(strix_assets_json OBJECT src/serve/json.cpp)
target_link_libraries(strix_assets_json PRIVATE strix_core)
strix_target_warnings(strix_assets_json)
add_library(strix_assets STATIC src/asset_manifest.cpp $<TARGET_OBJECTS:strix_assets_json>)
target_link_libraries(strix_assets PUBLIC strix_core)
strix_target_warnings(strix_assets)
add_executable(strix-model-manifest apps/model_manifest_main.cpp)
add_executable(strix-gsq-content-identity lab/gsq/content_identity.cpp)
target_link_libraries(strix-gsq-content-identity PRIVATE strix_core)
target_link_libraries(strix-model-manifest PRIVATE strix_assets)
strix_target_warnings(strix-model-manifest)

add_executable(strix-platform-probe apps/platform_probe_main.cpp)
target_link_libraries(strix-platform-probe PRIVATE strix_core)
strix_target_warnings(strix-platform-probe)

add_executable(strix-validate-serial-reference apps/serial_decode_reference_main.cpp)
target_link_libraries(strix-validate-serial-reference PRIVATE strix_core)
strix_target_warnings(strix-validate-serial-reference)

add_executable(strix-audit-execution-tensors apps/execution_tensor_audit_main.cpp)
target_link_libraries(strix-audit-execution-tensors PRIVATE strix_core)
strix_target_warnings(strix-audit-execution-tensors)

if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    add_library(strix_observe_driver OBJECT lab/direct_gpu_stream/observe_driver.cpp)
    target_link_libraries(strix_observe_driver PRIVATE strix_core)
    strix_target_warnings(strix_observe_driver)
    add_executable(strix-direct-gpu-observe-driver
        lab/direct_gpu_stream/observe_main.cpp $<TARGET_OBJECTS:strix_observe_driver>)
    target_link_libraries(strix-direct-gpu-observe-driver PRIVATE strix_core)
    strix_target_warnings(strix-direct-gpu-observe-driver)
endif()

if(BUILD_TESTING OR STRIX_ENABLE_HIP_RUNTIME)
    add_library(strix_q4k_a8_contract STATIC src/moe_q4k_a8_contract.cpp src/moe_a8_down_contract.cpp)
    target_include_directories(strix_q4k_a8_contract PUBLIC include PRIVATE src)
    target_compile_features(strix_q4k_a8_contract PUBLIC cxx_std_20)
    strix_target_warnings(strix_q4k_a8_contract)
    if(MSVC)
        target_compile_options(strix_q4k_a8_contract PRIVATE /fp:strict)
    else()
        target_compile_options(strix_q4k_a8_contract PRIVATE -fno-fast-math -ffp-contract=off)
    endif()
endif()
if(BUILD_TESTING)
    # Low-precision common contract (include/strix/lowprec): formats, capability table, resolver, KV read
    # geometry. The CPU oracle (strict FP) is the reference every backend body is compared against.
    add_library(strix_lowprec_ref STATIC src/cpu/lowprec_ref.cpp)
    target_include_directories(strix_lowprec_ref PUBLIC include src)
    target_link_libraries(strix_lowprec_ref PUBLIC strix_q4k_a8_contract strix-weight)
    target_compile_features(strix_lowprec_ref PUBLIC cxx_std_20)
    strix_target_warnings(strix_lowprec_ref)
    foreach(_lp_test lowprec-contract lowprec-reference kv-q-read-contract)
        if(_lp_test STREQUAL "kv-q-read-contract")
            set(_lp_src tests/attn_core/kv_q_read_contract_tests.cpp)
        else()
            string(REPLACE "-" "_" _lp_src "${_lp_test}")
            set(_lp_src tests/${_lp_src}_tests.cpp)
        endif()
        add_executable(strix-${_lp_test}-tests ${_lp_src})
        target_include_directories(strix-${_lp_test}-tests PRIVATE include src)
        target_link_libraries(strix-${_lp_test}-tests PRIVATE strix_lowprec_ref)
        strix_target_warnings(strix-${_lp_test}-tests)
        add_test(NAME strix-${_lp_test}-tests COMMAND strix-${_lp_test}-tests)
        set_tests_properties(strix-${_lp_test}-tests PROPERTIES LABELS "cpu;lowprec;exactness" TIMEOUT 60)
    endforeach()
    foreach(_lp_target strix_lowprec_ref strix-lowprec-contract-tests strix-lowprec-reference-tests
            strix-kv-q-read-contract-tests)
        if(MSVC)
            target_compile_options(${_lp_target} PRIVATE /fp:strict)
        else()
            target_compile_options(${_lp_target} PRIVATE -fno-fast-math -ffp-contract=off)
        endif()
    endforeach()
    add_executable(strix-q4-kv-prelude-tests tests/attn_core/q4_kv_prelude_tests.cpp)
    target_include_directories(strix-q4-kv-prelude-tests PRIVATE include src)
    target_compile_features(strix-q4-kv-prelude-tests PRIVATE cxx_std_20)
    strix_target_warnings(strix-q4-kv-prelude-tests)
    add_test(NAME strix-q4-kv-prelude-tests COMMAND strix-q4-kv-prelude-tests)
    add_executable(strix-relu-score-interval-tests tests/attn_core/relu_score_interval_tests.cpp)
    target_include_directories(strix-relu-score-interval-tests PRIVATE src include)
    target_compile_features(strix-relu-score-interval-tests PRIVATE cxx_std_20)
    strix_target_warnings(strix-relu-score-interval-tests)
    if(MSVC)
        target_compile_options(strix-relu-score-interval-tests PRIVATE /fp:strict)
    else()
        target_compile_options(strix-relu-score-interval-tests PRIVATE -fno-fast-math -ffp-contract=off)
    endif()
    add_test(NAME strix-relu-score-interval-tests COMMAND strix-relu-score-interval-tests)
    add_executable(strix-model-description-tests tests/model_description_tests.cpp)
    add_executable(strix-decode-head-rows-tests tests/decode_head_rows_tests.cpp)
    target_compile_features(strix-decode-head-rows-tests PRIVATE cxx_std_20)
    target_include_directories(strix-decode-head-rows-tests PRIVATE include)
    strix_target_warnings(strix-decode-head-rows-tests)
    add_test(NAME strix-decode-head-rows-tests COMMAND strix-decode-head-rows-tests)
    add_executable(strix-lm-head-rows-form-tests tests/lm_head_rows_form_tests.cpp)
    target_compile_features(strix-lm-head-rows-form-tests PRIVATE cxx_std_20)
    target_include_directories(strix-lm-head-rows-form-tests PRIVATE include)
    strix_target_warnings(strix-lm-head-rows-form-tests)
    add_test(NAME strix-lm-head-rows-form-tests COMMAND strix-lm-head-rows-form-tests)
    add_executable(strix-norm-reference-tests tests/norm_reference_tests.cpp)
    target_compile_features(strix-norm-reference-tests PRIVATE cxx_std_20)
    target_include_directories(strix-norm-reference-tests PRIVATE include)
    strix_target_warnings(strix-norm-reference-tests)
    if(MSVC)
        target_compile_options(strix-norm-reference-tests PRIVATE /fp:strict)
    else()
        target_compile_options(strix-norm-reference-tests PRIVATE -fno-fast-math -ffp-contract=off)
    endif()
    add_test(NAME strix-norm-reference-tests COMMAND strix-norm-reference-tests)
    # Shared norm numeric traits (src/ops/norm/norm_numeric_traits.hpp): wave-chunk order, square form, correctly rounded rsqrt.
    add_executable(strix-norm-numeric-traits-tests tests/norm_numeric_traits_tests.cpp)
    target_compile_features(strix-norm-numeric-traits-tests PRIVATE cxx_std_20)
    target_include_directories(strix-norm-numeric-traits-tests PRIVATE include)
    strix_target_warnings(strix-norm-numeric-traits-tests)
    if(MSVC)
        target_compile_options(strix-norm-numeric-traits-tests PRIVATE /fp:strict)
    else()
        target_compile_options(strix-norm-numeric-traits-tests PRIVATE -fno-fast-math -ffp-contract=off)
    endif()
    add_test(NAME strix-norm-numeric-traits-tests COMMAND strix-norm-numeric-traits-tests)
    add_executable(strix-declared-exp-forms-tests tests/declared_exp_forms_tests.cpp)
    target_compile_features(strix-declared-exp-forms-tests PRIVATE cxx_std_20)
    target_include_directories(strix-declared-exp-forms-tests PRIVATE include)
    strix_target_warnings(strix-declared-exp-forms-tests)
    if(MSVC)
        target_compile_options(strix-declared-exp-forms-tests PRIVATE /fp:precise /fp:contract)
    else()
        target_compile_options(strix-declared-exp-forms-tests PRIVATE -frounding-math -ffp-contract=fast)
    endif()
    add_test(NAME strix-declared-exp-forms-tests COMMAND strix-declared-exp-forms-tests)
    # Shared RoPE / gated elementwise ops (src/ops/rope, src/ops/glu): host contract vs the lifted DS41 forms and the BF16-table form.
    add_executable(strix-ops-rope-glu-host-tests tests/ops_rope_glu_host_tests.cpp)
    target_compile_features(strix-ops-rope-glu-host-tests PRIVATE cxx_std_20)
    target_include_directories(strix-ops-rope-glu-host-tests PRIVATE include src)
    strix_target_warnings(strix-ops-rope-glu-host-tests)
    if(MSVC)
        target_compile_options(strix-ops-rope-glu-host-tests PRIVATE /fp:strict)
    else()
        target_compile_options(strix-ops-rope-glu-host-tests PRIVATE -fno-fast-math -ffp-contract=off)
    endif()
    add_test(NAME strix-ops-rope-glu-host-tests COMMAND strix-ops-rope-glu-host-tests)

    add_executable(strix-hip-decode-small-ops-tests tests/exec/hip_decode_small_ops_tests.cpp)
    target_compile_features(strix-hip-decode-small-ops-tests PRIVATE cxx_std_20)
    target_include_directories(strix-hip-decode-small-ops-tests PRIVATE include src)
    strix_target_warnings(strix-hip-decode-small-ops-tests)
    if(MSVC)
        target_compile_options(strix-hip-decode-small-ops-tests PRIVATE /fp:strict)
    else()
        target_compile_options(strix-hip-decode-small-ops-tests PRIVATE -fno-fast-math -ffp-contract=off)
    endif()
    add_test(NAME strix-hip-decode-small-ops-tests COMMAND strix-hip-decode-small-ops-tests)
    add_test(NAME strix-hip-decode-small-ops-default
             COMMAND ${CMAKE_COMMAND} -E env --unset=STRIX_HIP_DECODE_SMALL_OPS
                     $<TARGET_FILE:strix-hip-decode-small-ops-tests> on)
    add_test(NAME strix-hip-decode-small-ops-off
             COMMAND ${CMAKE_COMMAND} -E env STRIX_HIP_DECODE_SMALL_OPS=0
                     $<TARGET_FILE:strix-hip-decode-small-ops-tests> off)
    # Shared F9 recurrence (src/ops/recur): gated delta step policies, KDA per-key-channel gate vs its transcription.
    add_executable(strix-recur-gated-delta-tests tests/recur_gated_delta_tests.cpp)
    target_compile_features(strix-recur-gated-delta-tests PRIVATE cxx_std_20)
    target_include_directories(strix-recur-gated-delta-tests PRIVATE include src)
    strix_target_warnings(strix-recur-gated-delta-tests)
    if(MSVC)
        target_compile_options(strix-recur-gated-delta-tests PRIVATE /fp:strict)
    else()
        target_compile_options(strix-recur-gated-delta-tests PRIVATE -ffp-contract=off -fno-fast-math)
    endif()
    if(MSVC)
        target_compile_options(strix-recur-gated-delta-tests PRIVATE /fp:strict)
    else()
        target_compile_options(strix-recur-gated-delta-tests PRIVATE -fno-fast-math -ffp-contract=off)
    endif()
    add_test(NAME strix-recur-gated-delta-tests COMMAND strix-recur-gated-delta-tests)
    # Shared F9 gate prologue and F7 coded-history short conv decode form vs the former GDN prologue text.
    add_executable(strix-recur-gdn-core-grid-tests tests/recur_gdn_core_grid_tests.cpp)
    target_compile_features(strix-recur-gdn-core-grid-tests PRIVATE cxx_std_20)
    target_include_directories(strix-recur-gdn-core-grid-tests PRIVATE include src)
    strix_target_warnings(strix-recur-gdn-core-grid-tests)
    add_test(NAME strix-recur-gdn-core-grid-tests COMMAND strix-recur-gdn-core-grid-tests)
    add_executable(strix-recur-gdn-prologue-tests tests/recur_gdn_prologue_tests.cpp)
    target_compile_features(strix-recur-gdn-prologue-tests PRIVATE cxx_std_20)
    target_include_directories(strix-recur-gdn-prologue-tests PRIVATE include src)
    strix_target_warnings(strix-recur-gdn-prologue-tests)
    if(MSVC)
        target_compile_options(strix-recur-gdn-prologue-tests PRIVATE /fp:strict)
    else()
        target_compile_options(strix-recur-gdn-prologue-tests PRIVATE -ffp-contract=off -fno-fast-math)
    endif()
    if(MSVC)
        target_compile_options(strix-recur-gdn-prologue-tests PRIVATE /fp:strict)
    else()
        target_compile_options(strix-recur-gdn-prologue-tests PRIVATE -fno-fast-math -ffp-contract=off)
    endif()
    add_test(NAME strix-recur-gdn-prologue-tests COMMAND strix-recur-gdn-prologue-tests)
    # Shared F9 gated delta window form: host emulation of its trees and deferred commit vs the serial reference.
    add_executable(strix-recur-gdn-row-span-tests tests/recur_gdn_row_span_tests.cpp)
    target_compile_features(strix-recur-gdn-row-span-tests PRIVATE cxx_std_20)
    target_include_directories(strix-recur-gdn-row-span-tests PRIVATE include src)
    strix_target_warnings(strix-recur-gdn-row-span-tests)
    if(MSVC)
        target_compile_options(strix-recur-gdn-row-span-tests PRIVATE /fp:strict)
    else()
        target_compile_options(strix-recur-gdn-row-span-tests PRIVATE -fno-fast-math -ffp-contract=off)
    endif()
    add_test(NAME strix-recur-gdn-row-span-tests COMMAND strix-recur-gdn-row-span-tests)
    # Shared F9 gated delta: output-norm prologue, multi-span persistent commit and state rounding cadence (host oracles).
    foreach(recur_test IN ITEMS out-prologue commit-span state-cadence)
        string(REPLACE "-" "_" recur_source ${recur_test})
        add_executable(strix-recur-gdn-${recur_test}-tests tests/recur_gdn_${recur_source}_tests.cpp)
        target_compile_features(strix-recur-gdn-${recur_test}-tests PRIVATE cxx_std_20)
        target_include_directories(strix-recur-gdn-${recur_test}-tests PRIVATE include src)
        strix_target_warnings(strix-recur-gdn-${recur_test}-tests)
        if(MSVC)
            target_compile_options(strix-recur-gdn-${recur_test}-tests PRIVATE /fp:strict)
        else()
            target_compile_options(strix-recur-gdn-${recur_test}-tests PRIVATE -fno-fast-math -ffp-contract=off)
        endif()
        add_test(NAME strix-recur-gdn-${recur_test}-tests COMMAND strix-recur-gdn-${recur_test}-tests)
    endforeach()
    add_executable(strix-qwen-model-graph-tests tests/qwen_model_graph_tests.cpp)
    target_link_libraries(strix-qwen-model-graph-tests PRIVATE strix_qwen_model_description)
    strix_target_warnings(strix-qwen-model-graph-tests)
    add_test(NAME strix-qwen-model-graph-tests COMMAND strix-qwen-model-graph-tests
        "${CMAKE_CURRENT_SOURCE_DIR}/models/qwen3.8-flash-next.toml")
    set_tests_properties(strix-qwen-model-graph-tests PROPERTIES LABELS "cpu;model" TIMEOUT 30)
    target_link_libraries(strix-model-description-tests PRIVATE strix_qwen_model_description)
    if(MSVC)
        target_compile_definitions(strix-model-description-tests PRIVATE _CRT_SECURE_NO_WARNINGS)
    endif()
    strix_target_warnings(strix-model-description-tests)
    add_test(NAME strix-model-description-tests COMMAND strix-model-description-tests
        "${CMAKE_CURRENT_SOURCE_DIR}/models/qwen3.8-flash-next.toml")
    set_tests_properties(strix-model-description-tests PROPERTIES LABELS "cpu;model" TIMEOUT 30)

    add_executable(strix-qwen-described-contract-tests tests/qwen_described_contract_tests.cpp)
    target_link_libraries(strix-qwen-described-contract-tests PRIVATE strix_qwen_model_description strix_model_registry)
    strix_target_warnings(strix-qwen-described-contract-tests)
    add_test(NAME strix-qwen-described-contract-tests COMMAND strix-qwen-described-contract-tests
        "${CMAKE_CURRENT_SOURCE_DIR}")
    set_tests_properties(strix-qwen-described-contract-tests PROPERTIES LABELS "cpu;model" TIMEOUT 30)

    add_executable(strix-gdn-dims-trait-tests tests/gdn_dims_trait_tests.cpp)
    target_link_libraries(strix-gdn-dims-trait-tests PRIVATE strix_qwen_model_description)
    strix_target_warnings(strix-gdn-dims-trait-tests)
    add_test(NAME strix-gdn-dims-trait-tests COMMAND strix-gdn-dims-trait-tests)
    set_tests_properties(strix-gdn-dims-trait-tests PROPERTIES LABELS "cpu;model" TIMEOUT 30)

    add_executable(strix-projection-role-policy-tests tests/projection_role_policy_tests.cpp)
    target_link_libraries(strix-projection-role-policy-tests PRIVATE strix_qwen_model_description)
    strix_target_warnings(strix-projection-role-policy-tests)
    add_test(NAME strix-projection-role-policy-tests COMMAND strix-projection-role-policy-tests)
    set_tests_properties(strix-projection-role-policy-tests PROPERTIES LABELS "cpu;model" TIMEOUT 30)

    add_executable(strix-model-registry-tests tests/model_registry_tests.cpp)
    target_link_libraries(strix-model-registry-tests PRIVATE strix_model_registry)
    strix_target_warnings(strix-model-registry-tests)
    add_test(NAME strix-model-registry-tests COMMAND strix-model-registry-tests "${CMAKE_CURRENT_SOURCE_DIR}")
    set_tests_properties(strix-model-registry-tests PROPERTIES LABELS "cpu;model" TIMEOUT 30)

    add_executable(strix-mxfp4-decode-tests tests/weight/mxfp4_decode_tests.cpp)
    add_executable(strix-head-rms-reference-tests tests/head_rms_reference_tests.cpp)
    foreach(test_target IN ITEMS strix-mxfp4-decode-tests strix-head-rms-reference-tests)
        target_link_libraries(${test_target} PRIVATE strix_model_data)
        strix_target_warnings(${test_target})
        add_test(NAME ${test_target} COMMAND ${test_target})
        set_tests_properties(${test_target} PROPERTIES LABELS "cpu" TIMEOUT 30)
    endforeach()

    add_executable(strix-spec-drafting-tests tests/spec_drafting_tests.cpp)
    target_link_libraries(strix-spec-drafting-tests PRIVATE strix_spec)
    strix_target_warnings(strix-spec-drafting-tests)
    add_test(NAME strix-spec-drafting-tests COMMAND strix-spec-drafting-tests)

    add_executable(strix-spec-dual-sam-tests tests/spec_dual_sam_tests.cpp)
    target_link_libraries(strix-spec-dual-sam-tests PRIVATE strix_spec)
    strix_target_warnings(strix-spec-dual-sam-tests)
    add_test(NAME strix-spec-dual-sam-tests COMMAND strix-spec-dual-sam-tests)
    add_executable(strix-spec-priced-exploration-test tests/spec_priced_exploration_test.cpp)
    target_link_libraries(strix-spec-priced-exploration-test PRIVATE strix_spec)
    strix_target_warnings(strix-spec-priced-exploration-test)
    add_test(NAME strix-spec-priced-exploration-test COMMAND strix-spec-priced-exploration-test)
    add_executable(strix-spec-frozen-bar-test tests/spec_frozen_bar_test.cpp)
    target_link_libraries(strix-spec-frozen-bar-test PRIVATE strix_spec)
    strix_target_warnings(strix-spec-frozen-bar-test)
    add_test(NAME strix-spec-frozen-bar-test COMMAND strix-spec-frozen-bar-test)
    add_executable(strix-spec-block-drafter-tests tests/spec_block_drafter_tests.cpp)
    target_link_libraries(strix-spec-block-drafter-tests PRIVATE strix_spec)
    strix_target_warnings(strix-spec-block-drafter-tests)
    add_test(NAME strix-spec-block-drafter-tests COMMAND strix-spec-block-drafter-tests)
    add_executable(strix-spec-arm-selector-tests tests/spec_arm_selector_tests.cpp)
    target_link_libraries(strix-spec-arm-selector-tests PRIVATE strix_spec)
    strix_target_warnings(strix-spec-arm-selector-tests)
    add_test(NAME strix-spec-arm-selector-tests COMMAND strix-spec-arm-selector-tests)
    add_executable(strix-spec-drafter-source-tests tests/spec_drafter_source_tests.cpp)
    target_link_libraries(strix-spec-drafter-source-tests PRIVATE strix_spec)
    strix_target_warnings(strix-spec-drafter-source-tests)
    add_test(NAME strix-spec-drafter-source-tests COMMAND strix-spec-drafter-source-tests)
    add_executable(strix-spec-frozen-costs-test tests/spec_frozen_costs_test.cpp)
    target_link_libraries(strix-spec-frozen-costs-test PRIVATE strix_core strix_spec)
    strix_target_warnings(strix-spec-frozen-costs-test)
    add_test(NAME strix-spec-frozen-costs-test COMMAND strix-spec-frozen-costs-test)

    add_executable(strix-spec-sampled-rows-tests tests/spec_sampled_rows_tests.cpp)
    target_link_libraries(strix-spec-sampled-rows-tests PRIVATE strix_core strix_spec)
    strix_target_warnings(strix-spec-sampled-rows-tests)
    add_test(NAME strix-spec-sampled-rows-tests COMMAND strix-spec-sampled-rows-tests)
    add_executable(strix-spec-lagged-commit-tests tests/spec_lagged_commit_tests.cpp)
    target_include_directories(strix-spec-lagged-commit-tests PRIVATE include)
    target_compile_features(strix-spec-lagged-commit-tests PRIVATE cxx_std_20)
    strix_target_warnings(strix-spec-lagged-commit-tests)
    add_test(NAME strix-spec-lagged-commit-tests COMMAND strix-spec-lagged-commit-tests)
    add_executable(strix-device-epoch-tests tests/device_epoch_tests.cpp)
    target_include_directories(strix-device-epoch-tests PRIVATE include)
    target_compile_features(strix-device-epoch-tests PRIVATE cxx_std_20)
    strix_target_warnings(strix-device-epoch-tests)
    add_test(NAME strix-device-epoch-tests COMMAND strix-device-epoch-tests)
    set_tests_properties(strix-device-epoch-tests PROPERTIES LABELS "cpu")
    add_executable(strix-mtp-history-copy-tests tests/mtp_history_copy_tests.cpp)
    target_include_directories(strix-mtp-history-copy-tests PRIVATE include)
    target_compile_features(strix-mtp-history-copy-tests PRIVATE cxx_std_20)
    strix_target_warnings(strix-mtp-history-copy-tests)
    add_test(NAME strix-mtp-history-copy-tests COMMAND strix-mtp-history-copy-tests)
    set_tests_properties(strix-mtp-history-copy-tests PROPERTIES LABELS "cpu")
    # 64-token block-tiled paged KV + index pool (strix/session/paged_kv_pool.hpp, attn_core/paged_kv_block_tiled.hpp):
    # layout bytes, addressing, BF16 / FP16 / int8 round trips, incremental index sealing, lifecycle, cohort budget.
    add_executable(strix-paged-kv-pool-tests tests/paged_kv_pool_tests.cpp)
    target_include_directories(strix-paged-kv-pool-tests PRIVATE include src)
    target_compile_features(strix-paged-kv-pool-tests PRIVATE cxx_std_20)
    strix_target_warnings(strix-paged-kv-pool-tests)
    add_test(NAME strix-paged-kv-pool-tests COMMAND strix-paged-kv-pool-tests)
    set_tests_properties(strix-paged-kv-pool-tests PROPERTIES LABELS "cpu;session;exactness")
    # KV source trait of the selected-key flash prefill attend (attn_core/selected_flash_kv_tiled.hpp): the per-call
    # block-tiled image is a paged layer image, BF16 V stages the row source's tiles bit for bit, FP16 V differs only
    # outside the binary16 normals.
    add_executable(strix-selected-flash-kv-tiled-tests tests/selected_flash_kv_tiled_tests.cpp)
    target_include_directories(strix-selected-flash-kv-tiled-tests PRIVATE include src)
    target_compile_features(strix-selected-flash-kv-tiled-tests PRIVATE cxx_std_20)
    strix_target_warnings(strix-selected-flash-kv-tiled-tests)
    add_test(NAME strix-selected-flash-kv-tiled-tests COMMAND strix-selected-flash-kv-tiled-tests)
    set_tests_properties(strix-selected-flash-kv-tiled-tests PROPERTIES LABELS "cpu;session;exactness")
    # Hybrid sink + recent BF16 / int8-middle page policy of the paged KV pool (strix/session/paged_kv_hybrid_pool.hpp,
    # attn_core/paged_kv_hybrid.hpp): window arithmetic, page / byte budget, demotion, draft rollback, rewind, value range.
    add_executable(strix-paged-kv-hybrid-tests tests/paged_kv_hybrid_tests.cpp)
    target_include_directories(strix-paged-kv-hybrid-tests PRIVATE include src)
    target_compile_features(strix-paged-kv-hybrid-tests PRIVATE cxx_std_20)
    strix_target_warnings(strix-paged-kv-hybrid-tests)
    add_test(NAME strix-paged-kv-hybrid-tests COMMAND strix-paged-kv-hybrid-tests)
    set_tests_properties(strix-paged-kv-hybrid-tests PROPERTIES LABELS "cpu;session")
    # Paged-history trigram lookup drafter (strix/spec/lookup/device_paged_lookup.hpp): query vs exhaustive scan and
    # set model, copy bounds, lane retirement, 1 Mi-token histories.
    add_executable(strix-device-paged-lookup-tests tests/device_paged_lookup_tests.cpp)
    target_include_directories(strix-device-paged-lookup-tests PRIVATE include src)
    target_compile_features(strix-device-paged-lookup-tests PRIVATE cxx_std_20)
    strix_target_warnings(strix-device-paged-lookup-tests)
    add_test(NAME strix-device-paged-lookup-tests COMMAND strix-device-paged-lookup-tests)
    set_tests_properties(strix-device-paged-lookup-tests PROPERTIES LABELS "cpu;spec;exactness")
    # Engine binding of the paged KV pool and the paged trigram lookup (strix/paged_levers.hpp,
    # strix/attn_core/paged_kv_engine_adapter.hpp, strix/spec/lookup/paged_lookup_engine_adapter.hpp): switches and tier
    # gates, slot lifecycle, lane retirement, and the end-to-end scenario for every bound mode with the lookup on and off.
    add_executable(strix-paged-engine-binding-tests tests/paged_engine_binding_tests.cpp)
    target_include_directories(strix-paged-engine-binding-tests PRIVATE include src tests)
    target_link_libraries(strix-paged-engine-binding-tests PRIVATE strix_levers_registry)
    target_compile_features(strix-paged-engine-binding-tests PRIVATE cxx_std_20)
    strix_target_warnings(strix-paged-engine-binding-tests)
    add_test(NAME strix-paged-engine-binding-tests COMMAND strix-paged-engine-binding-tests)
    set_tests_properties(strix-paged-engine-binding-tests PROPERTIES LABELS "cpu;session;spec;exactness")
    # The decode binding of the paged lookup (strix/spec/lookup/paged_lookup_draft.hpp) over a recording device: every
    # proposal against the host statement, the cohort prefetch, the queued appends, device retirement, rewind.
    add_executable(strix-paged-lookup-draft-tests tests/paged_lookup_draft_tests.cpp)
    target_include_directories(strix-paged-lookup-draft-tests PRIVATE include)
    target_compile_features(strix-paged-lookup-draft-tests PRIVATE cxx_std_20)
    strix_target_warnings(strix-paged-lookup-draft-tests)
    add_test(NAME strix-paged-lookup-draft-tests COMMAND strix-paged-lookup-draft-tests)
    set_tests_properties(strix-paged-lookup-draft-tests PROPERTIES LABELS "cpu;spec;exactness" TIMEOUT 30)
    # Burst depth selector and the block drafter checkpoint contract: the model declarations (specification against
    # the generated constants), the gear / cut rounds, the checkpoint check and the GGUF directory reader.
    foreach(drafter_contract_test IN ITEMS dflash_burst_depth block_drafter_contract)
        string(REPLACE "_" "-" drafter_contract_target "strix-${drafter_contract_test}-tests")
        add_executable(${drafter_contract_target} tests/${drafter_contract_test}_tests.cpp)
        target_link_libraries(${drafter_contract_target} PRIVATE strix_spec_dflash strix_model_description strix_model_data)
        target_compile_definitions(${drafter_contract_target} PRIVATE STRIX_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}")
        strix_target_warnings(${drafter_contract_target})
        add_test(NAME ${drafter_contract_target} COMMAND ${drafter_contract_target})
        set_tests_properties(${drafter_contract_target} PROPERTIES LABELS "cpu;spec;model" TIMEOUT 30)
    endforeach()
    add_executable(strix-spec-device-window-accept-tests tests/spec_device_window_accept_tests.cpp)
    target_include_directories(strix-spec-device-window-accept-tests PRIVATE include)
    target_compile_features(strix-spec-device-window-accept-tests PRIVATE cxx_std_20)
    strix_target_warnings(strix-spec-device-window-accept-tests)
    add_test(NAME strix-spec-device-window-accept-tests COMMAND strix-spec-device-window-accept-tests)
    add_executable(strix-spec-mtp-deferred-default-tests tests/spec_mtp_deferred_default_tests.cpp)
    target_include_directories(strix-spec-mtp-deferred-default-tests PRIVATE include)
    target_compile_features(strix-spec-mtp-deferred-default-tests PRIVATE cxx_std_20)
    strix_target_warnings(strix-spec-mtp-deferred-default-tests)
    add_test(NAME strix-spec-mtp-deferred-default-tests COMMAND strix-spec-mtp-deferred-default-tests)
    add_executable(strix-spec-reply-slots-tests tests/spec_reply_slots_tests.cpp)
    target_include_directories(strix-spec-reply-slots-tests PRIVATE include)
    target_compile_features(strix-spec-reply-slots-tests PRIVATE cxx_std_20)
    strix_target_warnings(strix-spec-reply-slots-tests)
    add_test(NAME strix-spec-reply-slots-tests COMMAND strix-spec-reply-slots-tests)
    add_executable(strix-spec-round-sink-tests tests/spec_round_sink_tests.cpp)
    target_link_libraries(strix-spec-round-sink-tests PRIVATE strix_spec)
    strix_target_warnings(strix-spec-round-sink-tests)
    add_test(NAME strix-spec-round-sink-tests COMMAND strix-spec-round-sink-tests)
    add_executable(strix-spec-device-accept-tests tests/spec_device_accept_tests.cpp)
    target_link_libraries(strix-spec-device-accept-tests PRIVATE strix_core)
    strix_target_warnings(strix-spec-device-accept-tests)
    add_test(NAME strix-spec-device-accept-tests COMMAND strix-spec-device-accept-tests)
    add_executable(strix-moe-cohort-union-body-tests tests/moe_cohort_union_body_tests.cpp)
    target_link_libraries(strix-moe-cohort-union-body-tests PRIVATE strix_core)
    strix_target_warnings(strix-moe-cohort-union-body-tests)
    add_test(NAME strix-moe-cohort-union-body-tests COMMAND strix-moe-cohort-union-body-tests)
    add_executable(strix-spec-commit-tail-tests tests/spec_commit_tail_tests.cpp)
    target_link_libraries(strix-spec-commit-tail-tests PRIVATE strix_spec)
    strix_target_warnings(strix-spec-commit-tail-tests)
    add_test(NAME strix-spec-commit-tail-tests COMMAND strix-spec-commit-tail-tests)
    add_executable(strix-spec-tree-window-tests tests/spec_tree_window_tests.cpp)
    target_link_libraries(strix-spec-tree-window-tests PRIVATE strix_spec)
    strix_target_warnings(strix-spec-tree-window-tests)
    # Host graph oracle: FMA contraction can differ between the serial call and the tree loop on x86,
    # changing one rounded bit before greedy_of hashes it. The production GPU path is tested separately.
    if(MSVC)
        target_compile_options(strix-spec-tree-window-tests PRIVATE /fp:strict)
    else()
        target_compile_options(strix-spec-tree-window-tests PRIVATE -ffp-contract=off -fno-fast-math)
    endif()
    add_test(NAME strix-spec-tree-window-tests COMMAND strix-spec-tree-window-tests)
    add_executable(strix-spec-draft-rows-tests tests/spec_draft_rows_tests.cpp)
    target_link_libraries(strix-spec-draft-rows-tests PRIVATE strix_spec)
    strix_target_warnings(strix-spec-draft-rows-tests)
    add_test(NAME strix-spec-draft-rows-tests COMMAND strix-spec-draft-rows-tests)
    add_executable(strix-qwen35-iu4-draft-head-tests tests/qwen35_iu4_draft_head_tests.cpp)
    target_link_libraries(strix-qwen35-iu4-draft-head-tests PRIVATE strix_spec)
    strix_target_warnings(strix-qwen35-iu4-draft-head-tests)
    add_test(NAME strix-qwen35-iu4-draft-head-tests COMMAND strix-qwen35-iu4-draft-head-tests)
    add_executable(strix-hip-dense-spec-costs-tests tests/hip_dense_spec_costs_tests.cpp)
    target_link_libraries(strix-hip-dense-spec-costs-tests PRIVATE strix_spec)
    strix_target_warnings(strix-hip-dense-spec-costs-tests)
    add_test(NAME strix-hip-dense-spec-costs-tests COMMAND strix-hip-dense-spec-costs-tests)
    add_executable(strix-hip-dense-spec-resolver-tests tests/hip_dense_spec_resolver_tests.cpp)
    target_link_libraries(strix-hip-dense-spec-resolver-tests PRIVATE strix_spec)
    target_compile_definitions(strix-hip-dense-spec-resolver-tests PRIVATE
        STRIX_SPEC_RESOLVER_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}")
    strix_target_warnings(strix-hip-dense-spec-resolver-tests)
    add_test(NAME strix-hip-dense-spec-resolver-tests COMMAND strix-hip-dense-spec-resolver-tests)
    add_executable(strix-core-dense-row-sweeps-tests tests/core_dense_row_sweeps_tests.cpp)
    target_include_directories(strix-core-dense-row-sweeps-tests PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src ${CMAKE_CURRENT_SOURCE_DIR}/include)
    target_compile_features(strix-core-dense-row-sweeps-tests PRIVATE cxx_std_20)
    strix_target_warnings(strix-core-dense-row-sweeps-tests)
    add_test(NAME strix-core-dense-row-sweeps-tests COMMAND strix-core-dense-row-sweeps-tests)
    add_executable(strix-core-window-state-buffers-tests tests/core_window_state_buffers_tests.cpp)
    target_include_directories(strix-core-window-state-buffers-tests PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
    target_compile_features(strix-core-window-state-buffers-tests PRIVATE cxx_std_20)
    strix_target_warnings(strix-core-window-state-buffers-tests)
    add_test(NAME strix-core-window-state-buffers-tests COMMAND strix-core-window-state-buffers-tests)
    add_executable(strix-core-null-perturb-tests tests/core_null_perturb_tests.cpp)
    target_include_directories(strix-core-null-perturb-tests PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
    target_compile_features(strix-core-null-perturb-tests PRIVATE cxx_std_20)
    strix_target_warnings(strix-core-null-perturb-tests)
    add_test(NAME strix-core-null-perturb-tests COMMAND strix-core-null-perturb-tests)
    add_executable(strix-core-iu4-x-pairs-tests tests/core_iu4_x_pairs_tests.cpp)
    target_include_directories(strix-core-iu4-x-pairs-tests PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
    target_compile_features(strix-core-iu4-x-pairs-tests PRIVATE cxx_std_20)
    strix_target_warnings(strix-core-iu4-x-pairs-tests)
    add_test(NAME strix-core-iu4-x-pairs-tests COMMAND strix-core-iu4-x-pairs-tests)
    add_executable(strix-decode-projection-group-tests tests/decode_projection_group_tests.cpp)
    target_include_directories(strix-decode-projection-group-tests PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
    target_compile_features(strix-decode-projection-group-tests PRIVATE cxx_std_20)
    strix_target_warnings(strix-decode-projection-group-tests)
    add_test(NAME strix-decode-projection-group-tests COMMAND strix-decode-projection-group-tests)
    add_executable(strix-moe-slot-merge-tests tests/moe_slot_merge_tests.cpp)
    target_include_directories(strix-moe-slot-merge-tests PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
    target_compile_features(strix-moe-slot-merge-tests PRIVATE cxx_std_20)
    strix_target_warnings(strix-moe-slot-merge-tests)
    add_test(NAME strix-moe-slot-merge-tests COMMAND strix-moe-slot-merge-tests)
    add_executable(strix-decode-weight-sweep-tests tests/decode_weight_sweep_tests.cpp)
    target_include_directories(strix-decode-weight-sweep-tests PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
    target_compile_features(strix-decode-weight-sweep-tests PRIVATE cxx_std_20)
    strix_target_warnings(strix-decode-weight-sweep-tests)
    add_test(NAME strix-decode-weight-sweep-tests COMMAND strix-decode-weight-sweep-tests)
    add_executable(strix-core-dense-iu4-rows-tests tests/core_dense_iu4_rows_tests.cpp)
    target_include_directories(strix-core-dense-iu4-rows-tests PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
    target_compile_features(strix-core-dense-iu4-rows-tests PRIVATE cxx_std_20)
    strix_target_warnings(strix-core-dense-iu4-rows-tests)
    add_test(NAME strix-core-dense-iu4-rows-tests COMMAND strix-core-dense-iu4-rows-tests)
    add_executable(strix-core-iu4r-a8-tests tests/core_iu4r_a8_tests.cpp)
    target_include_directories(strix-core-iu4r-a8-tests PRIVATE src include)
    target_compile_features(strix-core-iu4r-a8-tests PRIVATE cxx_std_20)
    strix_target_warnings(strix-core-iu4r-a8-tests)
    add_test(NAME strix-core-iu4r-a8-tests COMMAND strix-core-iu4r-a8-tests)
    # rot-lut4-g32-v1 / rot-lut6-g32-v1: storage, reference evaluations (lane == tensor schedule) and the calibrated coder.
    add_executable(strix-rot-lut-g32-host-tests tests/rot_lut_g32_host_tests.cpp)
    target_include_directories(strix-rot-lut-g32-host-tests PRIVATE src include)
    target_compile_features(strix-rot-lut-g32-host-tests PRIVATE cxx_std_20)
    target_link_libraries(strix-rot-lut-g32-host-tests PRIVATE Threads::Threads)
    strix_target_warnings(strix-rot-lut-g32-host-tests)
    # The coder's sums choose stored bytes: no floating-point contraction (as the packers).
    target_compile_options(strix-rot-lut-g32-host-tests PRIVATE $<IF:$<CXX_COMPILER_ID:MSVC>,/fp:strict,-ffp-contract=off>)
    add_test(NAME strix-rot-lut-g32-host-tests COMMAND strix-rot-lut-g32-host-tests)
    set_tests_properties(strix-rot-lut-g32-host-tests PROPERTIES LABELS "cpu")
    add_executable(strix-rot-lut325-tests tests/rot_lut325_tests.cpp)
    target_include_directories(strix-rot-lut325-tests PRIVATE src)
    target_link_libraries(strix-rot-lut325-tests PRIVATE strix-weight)
    target_compile_options(strix-rot-lut325-tests PRIVATE $<IF:$<CXX_COMPILER_ID:MSVC>,/fp:strict,-ffp-contract=off>)
    strix_target_warnings(strix-rot-lut325-tests)
    add_test(NAME strix-rot-lut325-tests COMMAND strix-rot-lut325-tests)
    set_tests_properties(strix-rot-lut325-tests PROPERTIES LABELS "cpu")
    add_executable(strix-rot-lut275-tests tests/rot_lut275_tests.cpp)
    target_include_directories(strix-rot-lut275-tests PRIVATE src)
    target_link_libraries(strix-rot-lut275-tests PRIVATE strix-weight)
    target_compile_options(strix-rot-lut275-tests PRIVATE $<IF:$<CXX_COMPILER_ID:MSVC>,/fp:strict,-ffp-contract=off>)
    strix_target_warnings(strix-rot-lut275-tests)
    add_test(NAME strix-rot-lut275-tests COMMAND strix-rot-lut275-tests)
    set_tests_properties(strix-rot-lut275-tests PROPERTIES LABELS "cpu")
    add_executable(strix-rot-lut225-tests tests/rot_lut225_tests.cpp)
    target_include_directories(strix-rot-lut225-tests PRIVATE src)
    target_link_libraries(strix-rot-lut225-tests PRIVATE strix-weight)
    target_compile_options(strix-rot-lut225-tests PRIVATE $<IF:$<CXX_COMPILER_ID:MSVC>,/fp:strict,-ffp-contract=off>)
    strix_target_warnings(strix-rot-lut225-tests)
    add_test(NAME strix-rot-lut225-tests COMMAND strix-rot-lut225-tests)
    set_tests_properties(strix-rot-lut225-tests PROPERTIES LABELS "cpu")
    if(Python3_Interpreter_FOUND)
        add_test(NAME strix-rot-lut325-q4k COMMAND "${Python3_EXECUTABLE}"
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/rot_lut325_q4k.py" "$<TARGET_FILE:strix-rot-lut325-tests>")
        set_tests_properties(strix-rot-lut325-q4k PROPERTIES LABELS "cpu" SKIP_RETURN_CODE 77)
    endif()
    # rot-lut g32 FP16 operand formed in registers (byte-select decode, tier product, RNE) == the LDS (tier, code) table:
    # every entry of both widths (256 / 1,024), every element position, whole tiles, negative controls.
    add_executable(strix-rot-lut-fp16-register-tests tests/rot_lut_fp16_register_tests.cpp)
    target_include_directories(strix-rot-lut-fp16-register-tests PRIVATE src include)
    target_compile_features(strix-rot-lut-fp16-register-tests PRIVATE cxx_std_20)
    strix_target_warnings(strix-rot-lut-fp16-register-tests)
    target_compile_options(strix-rot-lut-fp16-register-tests PRIVATE $<IF:$<CXX_COMPILER_ID:MSVC>,/fp:strict,-ffp-contract=off>)
    add_test(NAME strix-rot-lut-fp16-register-tests COMMAND strix-rot-lut-fp16-register-tests)
    set_tests_properties(strix-rot-lut-fp16-register-tests PROPERTIES LABELS "cpu")
    # Routed-expert prompt rows on a bound rot-lut pack (strix/moe_rot_lut_prompt_plan.hpp): the K64-step weight staging
    # against the format's FP16 table, the rotation headroom of the activation scale, admission, grids, release rule.
    add_executable(strix-moe-rot-lut-prompt-plan-tests tests/moe_rot_lut_prompt_plan_tests.cpp)
    target_include_directories(strix-moe-rot-lut-prompt-plan-tests PRIVATE src include)
    target_compile_features(strix-moe-rot-lut-prompt-plan-tests PRIVATE cxx_std_20)
    strix_target_warnings(strix-moe-rot-lut-prompt-plan-tests)
    target_compile_options(strix-moe-rot-lut-prompt-plan-tests PRIVATE $<IF:$<CXX_COMPILER_ID:MSVC>,/fp:strict,-ffp-contract=off>)
    add_test(NAME strix-moe-rot-lut-prompt-plan-tests COMMAND strix-moe-rot-lut-prompt-plan-tests)
    set_tests_properties(strix-moe-rot-lut-prompt-plan-tests PROPERTIES LABELS "cpu")
    # Exercise host dispatch and scratch reuse without a HIP runtime or a model.
    add_executable(strix-rot-lut-group-host-tests tests/rot_lut_group_host_tests.cpp)
    target_include_directories(strix-rot-lut-group-host-tests PRIVATE tests/stubs/hip_archguard src include)
    target_compile_features(strix-rot-lut-group-host-tests PRIVATE cxx_std_20)
    strix_target_warnings(strix-rot-lut-group-host-tests)
    add_test(NAME strix-rot-lut-group-host-tests COMMAND strix-rot-lut-group-host-tests)
    set_tests_properties(strix-rot-lut-group-host-tests PROPERTIES LABELS "cpu")
    # rot-lut calibration: windowed (bounded-memory) routed-bank moments == the whole-bank moments, coder kernels.
    add_executable(strix-rot-lut-calib-stream-host-tests tests/rot_lut_calib_stream_host_tests.cpp)
    target_include_directories(strix-rot-lut-calib-stream-host-tests PRIVATE src include)
    target_compile_features(strix-rot-lut-calib-stream-host-tests PRIVATE cxx_std_20)
    target_link_libraries(strix-rot-lut-calib-stream-host-tests PRIVATE Threads::Threads)
    strix_target_warnings(strix-rot-lut-calib-stream-host-tests)
    # The coder's sums choose stored bytes: no floating-point contraction (as the packers).
    target_compile_options(strix-rot-lut-calib-stream-host-tests PRIVATE $<IF:$<CXX_COMPILER_ID:MSVC>,/fp:strict,-ffp-contract=off>)
    add_test(NAME strix-rot-lut-calib-stream-host-tests COMMAND strix-rot-lut-calib-stream-host-tests)
    set_tests_properties(strix-rot-lut-calib-stream-host-tests PROPERTIES LABELS "cpu")
    # rot-lut matrices in the shared low-bit pack container: registration, entry rules, coding hook, loader, identity.
    add_executable(strix-rot-lut-pack-host-tests tests/rot_lut_pack_host_tests.cpp)
    target_include_directories(strix-rot-lut-pack-host-tests PRIVATE src include)
    target_link_libraries(strix-rot-lut-pack-host-tests PRIVATE strix-weight Threads::Threads)
    strix_target_warnings(strix-rot-lut-pack-host-tests)
    # The coder's sums choose stored bytes (strix/weight/host_rot_lut_calib.hpp).
    target_compile_options(strix-rot-lut-pack-host-tests PRIVATE $<IF:$<CXX_COMPILER_ID:MSVC>,/fp:strict,-ffp-contract=off>)
    add_test(NAME strix-rot-lut-pack-host-tests COMMAND strix-rot-lut-pack-host-tests)
    set_tests_properties(strix-rot-lut-pack-host-tests PROPERTIES LABELS "cpu")
    # Calibrated coding of the H64 pair formats: lower output error than the plain entry under correlated inputs.
    add_executable(strix-rot-lut-pair-calib-host-tests tests/rot_lut_pair_calib_host_tests.cpp)
    target_include_directories(strix-rot-lut-pair-calib-host-tests PRIVATE src include)
    target_link_libraries(strix-rot-lut-pair-calib-host-tests PRIVATE strix-weight Threads::Threads)
    strix_target_warnings(strix-rot-lut-pair-calib-host-tests)
    target_compile_options(strix-rot-lut-pair-calib-host-tests PRIVATE $<IF:$<CXX_COMPILER_ID:MSVC>,/fp:strict,-ffp-contract=off>)
    add_test(NAME strix-rot-lut-pair-calib-host-tests COMMAND strix-rot-lut-pair-calib-host-tests)
    set_tests_properties(strix-rot-lut-pair-calib-host-tests PROPERTIES LABELS "cpu")
    if(Python3_EXECUTABLE)
        add_test(NAME strix-rot-lut-pack-build-cone-cache-test
                 COMMAND "${Python3_EXECUTABLE}" -B "${CMAKE_CURRENT_SOURCE_DIR}/tests/rot_lut_pack_build_cone_cache_test.py"
                         $<TARGET_FILE:strix-rot-lut-pack-build>)
        set_tests_properties(strix-rot-lut-pack-build-cone-cache-test PROPERTIES LABELS "cpu")
    endif()
    # rot-lut pack binding: tier admission, entry-to-matrix plan (banks, routed groups, refusals), receipt, the
    # manifest plan of a GGUF family (Qwen sites) on a pack written here, and the switch spellings.
    add_executable(strix-rot-lut-binding-host-tests tests/rot_lut_binding_host_tests.cpp)
    target_include_directories(strix-rot-lut-binding-host-tests PRIVATE src include)
    target_link_libraries(strix-rot-lut-binding-host-tests PRIVATE strix-weight Threads::Threads)
    strix_target_warnings(strix-rot-lut-binding-host-tests)
    target_compile_options(strix-rot-lut-binding-host-tests PRIVATE $<IF:$<CXX_COMPILER_ID:MSVC>,/fp:strict,-ffp-contract=off>)
    add_test(NAME strix-rot-lut-binding-host-tests COMMAND strix-rot-lut-binding-host-tests)
    set_tests_properties(strix-rot-lut-binding-host-tests PROPERTIES LABELS "cpu")
    # Launch plan of the grouped rot-lut routed rows (strix/moe_rot_lut_rows_plan.hpp): admitted row counts, the
    # 32-pair passes that tile any row count, grids and scratch of a step.
    add_executable(strix-moe-rot-lut-rows-plan-tests tests/moe_rot_lut_rows_plan_tests.cpp)
    target_include_directories(strix-moe-rot-lut-rows-plan-tests PRIVATE include)
    target_compile_features(strix-moe-rot-lut-rows-plan-tests PRIVATE cxx_std_20)
    strix_target_warnings(strix-moe-rot-lut-rows-plan-tests)
    add_test(NAME strix-moe-rot-lut-rows-plan-tests COMMAND strix-moe-rot-lut-rows-plan-tests)
    set_tests_properties(strix-moe-rot-lut-rows-plan-tests PROPERTIES LABELS "cpu")
    # The model-family rot-lut binding (strix/weight/rot_lut_family.hpp) and the Hy4, ERNIE and Inkling 2 naming maps:
    # default off, the named refusals, per-stage declines, one real pack through each family's request.
    add_executable(strix-rot-lut-family-tests tests/rot_lut_family_tests.cpp)
    target_include_directories(strix-rot-lut-family-tests PRIVATE src include tests)
    target_link_libraries(strix-rot-lut-family-tests PRIVATE strix_ernie_inventory strix-weight Threads::Threads)
    strix_target_warnings(strix-rot-lut-family-tests)
    target_compile_options(strix-rot-lut-family-tests PRIVATE $<IF:$<CXX_COMPILER_ID:MSVC>,/fp:strict,-ffp-contract=off>)
    add_test(NAME strix-rot-lut-family-tests COMMAND strix-rot-lut-family-tests)
    set_tests_properties(strix-rot-lut-family-tests PROPERTIES LABELS "cpu")
    # The shared draft multipliers (strix/spec/draft/draft_multipliers.hpp: burst gear, paged lookup stream, chain
    # decorators, declines), the family paged-KV refusal and the Inkling 2 and Nemotron adapters, with no model.
    add_executable(strix-family-multipliers-tests tests/family_multipliers_tests.cpp)
    target_include_directories(strix-family-multipliers-tests PRIVATE src include tests)
    target_link_libraries(strix-family-multipliers-tests PRIVATE strix_serve_json strix-weight Threads::Threads)
    strix_target_warnings(strix-family-multipliers-tests)
    add_test(NAME strix-family-multipliers-tests COMMAND strix-family-multipliers-tests)
    set_tests_properties(strix-family-multipliers-tests PROPERTIES LABELS "cpu")
    # The shared rule for a family with no binding of an engine multiplier (strix/family_unbound_levers.hpp): a bound
    # paged KV mode and a rot-lut pack are refused by name, the draft switches are decline records; Hy4, ERNIE and
    # Nemotron routes. The DeepSeek-V4.1, GLM-5.3 and MiniMax-M3.1 resolvers are covered by their defaults suites.
    add_executable(strix-family-unbound-levers-tests tests/family_unbound_levers_tests.cpp)
    target_include_directories(strix-family-unbound-levers-tests PRIVATE src include tests)
    target_link_libraries(strix-family-unbound-levers-tests PRIVATE strix_serve_json strix-weight Threads::Threads)
    strix_target_warnings(strix-family-unbound-levers-tests)
    add_test(NAME strix-family-unbound-levers-tests COMMAND strix-family-unbound-levers-tests)
    set_tests_properties(strix-family-unbound-levers-tests PROPERTIES LABELS "cpu")
    # Hybrid sidecar overlay (strix/weight/hybrid_rot_lut_overlay.hpp): switches, tier rule, pass routing and the pack
    # admission of the DeepSeek-V4.1, GLM-5.3 and MiniMax-M3.1 bindings (routed experts stay on their resident storage).
    add_executable(strix-hybrid-rot-lut-overlay-tests tests/hybrid_rot_lut_overlay_tests.cpp)
    target_include_directories(strix-hybrid-rot-lut-overlay-tests PRIVATE src include)
    target_link_libraries(strix-hybrid-rot-lut-overlay-tests PRIVATE strix-weight Threads::Threads)
    strix_target_warnings(strix-hybrid-rot-lut-overlay-tests)
    target_compile_options(strix-hybrid-rot-lut-overlay-tests PRIVATE $<IF:$<CXX_COMPILER_ID:MSVC>,/fp:strict,-ffp-contract=off>)
    add_test(NAME strix-hybrid-rot-lut-overlay-tests COMMAND strix-hybrid-rot-lut-overlay-tests)
    set_tests_properties(strix-hybrid-rot-lut-overlay-tests PROPERTIES LABELS "cpu")
    # GLM hybrid head: the staged head is agreed across the two ranks (content digest, role, arithmetic, effective admission)
    # before the trellis head is released, and the memory ledger counts the swap peak and the routed325 bank assembly buffer.
    add_executable(strix-glm-hybrid-head-agreement-host-tests tests/glm_hybrid_head_agreement_host_tests.cpp)
    target_include_directories(strix-glm-hybrid-head-agreement-host-tests PRIVATE src include)
    target_compile_features(strix-glm-hybrid-head-agreement-host-tests PRIVATE cxx_std_20)
    target_link_libraries(strix-glm-hybrid-head-agreement-host-tests PRIVATE strix-weight Threads::Threads)
    strix_target_warnings(strix-glm-hybrid-head-agreement-host-tests)
    add_test(NAME strix-glm-hybrid-head-agreement-host-tests COMMAND strix-glm-hybrid-head-agreement-host-tests)
    set_tests_properties(strix-glm-hybrid-head-agreement-host-tests PROPERTIES LABELS "cpu;glm")
    # The coded image does not depend on the instruction set: the bench built with FMA available (-march=haswell) writes
    # the same image and factor hashes as the baseline build. x86-64 GNU-compatible hosts whose CPU runs AVX2 + FMA.
    if(NOT MSVC AND NOT CMAKE_CROSSCOMPILING AND CMAKE_SYSTEM_PROCESSOR MATCHES "AMD64|x86_64|X86_64|x64")
        include(CheckCXXSourceRuns)
        check_cxx_source_runs("int main() { __builtin_cpu_init(); return __builtin_cpu_supports(\"avx2\") && __builtin_cpu_supports(\"fma\") ? 0 : 1; }"
                              STRIX_HOST_RUNS_AVX2_FMA)
        if(STRIX_HOST_RUNS_AVX2_FMA)
            foreach(variant base fma)
                add_executable(strix-rot-lut-calib-hash-${variant} tools/bench/rot_lut_calib_bench.cpp)
                target_include_directories(strix-rot-lut-calib-hash-${variant} PRIVATE src include)
                target_compile_features(strix-rot-lut-calib-hash-${variant} PRIVATE cxx_std_20)
                target_link_libraries(strix-rot-lut-calib-hash-${variant} PRIVATE Threads::Threads)
                target_compile_options(strix-rot-lut-calib-hash-${variant} PRIVATE -ffp-contract=off)
                strix_target_warnings(strix-rot-lut-calib-hash-${variant})
            endforeach()
            target_compile_options(strix-rot-lut-calib-hash-fma PRIVATE -march=haswell)
            add_test(NAME strix-rot-lut-calib-fma-hash
                     COMMAND ${CMAKE_COMMAND} -DBASE=$<TARGET_FILE:strix-rot-lut-calib-hash-base>
                             -DFMA=$<TARGET_FILE:strix-rot-lut-calib-hash-fma>
                             -P ${CMAKE_CURRENT_SOURCE_DIR}/cmake/RotLutHashCompare.cmake)
            set_tests_properties(strix-rot-lut-calib-fma-hash PROPERTIES LABELS "cpu")
        endif()
    endif()
    add_executable(strix-iu4r-projection-pack-tests tests/iu4r_projection_pack_tests.cpp)
    target_include_directories(strix-iu4r-projection-pack-tests PRIVATE src include)
    target_compile_features(strix-iu4r-projection-pack-tests PRIVATE cxx_std_20)
    target_link_libraries(strix-iu4r-projection-pack-tests PRIVATE strix-weight)
    strix_target_warnings(strix-iu4r-projection-pack-tests)
    add_test(NAME strix-iu4r-projection-pack-tests COMMAND strix-iu4r-projection-pack-tests)
    add_executable(strix-q8-0-rule-tests tests/q8_0_rule_tests.cpp)
    target_include_directories(strix-q8-0-rule-tests PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
    target_compile_features(strix-q8-0-rule-tests PRIVATE cxx_std_20)
    strix_target_warnings(strix-q8-0-rule-tests)
    add_test(NAME strix-q8-0-rule-tests COMMAND strix-q8-0-rule-tests)
    add_executable(strix-pair-bf16-wire-tests tests/pair_bf16_wire_tests.cpp)
    target_include_directories(strix-pair-bf16-wire-tests PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
    target_compile_features(strix-pair-bf16-wire-tests PRIVATE cxx_std_20)
    strix_target_warnings(strix-pair-bf16-wire-tests)
    add_test(NAME strix-pair-bf16-wire-tests COMMAND strix-pair-bf16-wire-tests)
    add_executable(strix-spec-mtp-chain-tests tests/spec_mtp_chain_tests.cpp)
    target_link_libraries(strix-spec-mtp-chain-tests PRIVATE strix_spec)
    strix_target_warnings(strix-spec-mtp-chain-tests)
    add_test(NAME strix-spec-mtp-chain-tests COMMAND strix-spec-mtp-chain-tests)
    add_executable(strix-owned-layer-ordinals-tests tests/owned_layer_ordinals_tests.cpp)
    target_include_directories(strix-owned-layer-ordinals-tests PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
    target_compile_features(strix-owned-layer-ordinals-tests PRIVATE cxx_std_20)
    strix_target_warnings(strix-owned-layer-ordinals-tests)
    add_test(NAME strix-owned-layer-ordinals-tests COMMAND strix-owned-layer-ordinals-tests)
    add_executable(strix-spec-pair-round-tests tests/spec_pair_round_tests.cpp)
    target_link_libraries(strix-spec-pair-round-tests PRIVATE strix_spec Threads::Threads)
    strix_target_warnings(strix-spec-pair-round-tests)
    add_test(NAME strix-spec-pair-round-tests COMMAND strix-spec-pair-round-tests)
    add_executable(strix-spec-dflash-tests tests/spec_dflash_drafter_tests.cpp)
    target_link_libraries(strix-spec-dflash-tests PRIVATE strix_spec_dflash strix_core)
    strix_target_warnings(strix-spec-dflash-tests)
    add_test(NAME strix-spec-dflash-tests COMMAND strix-spec-dflash-tests)
    add_executable(strix-spec-dflash-rows-tests tests/spec_dflash_rows_tests.cpp)
    target_include_directories(strix-spec-dflash-rows-tests PRIVATE src)
    target_link_libraries(strix-spec-dflash-rows-tests PRIVATE strix_spec_dflash)
    strix_target_warnings(strix-spec-dflash-rows-tests)
    if(NOT MSVC)
        target_compile_options(strix-spec-dflash-tests PRIVATE -fno-fast-math -ffp-contract=off)
        target_compile_options(strix-spec-dflash-rows-tests PRIVATE -fno-fast-math -ffp-contract=off)
    endif()
    add_test(NAME strix-spec-dflash-rows-tests COMMAND strix-spec-dflash-rows-tests)
    add_executable(strix-speculative-frontier-tests tests/speculative_frontier_tests.cpp)
    target_include_directories(strix-speculative-frontier-tests PRIVATE include)
    target_compile_features(strix-speculative-frontier-tests PRIVATE cxx_std_20)
    strix_target_warnings(strix-speculative-frontier-tests)
    add_test(NAME strix-speculative-frontier-tests COMMAND strix-speculative-frontier-tests)
    add_executable(strix-cohort-arena-tests tests/cohort_arena_tests.cpp)
    target_include_directories(strix-cohort-arena-tests PRIVATE include)
    target_compile_features(strix-cohort-arena-tests PRIVATE cxx_std_20)
    strix_target_warnings(strix-cohort-arena-tests)
    add_test(NAME strix-cohort-arena-tests COMMAND strix-cohort-arena-tests)
    add_executable(strix-dflash-resident-plan-gqa-tests tests/dflash_resident_plan_gqa_tests.cpp)
    target_include_directories(strix-dflash-resident-plan-gqa-tests PRIVATE include src)
    target_compile_features(strix-dflash-resident-plan-gqa-tests PRIVATE cxx_std_20)
    strix_target_warnings(strix-dflash-resident-plan-gqa-tests)
    add_test(NAME strix-dflash-resident-plan-gqa-tests COMMAND strix-dflash-resident-plan-gqa-tests)
    add_executable(strix-dflash-causal-block-tests tests/dflash_causal_block_tests.cpp)
    target_include_directories(strix-dflash-causal-block-tests PRIVATE include src)
    target_link_libraries(strix-dflash-causal-block-tests PRIVATE strix_spec_dflash strix_block_candidate strix_core)
    strix_target_warnings(strix-dflash-causal-block-tests)
    if(NOT MSVC)
        target_compile_options(strix-dflash-causal-block-tests PRIVATE -fno-fast-math -ffp-contract=off)
    endif()
    add_test(NAME strix-dflash-causal-block-tests COMMAND strix-dflash-causal-block-tests)
    add_executable(strix-dflash-post-mix-shadow-tests tests/dflash_post_mix_shadow_tests.cpp)
    target_include_directories(strix-dflash-post-mix-shadow-tests PRIVATE include src)
    target_link_libraries(strix-dflash-post-mix-shadow-tests PRIVATE strix_spec_dflash)
    strix_target_warnings(strix-dflash-post-mix-shadow-tests)
    add_test(NAME strix-dflash-post-mix-shadow-tests COMMAND strix-dflash-post-mix-shadow-tests)
    # Which target rows of a Qwen request reach the block drafter's tap plane (apps/qwen_dflash_taps.hpp): the tap
    # step of each tap point (block-input included) on serial, verify-window and tiled prompt block rows. Host only.
    add_executable(strix-qwen-dflash-taps-tests tests/qwen_dflash_taps_tests.cpp)
    target_include_directories(strix-qwen-dflash-taps-tests PRIVATE include apps)
    target_compile_features(strix-qwen-dflash-taps-tests PRIVATE cxx_std_20)
    strix_target_warnings(strix-qwen-dflash-taps-tests)
    add_test(NAME strix-qwen-dflash-taps-tests COMMAND strix-qwen-dflash-taps-tests)
    add_executable(strix-dflash-block-verify-tests tests/dflash_block_verify_tests.cpp)
    target_include_directories(strix-dflash-block-verify-tests PRIVATE include)
    target_compile_features(strix-dflash-block-verify-tests PRIVATE cxx_std_20)
    strix_target_warnings(strix-dflash-block-verify-tests)
    add_test(NAME strix-dflash-block-verify-tests COMMAND strix-dflash-block-verify-tests)
    add_executable(strix-verify-width-optimizer-tests tests/verify_width_optimizer_tests.cpp)
    target_include_directories(strix-verify-width-optimizer-tests PRIVATE include)
    target_compile_features(strix-verify-width-optimizer-tests PRIVATE cxx_std_20)
    strix_target_warnings(strix-verify-width-optimizer-tests)
    add_test(NAME strix-verify-width-optimizer-tests COMMAND strix-verify-width-optimizer-tests)
    # Block drafter: split-half attention over the clean ring, the shortlist head (hot-rare table, fallback policy,
    # fused top-k), the width planner on the drafter's lanes, the target tap contract and the drafter's lever rows
    # (split-half, shortlist head, ragged head). Host oracles, bitwise.
    # dflash_rot_lut_pack_option: --dflash-rot-lut PACK | off and the discovery of a pack beside the drafter.
    foreach(block_drafter_test IN ITEMS dflash_split_half_attention dflash_shortlist_head dflash_width_planner spec_target_tap
                                         dflash_drafter_levers dflash_rot_lut_pack_option dflash_tap_ring dflash_tap_batch)
        string(REPLACE "_" "-" block_drafter_target "strix-${block_drafter_test}-tests")
        add_executable(${block_drafter_target} tests/${block_drafter_test}_tests.cpp)
        target_include_directories(${block_drafter_target} PRIVATE include src)
        target_compile_features(${block_drafter_target} PRIVATE cxx_std_20)
        if(NOT MSVC)
            target_compile_options(${block_drafter_target} PRIVATE -fno-fast-math -ffp-contract=off)
        endif()
        strix_target_warnings(${block_drafter_target})
        add_test(NAME ${block_drafter_target} COMMAND ${block_drafter_target})
    endforeach()
    if(Python3_Interpreter_FOUND)
        add_test(NAME strix-post-mix-ab-tests
            COMMAND ${Python3_EXECUTABLE} -B ${CMAKE_CURRENT_SOURCE_DIR}/tests/post_mix_ab_tests.py)
        set_tests_properties(strix-post-mix-ab-tests PROPERTIES LABELS "cpu;spec")
    endif()
    add_executable(strix-mtp-draft-head-batch-plan-tests tests/mtp_draft_head_batch_plan_tests.cpp)
    target_include_directories(strix-mtp-draft-head-batch-plan-tests PRIVATE include)
    target_compile_features(strix-mtp-draft-head-batch-plan-tests PRIVATE cxx_std_20)
    strix_target_warnings(strix-mtp-draft-head-batch-plan-tests)
    add_test(NAME strix-mtp-draft-head-batch-plan-tests COMMAND strix-mtp-draft-head-batch-plan-tests)
    add_executable(strix-spec-fixed-depth-tests tests/spec_fixed_depth_tests.cpp)
    target_include_directories(strix-spec-fixed-depth-tests PRIVATE include)
    target_compile_features(strix-spec-fixed-depth-tests PRIVATE cxx_std_20)
    target_link_libraries(strix-spec-fixed-depth-tests PRIVATE strix_core)
    strix_target_warnings(strix-spec-fixed-depth-tests)
    add_test(NAME strix-spec-fixed-depth-tests COMMAND strix-spec-fixed-depth-tests)
    # The fixed-depth switches are read once per process: the forced and priced sites run in their own processes.
    add_test(NAME strix-spec-fixed-depth-forced-tests COMMAND strix-spec-fixed-depth-tests)
    set_tests_properties(strix-spec-fixed-depth-forced-tests PROPERTIES ENVIRONMENT "STRIX_SPEC_FIXED_DEPTH=7")
    add_test(NAME strix-spec-fixed-depth-priced-tests COMMAND strix-spec-fixed-depth-tests)
    set_tests_properties(strix-spec-fixed-depth-priced-tests PROPERTIES
        ENVIRONMENT "STRIX_SPEC_FIXED_DEPTH=7;STRIX_SPEC_FIXED_DEPTH_PRICED=1")
    add_executable(strix-spec-block-parallel-tests tests/spec_block_parallel_tests.cpp)
    target_include_directories(strix-spec-block-parallel-tests PRIVATE src)
    add_executable(strix-block-candidate-tests tests/block_candidate_tests.cpp)
    target_include_directories(strix-block-candidate-tests PRIVATE src)
    target_link_libraries(strix-block-candidate-tests PRIVATE strix_block_candidate)
    strix_target_warnings(strix-block-candidate-tests)
    add_test(NAME strix-block-candidate-tests COMMAND strix-block-candidate-tests)
    target_link_libraries(strix-spec-block-parallel-tests PRIVATE strix_spec)
    strix_target_warnings(strix-spec-block-parallel-tests)
    add_test(NAME strix-spec-block-parallel-tests COMMAND strix-spec-block-parallel-tests)
    # Host execution of the production plan/lifecycle blocks, with GPU boundaries stubbed.
    strix_find_python_interpreter(QUIET)
    if(Python3_Interpreter_FOUND)
        add_subdirectory(tests/dspark_host)
    endif()
    add_executable(strix-batch-nested-recipe-tests tests/batch_nested_recipe_tests.cpp)
    target_include_directories(strix-batch-nested-recipe-tests PRIVATE include)
    target_compile_features(strix-batch-nested-recipe-tests PRIVATE cxx_std_20)
    strix_target_warnings(strix-batch-nested-recipe-tests)
    add_test(NAME strix-batch-nested-recipe-tests COMMAND strix-batch-nested-recipe-tests)
    add_executable(strix-block-summary-state-tests tests/block_summary_state_tests.cpp)
    target_include_directories(strix-block-summary-state-tests PRIVATE include)
    target_compile_features(strix-block-summary-state-tests PRIVATE cxx_std_20)
    strix_target_warnings(strix-block-summary-state-tests)
    add_test(NAME strix-block-summary-state-tests COMMAND strix-block-summary-state-tests)
    add_executable(strix-batch-service-handoff-tests tests/batch_service_handoff_tests.cpp)
    target_include_directories(strix-batch-service-handoff-tests PRIVATE include)
    target_link_libraries(strix-batch-service-handoff-tests PRIVATE Threads::Threads)
    target_compile_features(strix-batch-service-handoff-tests PRIVATE cxx_std_20)
    strix_target_warnings(strix-batch-service-handoff-tests)
    add_test(NAME strix-batch-service-handoff-tests COMMAND strix-batch-service-handoff-tests)
    # Host lane and byte budget: the one host pool (critical / background) and the background byte governor.
    add_executable(strix-host-lane-tests tests/host_lane_tests.cpp)
    target_include_directories(strix-host-lane-tests PRIVATE src)
    target_link_libraries(strix-host-lane-tests PRIVATE Threads::Threads)
    target_compile_features(strix-host-lane-tests PRIVATE cxx_std_20)
    strix_target_warnings(strix-host-lane-tests)
    add_test(NAME strix-host-lane-tests COMMAND strix-host-lane-tests)
    set_tests_properties(strix-host-lane-tests PROPERTIES LABELS "cpu" TIMEOUT 120)
    # Free host memory before a device load: the populate plan (pure policy) and the no-op entry.
    add_executable(strix-host-free-memory-tests tests/host_free_memory_tests.cpp)
    target_include_directories(strix-host-free-memory-tests PRIVATE src include)
    target_link_libraries(strix-host-free-memory-tests PRIVATE Threads::Threads)
    target_compile_features(strix-host-free-memory-tests PRIVATE cxx_std_20)
    strix_target_warnings(strix-host-free-memory-tests)
    add_test(NAME strix-host-free-memory-tests COMMAND strix-host-free-memory-tests)
    set_tests_properties(strix-host-free-memory-tests PROPERTIES LABELS "cpu" TIMEOUT 120)
    # Shared host memory readings, floor admission, recovery wait and pressure governor (strix/host_memory.hpp).
    add_executable(strix-host-memory-tests tests/host_memory_tests.cpp)
    target_include_directories(strix-host-memory-tests PRIVATE include)
    target_compile_features(strix-host-memory-tests PRIVATE cxx_std_20)
    strix_target_warnings(strix-host-memory-tests)
    add_test(NAME strix-host-memory-tests COMMAND strix-host-memory-tests)
    set_tests_properties(strix-host-memory-tests PROPERTIES LABELS "cpu" TIMEOUT 60)
    # Shared weight-load queue: overlapped reads, per-ticket staging inside a resident budget, one publication wait.
    add_executable(strix-weight-load-queue-tests tests/weight_load_queue_tests.cpp)
    target_include_directories(strix-weight-load-queue-tests PRIVATE src include)
    target_link_libraries(strix-weight-load-queue-tests PRIVATE Threads::Threads strix-weight)
    target_compile_features(strix-weight-load-queue-tests PRIVATE cxx_std_20)
    strix_target_warnings(strix-weight-load-queue-tests)
    add_test(NAME strix-weight-load-queue-tests COMMAND strix-weight-load-queue-tests)
    set_tests_properties(strix-weight-load-queue-tests PROPERTIES LABELS "cpu" TIMEOUT 120)
    # Checkpoint publication and reads under the process-wide byte budget (the test sets its own small cap).
    add_executable(strix-governed-checkpoint-io-tests tests/governed_checkpoint_io_tests.cpp)
    target_include_directories(strix-governed-checkpoint-io-tests PRIVATE src)
    target_link_libraries(strix-governed-checkpoint-io-tests PRIVATE strix_state_cache Threads::Threads)
    target_compile_features(strix-governed-checkpoint-io-tests PRIVATE cxx_std_20)
    strix_target_warnings(strix-governed-checkpoint-io-tests)
    add_test(NAME strix-governed-checkpoint-io-tests COMMAND strix-governed-checkpoint-io-tests)
    set_tests_properties(strix-governed-checkpoint-io-tests PROPERTIES LABELS "cpu" TIMEOUT 120)
    add_executable(strix-rotary-descriptor-tests tests/rotary_descriptor_tests.cpp)
    target_link_libraries(strix-rotary-descriptor-tests PRIVATE strix_core strix_serve)
    strix_target_warnings(strix-rotary-descriptor-tests)
    add_test(NAME strix-rotary-descriptor-tests COMMAND strix-rotary-descriptor-tests)
    add_executable(strix-qwen-yarn-table-tests tests/qwen_yarn_table_tests.cpp)
    target_link_libraries(strix-qwen-yarn-table-tests PRIVATE strix_core)
    strix_target_warnings(strix-qwen-yarn-table-tests)
    add_test(NAME strix-qwen-yarn-table-tests COMMAND strix-qwen-yarn-table-tests)
    add_executable(strix-qwen-yarn-memory-tests tests/qwen_yarn_memory_tests.cpp)
    target_compile_features(strix-qwen-yarn-memory-tests PRIVATE cxx_std_20)
    target_link_libraries(strix-qwen-yarn-memory-tests PRIVATE Threads::Threads)
    strix_target_warnings(strix-qwen-yarn-memory-tests)
    add_test(NAME strix-qwen-yarn-memory-tests COMMAND strix-qwen-yarn-memory-tests)
    set_tests_properties(strix-qwen-yarn-memory-tests PROPERTIES LABELS "cpu" TIMEOUT 10)
endif()

if(BUILD_TESTING)
    add_executable(strix-serve-step-gap-tests tests/serve_step_gap_tests.cpp)
    target_include_directories(strix-serve-step-gap-tests PRIVATE include)
    target_compile_features(strix-serve-step-gap-tests PRIVATE cxx_std_20)
    strix_target_warnings(strix-serve-step-gap-tests)
    add_test(NAME strix-serve-step-gap-tests COMMAND strix-serve-step-gap-tests)
    set_tests_properties(strix-serve-step-gap-tests PROPERTIES LABELS "cpu" TIMEOUT 10)
    add_executable(strix-serve-health-tests tests/serve_health_test.cpp)
    add_executable(strix-serve-deployment-tests tests/serve_deployment_tests.cpp)
    target_link_libraries(strix-serve-deployment-tests PRIVATE strix_serve)
    strix_target_warnings(strix-serve-deployment-tests)
    add_test(NAME strix-serve-deployment-tests COMMAND strix-serve-deployment-tests)
    set_tests_properties(strix-serve-deployment-tests PROPERTIES TIMEOUT 60)
    add_executable(strix-serve-dashboard-tests tests/serve_dashboard_tests.cpp)
    target_link_libraries(strix-serve-dashboard-tests PRIVATE strix_serve)
    strix_target_warnings(strix-serve-dashboard-tests)
    add_test(NAME strix-serve-dashboard-tests COMMAND strix-serve-dashboard-tests)
    set_tests_properties(strix-serve-dashboard-tests PROPERTIES LABELS "cpu" TIMEOUT 30)
    target_link_libraries(strix-serve-health-tests PRIVATE strix_serve strix_assets)
    target_include_directories(strix-serve-health-tests PRIVATE apps)
    strix_target_warnings(strix-serve-health-tests)
    add_test(NAME strix-serve-health-tests COMMAND strix-serve-health-tests)
    set_tests_properties(strix-serve-health-tests PROPERTIES TIMEOUT 60)
    add_executable(strix-serve-frontend-tests tests/serve_frontend_tests.cpp)
    target_link_libraries(strix-serve-frontend-tests PRIVATE strix_serve)
    strix_target_warnings(strix-serve-frontend-tests)
    add_test(NAME strix-serve-frontend-tests COMMAND strix-serve-frontend-tests
        ${CMAKE_CURRENT_SOURCE_DIR}/tests/data/serve/chat_template_cases.json)
    # Incremental encoding: ids equal to the one-shot encoding at every slice end, for every pre-tokenizer, and the
    # prompt stream that runs it on the host lane.
    add_executable(strix-incremental-tokenizer-tests tests/incremental_tokenizer_tests.cpp)
    target_link_libraries(strix-incremental-tokenizer-tests PRIVATE strix_serve)
    target_include_directories(strix-incremental-tokenizer-tests PRIVATE src)
    strix_target_warnings(strix-incremental-tokenizer-tests)
    add_test(NAME strix-incremental-tokenizer-tests COMMAND strix-incremental-tokenizer-tests)
    set_tests_properties(strix-incremental-tokenizer-tests PROPERTIES LABELS "cpu" TIMEOUT 300)
    # Token memo: memoised prompt ids equal a full encode for random chats, edits, shared prefixes and split points.
    add_executable(strix-token-memo-tests tests/token_memo_tests.cpp)
    target_link_libraries(strix-token-memo-tests PRIVATE strix_serve)
    strix_target_warnings(strix-token-memo-tests)
    add_test(NAME strix-token-memo-tests COMMAND strix-token-memo-tests)
    set_tests_properties(strix-token-memo-tests PROPERTIES LABELS "cpu" TIMEOUT 300)
    # Prompt-state mark plan: previous CUDA Qwen capture points without a root, root mark properties, sibling replay.
    add_executable(strix-session-mark-plan-tests tests/session_mark_plan_tests.cpp)
    target_include_directories(strix-session-mark-plan-tests PRIVATE include)
    strix_target_warnings(strix-session-mark-plan-tests)
    target_compile_features(strix-session-mark-plan-tests PRIVATE cxx_std_20)
    add_test(NAME strix-session-mark-plan-tests COMMAND strix-session-mark-plan-tests)
    set_tests_properties(strix-session-mark-plan-tests PROPERTIES LABELS "cpu" TIMEOUT 300)
    # Pending verify windows: a kept prefix commits by publication (no checkpoint, no replay), equal to serial append.
    add_executable(strix-session-pending-window-tests tests/session_pending_window_tests.cpp)
    target_include_directories(strix-session-pending-window-tests PRIVATE include)
    target_compile_features(strix-session-pending-window-tests PRIVATE cxx_std_20)
    strix_target_warnings(strix-session-pending-window-tests)
    add_test(NAME strix-session-pending-window-tests COMMAND strix-session-pending-window-tests)
    set_tests_properties(strix-session-pending-window-tests PROPERTIES LABELS "cpu" TIMEOUT 300)
    # Prefill pieces: even pieces and the LayerUnits plan equal the pieces an engine loop cuts.
    add_executable(strix-session-layer-units-tests tests/session_layer_units_tests.cpp)
    target_include_directories(strix-session-layer-units-tests PRIVATE include)
    target_compile_features(strix-session-layer-units-tests PRIVATE cxx_std_20)
    strix_target_warnings(strix-session-layer-units-tests)
    add_test(NAME strix-session-layer-units-tests COMMAND strix-session-layer-units-tests)
    set_tests_properties(strix-session-layer-units-tests PROPERTIES LABELS "cpu")
    add_executable(strix-qwen-prefix-root-tests tests/qwen_prefix_root_tests.cpp)
    target_include_directories(strix-qwen-prefix-root-tests PRIVATE include apps)
    target_compile_features(strix-qwen-prefix-root-tests PRIVATE cxx_std_20)
    strix_target_warnings(strix-qwen-prefix-root-tests)
    add_test(NAME strix-qwen-prefix-root-tests COMMAND strix-qwen-prefix-root-tests)
    set_tests_properties(strix-qwen-prefix-root-tests PROPERTIES LABELS "cpu" TIMEOUT 300)
    add_executable(strix-glm-tokenizer-tests tests/glm_tokenizer_tests.cpp)
    target_link_libraries(strix-glm-tokenizer-tests PRIVATE strix_serve)
    strix_target_warnings(strix-glm-tokenizer-tests)
    set(STRIX_GLM_TOKENIZER_JSON "" CACHE FILEPATH "GLM-4/5 tokenizer.json (optional; enables the HF fixture checks)")
    add_test(NAME strix-glm-tokenizer-tests COMMAND strix-glm-tokenizer-tests
        ${CMAKE_CURRENT_SOURCE_DIR}/tests/data/serve/glm_tokenizer_fixtures.json ${STRIX_GLM_TOKENIZER_JSON})
    add_executable(strix-pre-split-rule-tests tests/pre_split_rule_tests.cpp)
    target_link_libraries(strix-pre-split-rule-tests PRIVATE strix_serve)
    target_include_directories(strix-pre-split-rule-tests PRIVATE tests/golden)
    strix_target_warnings(strix-pre-split-rule-tests)
    add_test(NAME strix-pre-split-rule-tests COMMAND strix-pre-split-rule-tests)
    add_executable(strix-glm-chat-tests tests/glm_chat_tests.cpp)
    target_link_libraries(strix-glm-chat-tests PRIVATE strix_serve)
    strix_target_warnings(strix-glm-chat-tests)
    add_test(NAME strix-glm-chat-tests COMMAND strix-glm-chat-tests
        ${CMAKE_CURRENT_SOURCE_DIR}/tests/data/serve/glm_chat_cases.json)
    # Hy4: the shared BPE with the hy_v4 pre name (the DeepSeek split rule); optional GGUF = vocabulary/id checks.
    add_executable(strix-hy4-tokenizer-tests tests/hy4_tokenizer_tests.cpp)
    target_link_libraries(strix-hy4-tokenizer-tests PRIVATE strix_serve)
    strix_target_warnings(strix-hy4-tokenizer-tests)
    set(STRIX_HY4_GGUF "" CACHE FILEPATH "Hy4 GGUF (first part; optional, only its header is read)")
    add_test(NAME strix-hy4-tokenizer-tests COMMAND strix-hy4-tokenizer-tests ${STRIX_HY4_GGUF})
    add_executable(strix-hy4-chat-tests tests/hy4_chat_tests.cpp)
    target_link_libraries(strix-hy4-chat-tests PRIVATE strix_serve)
    strix_target_warnings(strix-hy4-chat-tests)
    add_test(NAME strix-hy4-chat-tests COMMAND strix-hy4-chat-tests)
    # Hy4 host reference (CPU oracle): synthetic tiny model end to end + contract invariants; optional GGUF = metadata binding.
    add_executable(strix-hy4-host-ref-tests tests/hy4_host_ref_tests.cpp)
    target_link_libraries(strix-hy4-host-ref-tests PRIVATE strix_hy4_ref)
    strix_target_warnings(strix-hy4-host-ref-tests)
    add_test(NAME strix-hy4-host-ref-tests COMMAND strix-hy4-host-ref-tests ${STRIX_HY4_GGUF})
    # DFly2 drafter host reference: synthetic tiny drafter + target view (causal prefix, KV share, slot-0 hidden, switches).
    add_executable(strix-hy4-dfly-ref-tests tests/hy4_dfly_ref_tests.cpp)
    target_link_libraries(strix-hy4-dfly-ref-tests PRIVATE strix_hy4_dfly_ref)
    strix_target_warnings(strix-hy4-dfly-ref-tests)
    add_test(NAME strix-hy4-dfly-ref-tests COMMAND strix-hy4-dfly-ref-tests)
    # DFly2 drafter pack: the shard as Hy4 blocks (names / dims, kv_b absorb split, slot-0 gate fold, Q8_0 rows by the shared rule).
    add_executable(strix-hy4-dfly-pack-tests tests/hy4_dfly_pack_tests.cpp)
    target_link_libraries(strix-hy4-dfly-pack-tests PRIVATE strix_hy4_dfly_ref)
    strix_target_warnings(strix-hy4-dfly-pack-tests)
    add_test(NAME strix-hy4-dfly-pack-tests COMMAND strix-hy4-dfly-pack-tests)
    # Hy4 HIP binding plan (stage map: every stage a shared entry; cache plan on the shared cache-row layouts).
    add_executable(strix-hy4-hip-plan-tests tests/hy4_hip_plan_tests.cpp)
    target_link_libraries(strix-hy4-hip-plan-tests PRIVATE strix_hy4_ref)
    strix_target_warnings(strix-hy4-hip-plan-tests)
    add_test(NAME strix-hy4-hip-plan-tests COMMAND strix-hy4-hip-plan-tests ${STRIX_HY4_GGUF})
    # Hy4 verify rows (host): ring rewind replay for R <= 8, position words, speculative decode ids == plain greedy.
    # Pair deployments of the layer-organized engines (Hy4 pack census, Qwen 27B table) on the shared planner.
    add_executable(strix-layer-pair-deploy-tests tests/layer_pair_deploy_tests.cpp)
    target_link_libraries(strix-layer-pair-deploy-tests PRIVATE strix_hy4_ref strix_deploy)
    target_include_directories(strix-layer-pair-deploy-tests PRIVATE include src)
    strix_target_warnings(strix-layer-pair-deploy-tests)
    add_test(NAME strix-layer-pair-deploy-tests COMMAND strix-layer-pair-deploy-tests
             ${CMAKE_CURRENT_SOURCE_DIR}/tests/data/hy4/q4km-component-bytes.tsv)
    add_executable(strix-hy4-rows-tests tests/hy4_rows_tests.cpp src/attn/group_indexer_ref.cpp)
    target_link_libraries(strix-hy4-rows-tests PRIVATE strix_hy4_ref strix_spec strix_core)
    strix_target_warnings(strix-hy4-rows-tests)
    add_test(NAME strix-hy4-rows-tests COMMAND strix-hy4-rows-tests ${STRIX_HY4_GGUF})
    # Hy4 slot binding over a synthetic forward, with the shared MTP and cohort schedulers.
    add_executable(strix-hy4-slot-engine-tests tests/hy4_slot_engine_tests.cpp)
    target_include_directories(strix-hy4-slot-engine-tests PRIVATE src)
    target_link_libraries(strix-hy4-slot-engine-tests PRIVATE strix_spec strix_serve)
    strix_target_warnings(strix-hy4-slot-engine-tests)
    add_test(NAME strix-hy4-slot-engine-tests COMMAND strix-hy4-slot-engine-tests)
    # Rows tile of the head-family dense kernel: tile map and tree map (bits of the single-row reduction).
    add_executable(strix-dense-rows-tile-tests tests/dense_rows_tile_tests.cpp)
    target_include_directories(strix-dense-rows-tile-tests PRIVATE include)
    target_compile_features(strix-dense-rows-tile-tests PRIVATE cxx_std_20)
    strix_target_warnings(strix-dense-rows-tile-tests)
    add_test(NAME strix-dense-rows-tile-tests COMMAND strix-dense-rows-tile-tests)
    # Wave form of the head-family dense kernel: leaf map and tree pairs (bits of the single-row reduction).
    add_executable(strix-dense-rows-wave-tests tests/dense_rows_wave_tests.cpp)
    target_include_directories(strix-dense-rows-wave-tests PRIVATE include)
    target_compile_features(strix-dense-rows-wave-tests PRIVATE cxx_std_20)
    strix_target_warnings(strix-dense-rows-wave-tests)
    add_test(NAME strix-dense-rows-wave-tests COMMAND strix-dense-rows-wave-tests)
    # moe-wave-rows loads-ahead trait: raw-word decoders == byte decoders (Q4_K group factors, Q5_1 codes).
    add_executable(strix-moe-wave-decode-tests tests/moe_wave_decode_tests.cpp)
    target_include_directories(strix-moe-wave-decode-tests PRIVATE src)
    target_compile_features(strix-moe-wave-decode-tests PRIVATE cxx_std_20)
    strix_target_warnings(strix-moe-wave-decode-tests)
    add_test(NAME strix-moe-wave-decode-tests COMMAND strix-moe-wave-decode-tests)
    add_executable(strix-serve-deepseek-chat-tests tests/serve_deepseek_chat_tests.cpp)
    target_link_libraries(strix-serve-deepseek-chat-tests PRIVATE strix_serve)
    strix_target_warnings(strix-serve-deepseek-chat-tests)
    add_test(NAME strix-serve-deepseek-chat-tests COMMAND strix-serve-deepseek-chat-tests
        ${CMAKE_CURRENT_SOURCE_DIR}/tests/data/serve/deepseek_v41_chat_cases.json)
    add_executable(strix-serve-ernie-chat-tests tests/serve_ernie_chat_tests.cpp)
    target_link_libraries(strix-serve-ernie-chat-tests PRIVATE strix_serve)
    strix_target_warnings(strix-serve-ernie-chat-tests)
    if(MSVC)
        target_compile_options(strix-serve-ernie-chat-tests PRIVATE /utf-8)
    endif()
    set(STRIX_ERNIE_TOKENIZER_JSON "" CACHE FILEPATH "Optional official ERNIE tokenizer.json for host asset checks")
    add_test(NAME strix-serve-ernie-chat-tests COMMAND strix-serve-ernie-chat-tests
        ${CMAKE_CURRENT_SOURCE_DIR}/tests/data/serve/ernie_chat_cases.json
        ${CMAKE_CURRENT_SOURCE_DIR}/tests/data/serve/ernie_synthetic_byte_bpe.json
        ${CMAKE_CURRENT_SOURCE_DIR}/tests/data/serve/ernie_prompt_ids.json
        ${STRIX_ERNIE_TOKENIZER_JSON})
    add_executable(strix-serve-tool-choice-none-tests tests/serve_tool_choice_none_tests.cpp)
    target_link_libraries(strix-serve-tool-choice-none-tests PRIVATE strix_serve)
    strix_target_warnings(strix-serve-tool-choice-none-tests)
    add_test(NAME strix-serve-tool-choice-none-tests COMMAND strix-serve-tool-choice-none-tests)
    add_executable(strix-repetition-guard-tests tests/repetition_guard_tests.cpp)
    target_link_libraries(strix-repetition-guard-tests PRIVATE strix_serve)
    strix_target_warnings(strix-repetition-guard-tests)
    add_test(NAME strix-repetition-guard-tests COMMAND strix-repetition-guard-tests)
    add_executable(strix-skeleton-orchestrator-tests tests/skeleton_orchestrator_tests.cpp)
    target_link_libraries(strix-skeleton-orchestrator-tests PRIVATE strix_serve strix_core)
    strix_target_warnings(strix-skeleton-orchestrator-tests)
    add_test(NAME strix-skeleton-orchestrator-tests COMMAND strix-skeleton-orchestrator-tests)
    set_tests_properties(strix-skeleton-orchestrator-tests PROPERTIES TIMEOUT 30)

    add_executable(strix-serve-api-tests tests/serve_api_tests.cpp)
    target_link_libraries(strix-serve-api-tests PRIVATE strix_serve strix_core)
    strix_target_warnings(strix-serve-api-tests)
    add_test(NAME strix-serve-api-tests COMMAND strix-serve-api-tests)
    add_test(NAME strix-serve-api-sampling-tests COMMAND strix-serve-api-tests --sampling-only)
    add_executable(strix-serve-sampling-identity-tests tests/serve_sampling_identity_tests.cpp)
    target_link_libraries(strix-serve-sampling-identity-tests PRIVATE strix_serve strix_core)
    strix_target_warnings(strix-serve-sampling-identity-tests)
    add_test(NAME strix-serve-sampling-identity-tests COMMAND strix-serve-sampling-identity-tests)
    set_tests_properties(strix-serve-sampling-identity-tests PROPERTIES TIMEOUT 60 LABELS "cpu;parity"
        ENVIRONMENT "STRIX_SAMPLING_REQUEST_IDENTITY=single")
    add_executable(strix-pair-lockstep-tests tests/pair_lockstep_tests.cpp)
    target_link_libraries(strix-pair-lockstep-tests PRIVATE strix_core)
    strix_target_warnings(strix-pair-lockstep-tests)
    add_test(NAME strix-pair-lockstep-tests COMMAND strix-pair-lockstep-tests)

    add_executable(strix-mtp-selection-transaction-tests tests/mtp_selection_transaction_tests.cpp)
    target_link_libraries(strix-mtp-selection-transaction-tests PRIVATE strix_serve)
    strix_target_warnings(strix-mtp-selection-transaction-tests)
    add_test(NAME strix-mtp-selection-transaction-tests COMMAND strix-mtp-selection-transaction-tests)
    # Its worker/selector gates are bounded; this bounds a wait inside the selection itself.
    set_tests_properties(strix-mtp-selection-transaction-tests PROPERTIES TIMEOUT 900)

    # Thinking budgets on device-greedy windows (argmax replies only): select_greedy_window + ArgmaxConstraintRequests.
    add_executable(strix-greedy-window-selection-tests tests/greedy_window_selection_tests.cpp)
    target_link_libraries(strix-greedy-window-selection-tests PRIVATE strix_serve)
    strix_target_warnings(strix-greedy-window-selection-tests)
    add_test(NAME strix-greedy-window-selection-tests COMMAND strix-greedy-window-selection-tests)

    add_executable(strix-serve-json-constraint-tests tests/serve_json_constraint_tests.cpp)
    target_link_libraries(strix-serve-json-constraint-tests PRIVATE strix_serve)
    strix_target_warnings(strix-serve-json-constraint-tests)
    add_test(NAME strix-serve-json-constraint-tests COMMAND strix-serve-json-constraint-tests)

    add_executable(strix-serve-media-tests tests/serve_media_tests.cpp)
    target_link_libraries(strix-serve-media-tests PRIVATE strix_serve)
    strix_target_warnings(strix-serve-media-tests)
    add_test(NAME strix-serve-media-tests COMMAND strix-serve-media-tests)
    add_executable(strix-serve-observe-tests tests/serve_observe_tests.cpp)
    target_link_libraries(strix-serve-observe-tests PRIVATE strix_serve)
    strix_target_warnings(strix-serve-observe-tests)
    add_test(NAME strix-serve-observe-tests COMMAND strix-serve-observe-tests)
    if(CMAKE_SYSTEM_NAME STREQUAL "Linux")  # glibc mallinfo2 / malloc_trim for the heap check
        add_executable(strix-serve-observe-cost-tests tests/serve_observe_cost_tests.cpp)
        target_link_libraries(strix-serve-observe-cost-tests PRIVATE strix_serve)
        strix_target_warnings(strix-serve-observe-cost-tests)
        add_test(NAME strix-serve-observe-cost-tests COMMAND strix-serve-observe-cost-tests)
    endif()
    add_executable(strix-teacher-logit-spool-tests tests/teacher_logit_spool_tests.cpp)
    target_compile_features(strix-teacher-logit-spool-tests PRIVATE cxx_std_20)
    target_include_directories(strix-teacher-logit-spool-tests PRIVATE include)
    strix_target_warnings(strix-teacher-logit-spool-tests)
    add_test(NAME strix-teacher-logit-spool-tests COMMAND strix-teacher-logit-spool-tests)
    add_executable(strix-kquant-block-reads-tests tests/kquant_block_reads_tests.cpp)
    target_compile_features(strix-kquant-block-reads-tests PRIVATE cxx_std_20)
    strix_target_warnings(strix-kquant-block-reads-tests)
    add_test(NAME strix-kquant-block-reads-tests COMMAND strix-kquant-block-reads-tests)
    add_executable(strix-kquant-header-scales-test tests/moe_core/kquant_header_scales_test.cpp)
    target_include_directories(strix-kquant-header-scales-test PRIVATE include src)
    target_compile_features(strix-kquant-header-scales-test PRIVATE cxx_std_20)
    strix_target_warnings(strix-kquant-header-scales-test)
    add_test(NAME strix-kquant-header-scales-test COMMAND strix-kquant-header-scales-test)
    add_executable(strix-moe-expert-union-tests tests/moe_expert_union_tests.cpp)
    target_link_libraries(strix-moe-expert-union-tests PRIVATE strix_q4k_a8_contract strix_core)
    strix_target_warnings(strix-moe-expert-union-tests)
    add_test(NAME strix-moe-expert-union-tests COMMAND strix-moe-expert-union-tests)
    add_executable(strix-moe-a8-down-contract-tests tests/moe_a8_down_contract_tests.cpp)
    target_link_libraries(strix-moe-a8-down-contract-tests PRIVATE strix_q4k_a8_contract strix_core)
    strix_target_warnings(strix-moe-a8-down-contract-tests)
    if(MSVC)
        target_compile_options(strix-moe-a8-down-contract-tests PRIVATE /fp:strict)
    else()
        target_compile_options(strix-moe-a8-down-contract-tests PRIVATE -fno-fast-math -ffp-contract=off)
    endif()
    add_test(NAME strix-moe-a8-down-contract-tests COMMAND strix-moe-a8-down-contract-tests)
    add_executable(strix-a8-row-pitch-tests tests/a8_row_pitch_tests.cpp)
    target_compile_features(strix-a8-row-pitch-tests PRIVATE cxx_std_20)
    target_include_directories(strix-a8-row-pitch-tests PRIVATE include src/intel/core)
    strix_target_warnings(strix-a8-row-pitch-tests)
    if(MSVC)
        target_compile_options(strix-a8-row-pitch-tests PRIVATE /fp:strict)
    else()
        target_compile_options(strix-a8-row-pitch-tests PRIVATE -fno-fast-math -ffp-contract=off)
    endif()
    add_test(NAME strix-a8-row-pitch-tests COMMAND strix-a8-row-pitch-tests)
    add_executable(strix-core-a8g32-tests tests/core_a8g32_tests.cpp)
    target_compile_features(strix-core-a8g32-tests PRIVATE cxx_std_20)
    target_include_directories(strix-core-a8g32-tests PRIVATE include)
    strix_target_warnings(strix-core-a8g32-tests)
    if(MSVC)
        target_compile_options(strix-core-a8g32-tests PRIVATE /fp:strict)
    else()
        target_compile_options(strix-core-a8g32-tests PRIVATE -fno-fast-math -ffp-contract=off)
    endif()
    add_test(NAME strix-core-a8g32-tests COMMAND strix-core-a8g32-tests)
    add_executable(strix-final-generation-state-export-tests tests/final_generation_state_export_tests.cpp)
    target_link_libraries(strix-final-generation-state-export-tests PRIVATE strix_core)
    strix_target_warnings(strix-final-generation-state-export-tests)
    add_test(NAME strix-final-generation-state-export-tests COMMAND strix-final-generation-state-export-tests)
    add_executable(strix-uma-owner-inventory-tests tests/uma_owner_inventory_tests.cpp)
    target_link_libraries(strix-uma-owner-inventory-tests PRIVATE strix_core)
    strix_target_warnings(strix-uma-owner-inventory-tests)
    add_test(NAME strix-uma-owner-inventory-tests COMMAND strix-uma-owner-inventory-tests)

    add_executable(strix-shared-expert-rows-diagnostic-contract-tests tests/shared_expert_rows_diagnostic_contract_tests.cpp)
    target_link_libraries(strix-shared-expert-rows-diagnostic-contract-tests PRIVATE strix_core)
    strix_target_warnings(strix-shared-expert-rows-diagnostic-contract-tests)
    add_test(NAME strix-shared-expert-rows-diagnostic-contract-tests COMMAND strix-shared-expert-rows-diagnostic-contract-tests)

    add_executable(strix-shared-expert-fused-policy-tests tests/shared_expert_fused_policy_tests.cpp)
    target_link_libraries(strix-shared-expert-fused-policy-tests PRIVATE strix_core)
    strix_target_warnings(strix-shared-expert-fused-policy-tests)
    add_test(NAME strix-shared-expert-fused-policy-tests COMMAND strix-shared-expert-fused-policy-tests)

    add_executable(strix-moe-fork-join-arena-tests tests/moe_fork_join_arena_tests.cpp)
    target_link_libraries(strix-moe-fork-join-arena-tests PRIVATE strix_core)
    strix_target_warnings(strix-moe-fork-join-arena-tests)
    add_test(NAME strix-moe-fork-join-arena-tests COMMAND strix-moe-fork-join-arena-tests)

    add_executable(strix-prepared-tensor-views-tests tests/prepared_tensor_views_tests.cpp)
    target_link_libraries(strix-prepared-tensor-views-tests PRIVATE strix_core)
    strix_target_warnings(strix-prepared-tensor-views-tests)
    add_test(NAME strix-prepared-tensor-views-tests COMMAND strix-prepared-tensor-views-tests)

    add_executable(strix-prepared-execution-tests tests/prepared_execution_tests.cpp)
    target_link_libraries(strix-prepared-execution-tests PRIVATE strix_core)
    strix_target_warnings(strix-prepared-execution-tests)
    add_test(NAME strix-prepared-execution-tests COMMAND strix-prepared-execution-tests)
    add_executable(strix-generation-output-dispatch-tests tests/generation_output_dispatch_tests.cpp)
    target_link_libraries(strix-generation-output-dispatch-tests PRIVATE strix_core)
    strix_target_warnings(strix-generation-output-dispatch-tests)
    add_test(NAME strix-generation-output-dispatch-tests COMMAND strix-generation-output-dispatch-tests)
    add_executable(strix-greedy-token-request-tests tests/greedy_token_request_tests.cpp)
    target_link_libraries(strix-greedy-token-request-tests PRIVATE strix_core)
    strix_target_warnings(strix-greedy-token-request-tests)
    add_test(NAME strix-greedy-token-request-tests COMMAND strix-greedy-token-request-tests)
    add_executable(strix-execution-inventory-receipt-tests tests/execution_inventory_receipt_tests.cpp)
    target_link_libraries(strix-execution-inventory-receipt-tests PRIVATE strix_core)
    strix_target_warnings(strix-execution-inventory-receipt-tests)
    add_test(NAME strix-execution-inventory-receipt-tests COMMAND strix-execution-inventory-receipt-tests)
    add_executable(strix-moe-token-cost-backend-tests tests/moe_token_cost_backend_tests.cpp)
    target_link_libraries(strix-moe-token-cost-backend-tests PRIVATE strix_core)
    strix_target_warnings(strix-moe-token-cost-backend-tests)
    add_test(NAME strix-moe-token-cost-backend-tests COMMAND strix-moe-token-cost-backend-tests)

    add_executable(strix-serving-cohort-tests tests/serving_cohort_tests.cpp)
    target_link_libraries(strix-serving-cohort-tests PRIVATE strix_core)
    strix_target_warnings(strix-serving-cohort-tests)
    add_test(NAME strix-serving-cohort-tests COMMAND strix-serving-cohort-tests)

    add_executable(strix-cohort-step-plan-tests tests/cohort_step_plan_tests.cpp)
    target_link_libraries(strix-cohort-step-plan-tests PRIVATE strix_core)
    strix_target_warnings(strix-cohort-step-plan-tests)
    add_test(NAME strix-cohort-step-plan-tests COMMAND strix-cohort-step-plan-tests)

    add_executable(strix-cohort-small-plan-tests tests/cohort_small_plan_tests.cpp)
    target_link_libraries(strix-cohort-small-plan-tests PRIVATE strix_core)
    strix_target_warnings(strix-cohort-small-plan-tests)
    add_test(NAME strix-cohort-small-plan-tests COMMAND strix-cohort-small-plan-tests)

    add_executable(strix-http-session-store-tests tests/http_session_store_tests.cpp)
    target_link_libraries(strix-http-session-store-tests PRIVATE strix_core strix_serve)
    strix_target_warnings(strix-http-session-store-tests)
    add_test(NAME strix-http-session-store-tests COMMAND strix-http-session-store-tests)

    add_executable(strix-session-state-cache-tests tests/session_state_cache_tests.cpp)
    target_link_libraries(strix-session-state-cache-tests PRIVATE strix_core)
    strix_target_warnings(strix-session-state-cache-tests)
    add_test(NAME strix-session-state-cache-tests COMMAND strix-session-state-cache-tests)
    # The Linux mincore assertions measure the page-cache effect of this save.
    set_tests_properties(strix-session-state-cache-tests PROPERTIES RUN_SERIAL TRUE)

    add_executable(strix-qwen-tiled-prompt-plan-tests tests/qwen_tiled_prompt_plan_tests.cpp)
    target_link_libraries(strix-qwen-tiled-prompt-plan-tests PRIVATE strix_core)
    strix_target_warnings(strix-qwen-tiled-prompt-plan-tests)
    add_test(NAME strix-qwen-tiled-prompt-plan-tests COMMAND strix-qwen-tiled-prompt-plan-tests)

    add_executable(strix-prefix-state-cache-tests tests/prefix_state_cache_tests.cpp tests/prefix_dma_tests.cpp)
    target_include_directories(strix-prefix-state-cache-tests PRIVATE tests/prefix_dma_shim)
    target_link_libraries(strix-prefix-state-cache-tests PRIVATE strix_core strix_serve)
    strix_target_warnings(strix-prefix-state-cache-tests)
    add_test(NAME strix-prefix-state-cache-tests COMMAND strix-prefix-state-cache-tests)
    # Prepared lookups (prepare_lookup + find_longest(ticket)) against recorded one-step lookups.
    add_executable(strix-prefix-lookup-ticket-tests tests/prefix_lookup_ticket_tests.cpp)
    target_link_libraries(strix-prefix-lookup-ticket-tests PRIVATE strix_core strix_serve)
    strix_target_warnings(strix-prefix-lookup-ticket-tests)
    add_test(NAME strix-prefix-lookup-ticket-tests COMMAND strix-prefix-lookup-ticket-tests)
    set_tests_properties(strix-prefix-lookup-ticket-tests PROPERTIES LABELS "cpu" TIMEOUT 120)
    # Queue protection of prefix states, the governed automatic budget rule and the pending cache rows.
    add_executable(strix-prefix-queue-protection-tests tests/prefix_queue_protection_tests.cpp)
    target_include_directories(strix-prefix-queue-protection-tests PRIVATE apps)
    target_link_libraries(strix-prefix-queue-protection-tests PRIVATE strix_core strix_serve)
    strix_target_warnings(strix-prefix-queue-protection-tests)
    add_test(NAME strix-prefix-queue-protection-tests COMMAND strix-prefix-queue-protection-tests)
    set_tests_properties(strix-prefix-queue-protection-tests PROPERTIES LABELS "cpu" TIMEOUT 120)
    # Server start: phase line and overlapped start work (strix/serve/startup_phases.hpp).
    add_executable(strix-serve-startup-phases-tests tests/serve_startup_phases_tests.cpp)
    target_link_libraries(strix-serve-startup-phases-tests PRIVATE strix_core Threads::Threads)
    strix_target_warnings(strix-serve-startup-phases-tests)
    add_test(NAME strix-serve-startup-phases-tests COMMAND strix-serve-startup-phases-tests)
    set_tests_properties(strix-serve-startup-phases-tests PROPERTIES LABELS "cpu" TIMEOUT 120)
    # Server start warm-up: plan, synthetic ids and run wrapper (strix/serve/startup_warmup.hpp).
    if(NOT MSVC)  # cl 19.44 fails internally (C1001) on this file; the Linux hosts run it
        add_executable(strix-serve-startup-warmup-tests tests/serve_startup_warmup_tests.cpp)
        target_link_libraries(strix-serve-startup-warmup-tests PRIVATE strix_core)
        strix_target_warnings(strix-serve-startup-warmup-tests)
        add_test(NAME strix-serve-startup-warmup-tests COMMAND strix-serve-startup-warmup-tests)
        set_tests_properties(strix-serve-startup-warmup-tests PROPERTIES LABELS "cpu" TIMEOUT 120)
    endif()
    add_test(NAME strix-prefill-option-cache-write COMMAND strix-prefix-state-cache-tests
        --write-option-checkpoint "${CMAKE_CURRENT_BINARY_DIR}/prefill-option-cache")
    add_test(NAME strix-prefill-option-cache-read COMMAND strix-prefix-state-cache-tests
        --read-option-checkpoint "${CMAKE_CURRENT_BINARY_DIR}/prefill-option-cache")
    set_tests_properties(strix-prefill-option-cache-write PROPERTIES FIXTURES_SETUP prefill_option_cache)
    set_tests_properties(strix-prefill-option-cache-read PROPERTIES FIXTURES_REQUIRED prefill_option_cache)
    add_test(NAME strix-prefill-option-cache-clean COMMAND ${CMAKE_COMMAND} -E rm -rf
        "${CMAKE_CURRENT_BINARY_DIR}/prefill-option-cache")
    set_tests_properties(strix-prefill-option-cache-clean PROPERTIES FIXTURES_CLEANUP prefill_option_cache)

    add_executable(strix-rtx-state-import-tests tests/rtx_state_import_tests.cpp)
    target_include_directories(strix-rtx-state-import-tests PRIVATE apps)
    target_link_libraries(strix-rtx-state-import-tests PRIVATE strix_core strix_serve)
    strix_target_warnings(strix-rtx-state-import-tests)
    add_test(NAME strix-rtx-state-import-tests COMMAND strix-rtx-state-import-tests)
    add_executable(strix-bp-codec-tests tests/bp_codec_tests.cpp)
    target_link_libraries(strix-bp-codec-tests PRIVATE strix_core strix_serve)
    strix_target_warnings(strix-bp-codec-tests)
    add_test(NAME strix-bp-codec-tests COMMAND strix-bp-codec-tests)
    # shared state hand-off transport + its policy resolver (loopback TCP sessions, cost model, effective-config lines)
    add_executable(strix-handoff-tests tests/handoff_tests.cpp src/handoff.cpp src/bp_codec.cpp)
    target_compile_definitions(strix-handoff-tests PRIVATE STRIX_HANDOFF_TESTING=1)
    target_include_directories(strix-handoff-tests PRIVATE include)
    target_link_libraries(strix-handoff-tests PRIVATE Threads::Threads)
    target_compile_features(strix-handoff-tests PRIVATE cxx_std_20)
    if(WIN32)
        target_link_libraries(strix-handoff-tests PRIVATE ws2_32)
    endif()
    strix_target_warnings(strix-handoff-tests)
    add_test(NAME strix-handoff-tests COMMAND strix-handoff-tests)
    # cooperative import cut (strix/handoff_split.hpp): local prefill of [0, q) vs the wire time of [q, P)
    add_executable(strix-handoff-split-tests tests/handoff_split_tests.cpp)
    target_include_directories(strix-handoff-split-tests PRIVATE include)
    target_compile_features(strix-handoff-split-tests PRIVATE cxx_std_20)
    strix_target_warnings(strix-handoff-split-tests)
    add_test(NAME strix-handoff-split-tests COMMAND strix-handoff-split-tests)

    add_executable(strix-known-prompt-chunks-tests tests/known_prompt_chunks_tests.cpp)
    target_link_libraries(strix-known-prompt-chunks-tests PRIVATE strix_core)
    strix_target_warnings(strix-known-prompt-chunks-tests)
    add_test(NAME strix-known-prompt-chunks-tests COMMAND strix-known-prompt-chunks-tests)
    add_executable(strix-prefill-row-liveness-tests tests/prefill_row_liveness_tests.cpp)
    target_include_directories(strix-prefill-row-liveness-tests PRIVATE include)
    target_compile_features(strix-prefill-row-liveness-tests PRIVATE cxx_std_20)
    strix_target_warnings(strix-prefill-row-liveness-tests)
    add_test(NAME strix-prefill-row-liveness-tests COMMAND strix-prefill-row-liveness-tests)
    add_executable(strix-serial-prompt-plan-tests tests/serial_prompt_plan_tests.cpp)
    target_link_libraries(strix-serial-prompt-plan-tests PRIVATE strix_core)
    strix_target_warnings(strix-serial-prompt-plan-tests)
    foreach(schedule IN ITEMS 2 4 16 20)
        add_test(NAME strix-serial-prompt-plan-sched-${schedule} COMMAND strix-serial-prompt-plan-tests ${schedule})
    endforeach()
    add_executable(strix-serve-config-tests tests/serve_config_tests.cpp)
    target_link_libraries(strix-serve-config-tests PRIVATE strix_core)
    strix_target_warnings(strix-serve-config-tests)
    add_test(NAME strix-serve-config-tests COMMAND strix-serve-config-tests)
    if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
        add_executable(strix-serve-config-race-tests tests/serve_config_race_tests.cpp)
        target_link_libraries(strix-serve-config-race-tests PRIVATE strix_serve_config)
        target_link_options(strix-serve-config-race-tests PRIVATE -Wl,--wrap=stat -Wl,--wrap=fstat)
        strix_target_warnings(strix-serve-config-race-tests)
        add_test(NAME strix-serve-config-race-tests COMMAND strix-serve-config-race-tests)
        set_tests_properties(strix-serve-config-race-tests PROPERTIES TIMEOUT 10)
    endif()
    add_executable(strix-serve-http-wire-tests tests/serve_http_wire_tests.cpp)
    target_include_directories(strix-serve-http-wire-tests PRIVATE include src/cuda/models/qwen)
    target_compile_features(strix-serve-http-wire-tests PRIVATE cxx_std_20)
    target_link_libraries(strix-serve-http-wire-tests PRIVATE Threads::Threads strix_serve_json)
    if(WIN32)
        target_link_libraries(strix-serve-http-wire-tests PRIVATE ws2_32)
    endif()
    strix_target_warnings(strix-serve-http-wire-tests)
    add_test(NAME strix-serve-http-wire-tests COMMAND strix-serve-http-wire-tests)
    set_tests_properties(strix-serve-http-wire-tests PROPERTIES TIMEOUT 60)
    if(NOT WIN32)
        add_executable(strix-serve-http-keepalive-tests tests/serve_http_keepalive_tests.cpp src/serve/http_client.cpp)
        target_include_directories(strix-serve-http-keepalive-tests PRIVATE include)
        target_compile_features(strix-serve-http-keepalive-tests PRIVATE cxx_std_20)
        target_link_libraries(strix-serve-http-keepalive-tests PRIVATE Threads::Threads)
        strix_target_warnings(strix-serve-http-keepalive-tests)
        add_test(NAME strix-serve-http-keepalive-tests COMMAND strix-serve-http-keepalive-tests)
        set_tests_properties(strix-serve-http-keepalive-tests PROPERTIES TIMEOUT 60)
    endif()
    add_executable(strix-http-slot-capacity-tests tests/http_slot_capacity_tests.cpp)
    target_link_libraries(strix-http-slot-capacity-tests PRIVATE strix_core)
    strix_target_warnings(strix-http-slot-capacity-tests)
    add_test(NAME strix-http-slot-capacity-tests COMMAND strix-http-slot-capacity-tests)
    add_executable(strix-qwen-cli-http-parity-tests tests/qwen_cli_http_parity_tests.cpp)
    target_link_libraries(strix-qwen-cli-http-parity-tests PRIVATE strix_core)
    strix_target_warnings(strix-qwen-cli-http-parity-tests)
    add_test(NAME strix-qwen-cli-http-parity-tests COMMAND strix-qwen-cli-http-parity-tests)
    set_tests_properties(strix-qwen-cli-http-parity-tests PROPERTIES LABELS "cpu" TIMEOUT 60)
    add_executable(strix-session-reservation-tests tests/session_reservation_tests.cpp)
    target_include_directories(strix-session-reservation-tests PRIVATE include)
    target_compile_features(strix-session-reservation-tests PRIVATE cxx_std_20)
    strix_target_warnings(strix-session-reservation-tests)
    add_test(NAME strix-session-reservation-tests COMMAND strix-session-reservation-tests)
    add_executable(strix-qwen-mtp-defer-tests tests/qwen_mtp_defer_tests.cpp)
    target_include_directories(strix-qwen-mtp-defer-tests PRIVATE include)
    target_compile_features(strix-qwen-mtp-defer-tests PRIVATE cxx_std_20)
    strix_target_warnings(strix-qwen-mtp-defer-tests)
    add_test(NAME strix-qwen-mtp-defer-tests COMMAND strix-qwen-mtp-defer-tests)
    strix_find_python_interpreter(QUIET)
    if(Python3_Interpreter_FOUND)
        add_test(NAME strix-qwen-serve-bench-tests
            COMMAND "${Python3_EXECUTABLE}" -B "${CMAKE_SOURCE_DIR}/tests/qwen_serve_bench_tests.py")
    endif()
    add_executable(strix-qwen-yarn-schedule-tests tests/qwen_yarn_schedule_tests.cpp)
    target_compile_definitions(strix-qwen-yarn-schedule-tests PRIVATE STRIX_HAS_EXPERIMENTAL_Q4K_A8_RUNTIME=1)
    target_link_libraries(strix-qwen-yarn-schedule-tests PRIVATE strix_core)
    strix_target_warnings(strix-qwen-yarn-schedule-tests)
    foreach(schedule 0 8 13 16 12)
        add_test(NAME strix-qwen-yarn-schedule-${schedule} COMMAND strix-qwen-yarn-schedule-tests)
        set_tests_properties(strix-qwen-yarn-schedule-${schedule} PROPERTIES ENVIRONMENT "STRIX_QPF2K_SCHED=${schedule}")
    endforeach()

    add_executable(strix-wmma-tiled-panel-tests tests/wmma_tiled_panel_tests.cpp)
    target_include_directories(strix-wmma-tiled-panel-tests PRIVATE src)
    target_compile_features(strix-wmma-tiled-panel-tests PRIVATE cxx_std_20)
    strix_target_warnings(strix-wmma-tiled-panel-tests)
    add_test(NAME strix-wmma-tiled-panel-tests COMMAND strix-wmma-tiled-panel-tests)

    add_executable(strix-hip-prefill-pool-host-tests tests/hip_prefill_pool_host_tests.cpp)
    target_include_directories(strix-hip-prefill-pool-host-tests PRIVATE tests/stubs/hip_prefill_pool src include)
    target_link_libraries(strix-hip-prefill-pool-host-tests PRIVATE Threads::Threads)
    target_compile_features(strix-hip-prefill-pool-host-tests PRIVATE cxx_std_20)
    strix_target_warnings(strix-hip-prefill-pool-host-tests)
    add_test(NAME strix-hip-prefill-pool-host-tests COMMAND strix-hip-prefill-pool-host-tests)
    add_executable(strix-dispatch-keepalive-tests tests/dispatch_keepalive_tests.cpp)
    target_include_directories(strix-dispatch-keepalive-tests PRIVATE include)
    target_link_libraries(strix-dispatch-keepalive-tests PRIVATE Threads::Threads)
    target_compile_features(strix-dispatch-keepalive-tests PRIVATE cxx_std_20)
    strix_target_warnings(strix-dispatch-keepalive-tests)
    add_test(NAME strix-dispatch-keepalive-tests COMMAND strix-dispatch-keepalive-tests)
    if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
        add_executable(strix-dist-gpu-direct-setup-tests tests/dist_gpu_direct_setup_tests.cpp src/dist_gpu_direct_setup.cpp)
        target_include_directories(strix-dist-gpu-direct-setup-tests PRIVATE tests/stubs/dist_communicator include src)
        target_compile_features(strix-dist-gpu-direct-setup-tests PRIVATE cxx_std_20)
        target_link_libraries(strix-dist-gpu-direct-setup-tests PRIVATE Threads::Threads)
        strix_target_warnings(strix-dist-gpu-direct-setup-tests)
        add_test(NAME strix-dist-gpu-direct-setup-tests COMMAND strix-dist-gpu-direct-setup-tests)
        set_tests_properties(strix-dist-gpu-direct-setup-tests PROPERTIES TIMEOUT 30)

        add_executable(strix-dist-gpu-direct-order-tests tests/dist_gpu_direct_order_tests.cpp src/dist_gpu_direct.cpp src/linux_gpu_queue.cpp)
        target_include_directories(strix-dist-gpu-direct-order-tests PRIVATE tests/stubs/dist_communicator include src)
        target_compile_features(strix-dist-gpu-direct-order-tests PRIVATE cxx_std_20)
        target_link_libraries(strix-dist-gpu-direct-order-tests PRIVATE Threads::Threads)
        strix_target_warnings(strix-dist-gpu-direct-order-tests)
        add_test(NAME strix-dist-gpu-direct-order-tests COMMAND strix-dist-gpu-direct-order-tests)
        set_tests_properties(strix-dist-gpu-direct-order-tests PROPERTIES TIMEOUT 30)

        add_executable(strix-dist-copy-safety-tests tests/dist_copy_safety_tests.cpp)
        target_include_directories(strix-dist-copy-safety-tests PRIVATE tests/stubs/dist_communicator include src)
        target_compile_features(strix-dist-copy-safety-tests PRIVATE cxx_std_20)
        strix_target_warnings(strix-dist-copy-safety-tests)
        add_test(NAME strix-dist-copy-safety-tests COMMAND strix-dist-copy-safety-tests)

        add_executable(strix-linux-gpu-queue-safety-tests tests/linux_gpu_queue_safety_tests.cpp src/linux_gpu_queue.cpp)
        target_include_directories(strix-linux-gpu-queue-safety-tests PRIVATE include)
        target_compile_features(strix-linux-gpu-queue-safety-tests PRIVATE cxx_std_20)
        strix_target_warnings(strix-linux-gpu-queue-safety-tests)
        add_test(NAME strix-linux-gpu-queue-safety-tests COMMAND strix-linux-gpu-queue-safety-tests)
        # dist::Communicator exchange contract on the host (CPU HIP stub, in-process pair): exchange_host/exchange
        # interchangeable with deferred CRCs, one-way transfer() on every route.
        add_executable(strix-dist-exchange-contract-tests tests/dist_exchange_contract_tests.cpp src/dist_communicator.cpp
            src/serve/json.cpp)
        target_include_directories(strix-dist-exchange-contract-tests PRIVATE tests/stubs/dist_communicator include src)
        target_link_libraries(strix-dist-exchange-contract-tests PRIVATE Threads::Threads)
        target_compile_features(strix-dist-exchange-contract-tests PRIVATE cxx_std_20)
        strix_target_warnings(strix-dist-exchange-contract-tests)
        # Keep this host-only transport contract under ASan/UBSan in Linux CI: the stub pair must never
        # hide a bad buffer lifetime, data race-induced use-after-free, or out-of-bounds trailer.
        # These flags apply to this test executable only, never to the engine or kernel targets.
        if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
            target_compile_options(strix-dist-exchange-contract-tests PRIVATE -fsanitize=address,undefined -fno-omit-frame-pointer)
            target_link_options(strix-dist-exchange-contract-tests PRIVATE -fsanitize=address,undefined)
        endif()
        add_test(NAME strix-dist-exchange-contract-tests COMMAND strix-dist-exchange-contract-tests)
        set_tests_properties(strix-dist-exchange-contract-tests PROPERTIES TIMEOUT 120)
        # Per-stream integrity of the USB4 host transport (sequence + CRC + acknowledgement + resend): two ranks
        # through a relay that drops, damages and duplicates 4 KiB frames; every byte arrives or the error is named.
        add_executable(strix-dist-stream-link-tests tests/dist_stream_link_tests.cpp src/dist_communicator.cpp src/serve/json.cpp)
        target_include_directories(strix-dist-stream-link-tests PRIVATE tests/stubs/dist_communicator include src)
        target_link_libraries(strix-dist-stream-link-tests PRIVATE Threads::Threads)
        target_compile_features(strix-dist-stream-link-tests PRIVATE cxx_std_20)
        strix_target_warnings(strix-dist-stream-link-tests)
        add_test(NAME strix-dist-stream-link-tests COMMAND strix-dist-stream-link-tests)
        set_tests_properties(strix-dist-stream-link-tests PROPERTIES TIMEOUT 120)
    endif()
    add_executable(strix-hip-prefill-call-shapes-host-tests tests/hip_prefill_call_shapes_host_tests.cpp)
    target_include_directories(strix-hip-prefill-call-shapes-host-tests PRIVATE tests/stubs/hip_prefill_pool src apps)
    target_link_libraries(strix-hip-prefill-call-shapes-host-tests PRIVATE strix_core)
    strix_target_warnings(strix-hip-prefill-call-shapes-host-tests)
    foreach(schedule IN ITEMS 0 12 28)
        add_test(NAME strix-hip-prefill-call-shapes-${schedule}
            COMMAND strix-hip-prefill-call-shapes-host-tests ${schedule})
    endforeach()
    add_executable(strix-qwen-startup-policy-tests tests/qwen_startup_policy_tests.cpp)
    target_link_libraries(strix-qwen-startup-policy-tests PRIVATE strix_core strix_serve)
    strix_target_warnings(strix-qwen-startup-policy-tests)
    add_test(NAME strix-qwen-startup-policy-tests COMMAND strix-qwen-startup-policy-tests)
    add_executable(strix-flash-tile-schedule-tests tests/attn_core/flash_tile_schedule_tests.cpp)
    target_include_directories(strix-flash-tile-schedule-tests PRIVATE src include)
    target_compile_features(strix-flash-tile-schedule-tests PRIVATE cxx_std_20)
    target_compile_options(strix-flash-tile-schedule-tests PRIVATE
        $<$<CXX_COMPILER_ID:GNU,Clang>:-ffp-contract=off> $<$<CXX_COMPILER_ID:MSVC>:/fp:strict>)
    strix_target_warnings(strix-flash-tile-schedule-tests)
    add_test(NAME strix-flash-tile-schedule-tests COMMAND strix-flash-tile-schedule-tests)

    add_executable(strix-qsa-decode-split-k-host-tests tests/qsa_decode_split_k_host_tests.cpp)
    target_include_directories(strix-qsa-decode-split-k-host-tests PRIVATE src)
    target_compile_features(strix-qsa-decode-split-k-host-tests PRIVATE cxx_std_20)
    strix_target_warnings(strix-qsa-decode-split-k-host-tests)
    add_test(NAME strix-qsa-decode-split-k-host-tests COMMAND strix-qsa-decode-split-k-host-tests)
    set_tests_properties(strix-qsa-decode-split-k-host-tests PROPERTIES LABELS cpu)

    add_executable(strix-qsa-grouped-split-k-host-tests tests/qsa_grouped_split_k_host_tests.cpp)
    target_include_directories(strix-qsa-grouped-split-k-host-tests PRIVATE src)
    target_compile_features(strix-qsa-grouped-split-k-host-tests PRIVATE cxx_std_20)
    strix_target_warnings(strix-qsa-grouped-split-k-host-tests)
    add_test(NAME strix-qsa-grouped-split-k-host-tests COMMAND strix-qsa-grouped-split-k-host-tests)
    set_tests_properties(strix-qsa-grouped-split-k-host-tests PROPERTIES LABELS cpu)

    # Work model of the batched QSA attend per tile height (strix::QsaAttendTileWork): the eight-row tile never runs fewer
    # compute steps than the two four-row tiles of its rows and saves at most half of their chunk fetches.
    add_executable(strix-qsa-attend-tile-work-tests tests/qsa_attend_tile_work_tests.cpp)
    target_include_directories(strix-qsa-attend-tile-work-tests PRIVATE include)
    target_compile_features(strix-qsa-attend-tile-work-tests PRIVATE cxx_std_20)
    strix_target_warnings(strix-qsa-attend-tile-work-tests)
    add_test(NAME strix-qsa-attend-tile-work-tests COMMAND strix-qsa-attend-tile-work-tests)
    set_tests_properties(strix-qsa-attend-tile-work-tests PROPERTIES LABELS cpu)

    add_executable(strix-qsa-index-score-host-tests tests/qsa_index_score_host_tests.cpp)
    target_include_directories(strix-qsa-index-score-host-tests PRIVATE include)
    target_compile_features(strix-qsa-index-score-host-tests PRIVATE cxx_std_20)
    if(NOT MSVC)
        target_compile_options(strix-qsa-index-score-host-tests PRIVATE -ffp-contract=off)
    endif()
    strix_target_warnings(strix-qsa-index-score-host-tests)
    add_test(NAME strix-qsa-index-score-host-tests COMMAND strix-qsa-index-score-host-tests)
    add_executable(strix-moe-routed-merge-host-tests tests/moe_routed_merge_host_tests.cpp)
    target_include_directories(strix-moe-routed-merge-host-tests PRIVATE include src)
    target_compile_features(strix-moe-routed-merge-host-tests PRIVATE cxx_std_20)
    if(NOT MSVC)
        target_compile_options(strix-moe-routed-merge-host-tests PRIVATE -ffp-contract=off)
    endif()
    strix_target_warnings(strix-moe-routed-merge-host-tests)
    add_test(NAME strix-moe-routed-merge-host-tests COMMAND strix-moe-routed-merge-host-tests)
    set_tests_properties(strix-moe-routed-merge-host-tests PROPERTIES LABELS cpu)
    add_executable(strix-qwen-effective-config-tests tests/qwen_effective_config_tests.cpp)
    add_executable(strix-weight-pack-tests tests/weight_pack_tests.cpp)
    target_include_directories(strix-weight-pack-tests PRIVATE include)
    target_link_libraries(strix-weight-pack-tests PRIVATE strix_serve_json strix_test_gguf)
    target_compile_features(strix-weight-pack-tests PRIVATE cxx_std_20)
    strix_target_warnings(strix-weight-pack-tests)
    add_test(NAME strix-weight-pack-tests COMMAND strix-weight-pack-tests)
    set_tests_properties(strix-weight-pack-tests PROPERTIES LABELS "cpu")
    add_executable(strix-gguf-fused-rows-tests tests/gguf_fused_rows_tests.cpp)
    target_include_directories(strix-gguf-fused-rows-tests PRIVATE include)
    target_link_libraries(strix-gguf-fused-rows-tests PRIVATE strix_core)
    target_compile_features(strix-gguf-fused-rows-tests PRIVATE cxx_std_20)
    strix_target_warnings(strix-gguf-fused-rows-tests)
    add_test(NAME strix-gguf-fused-rows-tests COMMAND strix-gguf-fused-rows-tests)
    set_tests_properties(strix-gguf-fused-rows-tests PROPERTIES LABELS "cpu")
    add_executable(strix-mtp-draft-forms-tests tests/mtp_draft_forms_tests.cpp)
    target_include_directories(strix-mtp-draft-forms-tests PRIVATE include)
    target_compile_features(strix-mtp-draft-forms-tests PRIVATE cxx_std_20)
    strix_target_warnings(strix-mtp-draft-forms-tests)
    add_test(NAME strix-mtp-draft-forms-tests COMMAND strix-mtp-draft-forms-tests)
    set_tests_properties(strix-mtp-draft-forms-tests PROPERTIES LABELS "cpu")
    add_executable(strix-qwen-mtp-v2-shape-tests tests/qwen_mtp_v2_shape_tests.cpp)
    target_include_directories(strix-qwen-mtp-v2-shape-tests PRIVATE include)
    target_compile_features(strix-qwen-mtp-v2-shape-tests PRIVATE cxx_std_20)
    strix_target_warnings(strix-qwen-mtp-v2-shape-tests)
    add_test(NAME strix-qwen-mtp-v2-shape-tests COMMAND strix-qwen-mtp-v2-shape-tests)
    set_tests_properties(strix-qwen-mtp-v2-shape-tests PROPERTIES LABELS "cpu")
    add_executable(strix-qwen-hc-dag-tests tests/qwen_hc_dag_tests.cpp)
    target_include_directories(strix-qwen-hc-dag-tests PRIVATE include)
    target_compile_features(strix-qwen-hc-dag-tests PRIVATE cxx_std_20)
    strix_target_warnings(strix-qwen-hc-dag-tests)
    add_test(NAME strix-qwen-hc-dag-tests COMMAND strix-qwen-hc-dag-tests)
    set_tests_properties(strix-qwen-hc-dag-tests PROPERTIES LABELS "cpu")
    # CUDA Qwen exp engine shapes (include/strix/cuda/qwen_exp_shape.hpp): the spec rows, and the exact HC DAG of the
    # Qwen4-35B-A3B build (STRIX_QWEN_EXP_SHAPE=1, the same test source as the Flash Next one above).
    add_executable(strix-qwen-exp-shape-tests tests/qwen_exp_shape_tests.cpp)
    target_link_libraries(strix-qwen-exp-shape-tests PRIVATE strix_core)
    target_compile_features(strix-qwen-exp-shape-tests PRIVATE cxx_std_20)
    strix_target_warnings(strix-qwen-exp-shape-tests)
    add_test(NAME strix-qwen-exp-shape-tests COMMAND strix-qwen-exp-shape-tests)
    set_tests_properties(strix-qwen-exp-shape-tests PROPERTIES LABELS "cpu")
    # Compiled head widths of the shared CUDA attention paths, read from the model_data headers
    # (include/strix/attn/head_shapes.hpp): every described model keeps its old admission on each path.
    add_executable(strix-attn-head-shapes-tests tests/attn_head_shapes_tests.cpp)
    target_include_directories(strix-attn-head-shapes-tests PRIVATE include src)
    target_compile_features(strix-attn-head-shapes-tests PRIVATE cxx_std_20)
    strix_target_warnings(strix-attn-head-shapes-tests)
    add_test(NAME strix-attn-head-shapes-tests COMMAND strix-attn-head-shapes-tests)
    set_tests_properties(strix-attn-head-shapes-tests PROPERTIES LABELS "cpu")
    add_executable(strix-qwen-hc-dag-tests-qwen4 tests/qwen_hc_dag_tests.cpp)
    target_include_directories(strix-qwen-hc-dag-tests-qwen4 PRIVATE include)
    target_compile_features(strix-qwen-hc-dag-tests-qwen4 PRIVATE cxx_std_20)
    target_compile_definitions(strix-qwen-hc-dag-tests-qwen4 PRIVATE STRIX_QWEN_EXP_SHAPE=1)
    strix_target_warnings(strix-qwen-hc-dag-tests-qwen4)
    add_test(NAME strix-qwen-hc-dag-tests-qwen4 COMMAND strix-qwen-hc-dag-tests-qwen4)
    set_tests_properties(strix-qwen-hc-dag-tests-qwen4 PROPERTIES LABELS "cpu")
    add_executable(strix-nvfp4-a8-pack-tests tests/nvfp4_a8_pack_tests.cpp)
    target_link_libraries(strix-nvfp4-a8-pack-tests PRIVATE strix_core strix-weight)
    strix_target_warnings(strix-nvfp4-a8-pack-tests)
    add_test(NAME strix-nvfp4-a8-pack-tests COMMAND strix-nvfp4-a8-pack-tests)
    set_tests_properties(strix-nvfp4-a8-pack-tests PROPERTIES LABELS "cpu")
    add_executable(strix-qwen-router-bf16-tests tests/qwen_router_bf16_tests.cpp)
    target_link_libraries(strix-qwen-router-bf16-tests PRIVATE strix_core strix_serve)
    strix_target_warnings(strix-qwen-router-bf16-tests)
    add_test(NAME strix-qwen-router-bf16-tests COMMAND strix-qwen-router-bf16-tests)
    set_tests_properties(strix-qwen-router-bf16-tests PROPERTIES LABELS "cpu")
    add_executable(strix-onfly-i4-tests tests/onfly_i4_tests.cpp)
    target_link_libraries(strix-onfly-i4-tests PRIVATE strix_core strix_serve)
    target_include_directories(strix-onfly-i4-tests PRIVATE src)
    strix_target_warnings(strix-onfly-i4-tests)
    add_test(NAME strix-onfly-i4-tests COMMAND strix-onfly-i4-tests)
    set_tests_properties(strix-onfly-i4-tests PROPERTIES LABELS "cpu")
    add_executable(strix-q8-0-transpose-tests tests/q8_0_transpose_tests.cpp)
    target_link_libraries(strix-q8-0-transpose-tests PRIVATE strix_core)
    target_include_directories(strix-q8-0-transpose-tests PRIVATE src)
    strix_target_warnings(strix-q8-0-transpose-tests)
    add_test(NAME strix-q8-0-transpose-tests COMMAND strix-q8-0-transpose-tests)
    set_tests_properties(strix-q8-0-transpose-tests PROPERTIES LABELS "cpu")
    add_executable(strix-iu4-gptq-tests tests/iu4_gptq_tests.cpp)
    target_include_directories(strix-iu4-gptq-tests PRIVATE src)
    target_link_libraries(strix-iu4-gptq-tests PRIVATE strix_core Threads::Threads)
    strix_target_warnings(strix-iu4-gptq-tests)
    add_test(NAME strix-iu4-gptq-tests COMMAND strix-iu4-gptq-tests)
    set_tests_properties(strix-iu4-gptq-tests PROPERTIES LABELS "cpu")
    add_executable(strix-q6p-onfly-tests tests/q6p_onfly_tests.cpp)
    target_link_libraries(strix-q6p-onfly-tests PRIVATE strix_core)
    target_include_directories(strix-q6p-onfly-tests PRIVATE src)
    strix_target_warnings(strix-q6p-onfly-tests)
    add_test(NAME strix-q6p-onfly-tests COMMAND strix-q6p-onfly-tests)
    set_tests_properties(strix-q6p-onfly-tests PROPERTIES LABELS "cpu")
    add_executable(strix-onfly-i4-route-tests tests/onfly_i4_route_tests.cpp)
    target_link_libraries(strix-onfly-i4-route-tests PRIVATE strix_core strix_serve)
    target_include_directories(strix-onfly-i4-route-tests PRIVATE src)
    strix_target_warnings(strix-onfly-i4-route-tests)
    add_test(NAME strix-onfly-i4-route-tests COMMAND strix-onfly-i4-route-tests)
    set_tests_properties(strix-onfly-i4-route-tests PROPERTIES LABELS "cpu" TIMEOUT 30)
    add_executable(strix-session-drafter-discovery-tests tests/session_drafter_discovery_tests.cpp)
    target_compile_features(strix-session-drafter-discovery-tests PRIVATE cxx_std_20)
    target_include_directories(strix-session-drafter-discovery-tests PRIVATE include)
    target_link_libraries(strix-session-drafter-discovery-tests PRIVATE strix_core)
    strix_target_warnings(strix-session-drafter-discovery-tests)
    add_test(NAME strix-session-drafter-discovery-tests COMMAND strix-session-drafter-discovery-tests)
    set_tests_properties(strix-session-drafter-discovery-tests PROPERTIES LABELS "cpu")
    add_executable(strix-qwen-mtp-bundle-tests tests/qwen_mtp_bundle_tests.cpp)
    target_link_libraries(strix-qwen-mtp-bundle-tests PRIVATE strix_core)
    strix_target_warnings(strix-qwen-mtp-bundle-tests)
    add_test(NAME strix-qwen-mtp-bundle-tests COMMAND strix-qwen-mtp-bundle-tests
        ${CMAKE_CURRENT_SOURCE_DIR}/recipes/qwen-distill-g-yarn.mtp-bundle.json)
    set_tests_properties(strix-qwen-mtp-bundle-tests PROPERTIES LABELS "cpu")
    add_executable(strix-mtp-draft-projections-tests tests/mtp_draft_projections_tests.cpp)
    target_link_libraries(strix-mtp-draft-projections-tests PRIVATE strix_core)
    strix_target_warnings(strix-mtp-draft-projections-tests)
    add_test(NAME strix-mtp-draft-projections-tests COMMAND strix-mtp-draft-projections-tests)
    set_tests_properties(strix-mtp-draft-projections-tests PROPERTIES LABELS "cpu")
    target_compile_definitions(strix-qwen-effective-config-tests PRIVATE STRIX_HAS_EXPERIMENTAL_Q4K_A8_RUNTIME=1
        STRIX_QWEN_CACHE_REFERENCE="${CMAKE_CURRENT_SOURCE_DIR}/tests/qwen_cache_public_main_reference.txt"
        STRIX_QWEN_MTP_RECIPE="${CMAKE_CURRENT_SOURCE_DIR}/recipes/qwen-distill-g-yarn.mtp-bundle.json")
    target_link_libraries(strix-qwen-effective-config-tests PRIVATE strix_core strix_serve)
    strix_target_warnings(strix-qwen-effective-config-tests)
    add_test(NAME strix-qwen-effective-config-tests COMMAND strix-qwen-effective-config-tests)
    add_test(NAME strix-qwen-moe-topk-route-tests COMMAND strix-qwen-effective-config-tests --moe-expansion)
    set_tests_properties(strix-qwen-moe-topk-route-tests PROPERTIES LABELS "cpu;moe;profile")
    add_test(NAME strix-qwen-pair-deploy-context-tests COMMAND strix-qwen-effective-config-tests --pair-deploy-context)
    add_test(NAME strix-qwen-pair-mode-disaggregate-tests COMMAND strix-qwen-effective-config-tests --pair-mode-disaggregate)
    add_test(NAME strix-qwen-yarn-owner-inventory-tests COMMAND strix-qwen-effective-config-tests --yarn-owner-inventory)
    add_test(NAME strix-qwen-serve-prefill-admission-tests COMMAND strix-qwen-effective-config-tests --serve-prefill-admission)
    add_executable(strix-compact-stage-images-tests tests/compact_stage_images_tests.cpp)
    target_link_libraries(strix-compact-stage-images-tests PRIVATE strix_core)
    strix_target_warnings(strix-compact-stage-images-tests)
    add_test(NAME strix-compact-stage-images-tests COMMAND strix-compact-stage-images-tests)
    add_executable(strix-qpf2k-defaults-tests tests/qpf2k_defaults_tests.cpp)
    target_include_directories(strix-qpf2k-defaults-tests PRIVATE apps)
    target_link_libraries(strix-qpf2k-defaults-tests PRIVATE strix_core)
    strix_target_warnings(strix-qpf2k-defaults-tests)
    add_executable(strix-qwen-allon-tests tests/qwen_allon_tests.cpp)
    target_link_libraries(strix-qwen-allon-tests PRIVATE strix_core)
    strix_target_warnings(strix-qwen-allon-tests)
    add_test(NAME strix-qwen-allon-tests COMMAND strix-qwen-allon-tests)
    add_test(NAME strix-qpf2k-defaults-tests COMMAND strix-qpf2k-defaults-tests)
    add_test(NAME strix-qpf2k-readers-gsq-first COMMAND strix-qpf2k-defaults-tests --gsq-first)
    add_test(NAME strix-qpf2k-readers-ordinary-first COMMAND strix-qpf2k-defaults-tests --ordinary-first)
    add_executable(strix-offline-compile-provenance-tests tests/offline_compile_provenance_tests.cpp)
    target_link_libraries(strix-offline-compile-provenance-tests PRIVATE strix_core)
    strix_target_warnings(strix-offline-compile-provenance-tests)
    add_test(NAME offline-compile-provenance COMMAND strix-offline-compile-provenance-tests)
    add_executable(strix-offline-tuning-preparation-tests tests/offline_tuning_preparation_tests.cpp)
    target_link_libraries(strix-offline-tuning-preparation-tests PRIVATE strix_core)
    strix_target_warnings(strix-offline-tuning-preparation-tests)
    add_test(NAME strix-offline-tuning-preparation-tests COMMAND strix-offline-tuning-preparation-tests)
    add_executable(strix-offline-tuning-cache-tests tests/offline_tuning_cache_tests.cpp)
    target_link_libraries(strix-offline-tuning-cache-tests PRIVATE strix_core)
    strix_target_warnings(strix-offline-tuning-cache-tests)
    add_test(NAME strix-offline-tuning-cache-tests COMMAND strix-offline-tuning-cache-tests)
    if(UNIX)
        add_executable(strix-startup-markers-tests tests/startup_markers_tests.cpp)
        target_link_libraries(strix-startup-markers-tests PRIVATE strix_core)
        strix_target_warnings(strix-startup-markers-tests)
        add_test(NAME strix-startup-markers-tests COMMAND strix-startup-markers-tests)
    endif()
    add_executable(strix-generation-output-tests tests/generation_output_tests.cpp)
    target_link_libraries(strix-generation-output-tests PRIVATE strix_core)
    strix_target_warnings(strix-generation-output-tests)
    add_test(NAME strix-generation-output-tests COMMAND strix-generation-output-tests)
    add_executable(strix-greedy-reply-contract-tests tests/greedy_reply_contract_tests.cpp)
    target_compile_features(strix-greedy-reply-contract-tests PRIVATE cxx_std_20)
    target_include_directories(strix-greedy-reply-contract-tests PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
    strix_target_warnings(strix-greedy-reply-contract-tests)
    add_test(NAME strix-greedy-reply-contract-tests COMMAND strix-greedy-reply-contract-tests)
    add_executable(strix-logprob-partials-tests tests/logprob_partials_tests.cpp)
    target_link_libraries(strix-logprob-partials-tests PRIVATE strix_core)
    strix_target_warnings(strix-logprob-partials-tests)
    add_test(NAME strix-logprob-partials-tests COMMAND strix-logprob-partials-tests)
    add_executable(strix-greedy-serving-scheduler-tests tests/greedy_serving_scheduler_tests.cpp)
    target_link_libraries(strix-greedy-serving-scheduler-tests PRIVATE strix_core)
    strix_target_warnings(strix-greedy-serving-scheduler-tests)
    add_test(NAME strix-greedy-serving-scheduler-tests COMMAND strix-greedy-serving-scheduler-tests)
    add_executable(strix-execution-telemetry-tests tests/execution_telemetry_tests.cpp)
    target_link_libraries(strix-execution-telemetry-tests PRIVATE strix_core)
    strix_target_warnings(strix-execution-telemetry-tests)
    add_test(NAME strix-execution-telemetry-tests COMMAND strix-execution-telemetry-tests)
    # Diagnostic-only byte permutation. It is never linked into the decoder.
    add_library(strix_hc_repacked_down_pack STATIC src/hc_repacked_down_pack.cpp)
    target_include_directories(strix_hc_repacked_down_pack PUBLIC include)
    target_compile_features(strix_hc_repacked_down_pack PUBLIC cxx_std_20)
    target_link_libraries(strix_hc_repacked_down_pack PUBLIC strix_core)
    strix_target_warnings(strix_hc_repacked_down_pack)
    add_executable(strix-hc-repacked-down-pack-tests tests/hc_repacked_down_pack_tests.cpp)
    target_link_libraries(strix-hc-repacked-down-pack-tests PRIVATE strix_hc_repacked_down_pack)
    strix_target_warnings(strix-hc-repacked-down-pack-tests)
    add_test(NAME strix-hc-repacked-down-pack-tests COMMAND strix-hc-repacked-down-pack-tests)

    add_executable(strix-q8-decode-layout-tests tests/q8_decode_layout_tests.cpp)
    target_include_directories(strix-q8-decode-layout-tests PRIVATE include)
    target_compile_features(strix-q8-decode-layout-tests PRIVATE cxx_std_20)
    strix_target_warnings(strix-q8-decode-layout-tests)
    add_test(NAME strix-q8-decode-layout-tests COMMAND strix-q8-decode-layout-tests)
    set_tests_properties(strix-q8-decode-layout-tests PROPERTIES LABELS "cpu")
    add_executable(strix-q8-weight-projection-organization-tests tests/q8_weight_projection_organization_tests.cpp)
    target_link_libraries(strix-q8-weight-projection-organization-tests PRIVATE strix_core)
    strix_target_warnings(strix-q8-weight-projection-organization-tests)
    add_test(NAME strix-q8-weight-projection-organization-tests COMMAND strix-q8-weight-projection-organization-tests)
    add_executable(strix-hc-projection-prefetch-tests tests/hc_projection_prefetch_tests.cpp)
    target_link_libraries(strix-hc-projection-prefetch-tests PRIVATE strix_core)
    strix_target_warnings(strix-hc-projection-prefetch-tests)
    add_test(NAME strix-hc-projection-prefetch-tests COMMAND strix-hc-projection-prefetch-tests)
    add_executable(strix-model-dims-traits-host-tests tests/core/model_dims_traits_host_test.cpp)
    target_include_directories(strix-model-dims-traits-host-tests PRIVATE src)
    target_link_libraries(strix-model-dims-traits-host-tests PRIVATE strix_core)
    strix_target_warnings(strix-model-dims-traits-host-tests)
    add_test(NAME strix-model-dims-traits-host-tests COMMAND strix-model-dims-traits-host-tests)
    add_executable(strix-q8-weight-projection-options-tests tests/q8_weight_projection_options_tests.cpp)
    target_link_libraries(strix-q8-weight-projection-options-tests PRIVATE strix_core)
    strix_target_warnings(strix-q8-weight-projection-options-tests)
    add_test(NAME strix-q8-weight-projection-options-tests COMMAND strix-q8-weight-projection-options-tests)
    add_executable(strix-gdn-lm-wave8-diagnostic-contract-tests tests/gdn_lm_wave8_diagnostic_contract_tests.cpp)
    target_link_libraries(strix-gdn-lm-wave8-diagnostic-contract-tests PRIVATE strix_core)
    strix_target_warnings(strix-gdn-lm-wave8-diagnostic-contract-tests)
    add_test(NAME strix-gdn-lm-wave8-diagnostic-contract-tests COMMAND strix-gdn-lm-wave8-diagnostic-contract-tests)
    add_executable(strix-decode-optimization-profile-tests tests/decode_optimization_profile_tests.cpp)
    add_executable(strix-qwen-product-profile-tests tests/qwen_product_profile_tests.cpp)
    target_link_libraries(strix-qwen-product-profile-tests PRIVATE strix_core strix_serve)
    strix_target_warnings(strix-qwen-product-profile-tests)
    add_test(NAME strix-qwen-product-profile-tests COMMAND strix-qwen-product-profile-tests)
    add_executable(strix-qwen-profile-resolution-tests tests/qwen_profile_resolution_tests.cpp)
    target_link_libraries(strix-qwen-profile-resolution-tests PRIVATE strix_core strix_serve_json strix_model_description)
    target_compile_definitions(strix-qwen-profile-resolution-tests PRIVATE STRIX_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}")
    strix_target_warnings(strix-qwen-profile-resolution-tests)
    add_test(NAME strix-qwen-profile-resolution-tests COMMAND strix-qwen-profile-resolution-tests)
    set_tests_properties(strix-qwen-profile-resolution-tests PROPERTIES LABELS "cpu;profile" TIMEOUT 60)
    # Backend binding sequence of the route tap (read -> tap -> write back only on change), used by the CUDA routers.
    add_executable(strix-moe-route-tap-exchange-tests tests/moe_route_tap_exchange_tests.cpp)
    target_link_libraries(strix-moe-route-tap-exchange-tests PRIVATE strix_core)
    strix_target_warnings(strix-moe-route-tap-exchange-tests)
    add_test(NAME strix-moe-route-tap-exchange-tests COMMAND strix-moe-route-tap-exchange-tests)
    set_tests_properties(strix-moe-route-tap-exchange-tests PROPERTIES LABELS "cpu;gate" TIMEOUT 60)
    add_executable(strix-turbo-profile-tests tests/turbo_profile_tests.cpp)
    target_link_libraries(strix-turbo-profile-tests PRIVATE strix_core strix_serve_json)
    strix_target_warnings(strix-turbo-profile-tests)
    add_test(NAME strix-turbo-profile-tests COMMAND strix-turbo-profile-tests)
    set_tests_properties(strix-turbo-profile-tests PROPERTIES LABELS "cpu;profile" TIMEOUT 60)
    add_executable(strix-turbo-profile-tests-qwen4 tests/turbo_profile_tests.cpp)
    target_link_libraries(strix-turbo-profile-tests-qwen4 PRIVATE strix_core strix_serve_json)
    target_compile_definitions(strix-turbo-profile-tests-qwen4 PRIVATE STRIX_QWEN_EXP_SHAPE=1)
    strix_target_warnings(strix-turbo-profile-tests-qwen4)
    add_test(NAME strix-turbo-profile-tests-qwen4 COMMAND strix-turbo-profile-tests-qwen4)
    set_tests_properties(strix-turbo-profile-tests-qwen4 PROPERTIES LABELS "cpu;profile" TIMEOUT 60)
    # Each profile test takes only the tables it used before. Production
    # targets and their per-engine definitions remain separate.
    add_library(strix_test_mm_defaults OBJECT src/minimax/engine/mm_defaults.cpp)
    add_library(strix_test_ds41_profile OBJECT src/ds41_rtx_profile.cpp)
    add_library(strix_test_gemma4_profile OBJECT src/gemma4/engine/profile.cpp)
    foreach(target strix_test_mm_defaults strix_test_ds41_profile strix_test_gemma4_profile)
        target_include_directories(${target} PRIVATE src)
        target_link_libraries(${target} PRIVATE strix_core strix_serve_json)
        strix_target_warnings(${target})
    endforeach()
    add_executable(strix-turbo-bundle-tests tests/turbo_bundle_tests.cpp $<TARGET_OBJECTS:strix_test_mm_defaults>)
    target_link_libraries(strix-turbo-bundle-tests PRIVATE strix_core strix_serve_json)
    target_include_directories(strix-turbo-bundle-tests PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
    strix_target_warnings(strix-turbo-bundle-tests)
    add_test(NAME strix-turbo-bundle-tests COMMAND strix-turbo-bundle-tests)
    set_tests_properties(strix-turbo-bundle-tests PROPERTIES LABELS "cpu;profile" TIMEOUT 60)
    # One shared check of the tier word over every engine table: a qualified (or provisional) FAST row is in the
    # resolved fast set, fast != exact when one exists, exact enables no bit-changing row.
    add_executable(strix-profile-fast-set-tests tests/profile_fast_set_tests.cpp
        $<TARGET_OBJECTS:strix_test_mm_defaults> $<TARGET_OBJECTS:strix_test_ds41_profile>)
    target_link_libraries(strix-profile-fast-set-tests PRIVATE strix_core strix_serve_json)
    target_include_directories(strix-profile-fast-set-tests PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
    strix_target_warnings(strix-profile-fast-set-tests)
    add_test(NAME strix-profile-fast-set-tests COMMAND strix-profile-fast-set-tests)
    set_tests_properties(strix-profile-fast-set-tests PROPERTIES LABELS "cpu;profile" TIMEOUT 60)
    add_executable(strix-band-inventory tools/band_inventory.cpp)
    target_include_directories(strix-band-inventory PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include ${CMAKE_CURRENT_SOURCE_DIR}/src)
    target_compile_features(strix-band-inventory PRIVATE cxx_std_20)
    strix_target_warnings(strix-band-inventory)
    add_test(NAME strix-band-inventory-current COMMAND strix-band-inventory check
             ${CMAKE_CURRENT_SOURCE_DIR}/docs/band-edges.json ${CMAKE_CURRENT_SOURCE_DIR}/docs/band-edges.md)
    set_tests_properties(strix-band-inventory-current PROPERTIES LABELS "cpu;profile" TIMEOUT 60)
    # Ladder rule over every engine table: no regime resolves to a cell not measured faster than the cell below it.
    add_executable(strix-moe-prefill-profile-tests tests/moe_prefill_profile_tests.cpp)
    target_include_directories(strix-moe-prefill-profile-tests PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/include" "${CMAKE_CURRENT_SOURCE_DIR}/src")
    strix_target_warnings(strix-moe-prefill-profile-tests)
    target_compile_features(strix-moe-prefill-profile-tests PRIVATE cxx_std_20)
    add_test(NAME strix-moe-prefill-profile-tests COMMAND strix-moe-prefill-profile-tests)
    set_tests_properties(strix-moe-prefill-profile-tests PROPERTIES LABELS "cpu;profile" TIMEOUT 30)

    add_executable(strix-profile-ladder-tests tests/profile_ladder_tests.cpp
        $<TARGET_OBJECTS:strix_test_mm_defaults> $<TARGET_OBJECTS:strix_test_ds41_profile>
        $<TARGET_OBJECTS:strix_test_gemma4_profile> src/cuda/models/glm/producer/profile.cpp)
    target_link_libraries(strix-profile-ladder-tests PRIVATE strix_core strix_serve_json strix-weight strix_model_registry)
    target_include_directories(strix-profile-ladder-tests PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
    strix_target_warnings(strix-profile-ladder-tests)
    add_test(NAME strix-profile-ladder-tests COMMAND strix-profile-ladder-tests "${CMAKE_CURRENT_SOURCE_DIR}/models/registry.toml"
        "${CMAKE_CURRENT_SOURCE_DIR}/tests/golden/profile_selections.txt")
    set_tests_properties(strix-profile-ladder-tests PROPERTIES LABELS "cpu;profile" TIMEOUT 60)
    # TURBO nests FAST over every engine (generic and production resolvers, every probed regime) + TURBO gate ledger.
    add_executable(strix-profile-tier-superset-tests tests/profile_tier_superset_tests.cpp
        $<TARGET_OBJECTS:strix_test_mm_defaults> $<TARGET_OBJECTS:strix_test_ds41_profile>
        $<TARGET_OBJECTS:strix_test_gemma4_profile>)
    target_link_libraries(strix-profile-tier-superset-tests PRIVATE strix_core strix_serve_json strix-weight strix_model_registry)
    target_include_directories(strix-profile-tier-superset-tests PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
    strix_target_warnings(strix-profile-tier-superset-tests)
    add_test(NAME strix-profile-tier-superset-tests COMMAND strix-profile-tier-superset-tests
        "${CMAKE_CURRENT_SOURCE_DIR}/models/registry.toml")
    set_tests_properties(strix-profile-tier-superset-tests PROPERTIES LABELS "cpu;profile" TIMEOUT 60)

    # FAST gate v2, engine side: shared MoE route record / replay / one-ulp null tap.
    add_executable(strix-moe-route-file-tests tests/moe_route_file_tests.cpp)
    target_link_libraries(strix-moe-route-file-tests PRIVATE strix_core)
    strix_target_warnings(strix-moe-route-file-tests)
    add_test(NAME strix-moe-route-file-tests COMMAND strix-moe-route-file-tests)
    set_tests_properties(strix-moe-route-file-tests PROPERTIES LABELS "cpu;gate" TIMEOUT 60)
    add_executable(strix-moe-tile-plan-tests tests/moe_tile_plan_tests.cpp)
    target_link_libraries(strix-moe-tile-plan-tests PRIVATE strix_core)
    strix_target_warnings(strix-moe-tile-plan-tests)
    add_test(NAME strix-moe-tile-plan-tests COMMAND strix-moe-tile-plan-tests)
    set_tests_properties(strix-moe-tile-plan-tests PROPERTIES LABELS "cpu;gate" TIMEOUT 60)
    # Device state image codec (long teacher-forced references carried across processes).
    add_executable(strix-session-state-image-tests tests/session_state_image_tests.cpp)
    target_link_libraries(strix-session-state-image-tests PRIVATE strix_core)
    strix_target_warnings(strix-session-state-image-tests)
    add_test(NAME strix-session-state-image-tests COMMAND strix-session-state-image-tests)
    set_tests_properties(strix-session-state-image-tests PROPERTIES LABELS "cpu;gate" TIMEOUT 60)
    strix_find_python_interpreter(QUIET)
    if(Python3_Interpreter_FOUND)
        add_test(NAME strix-turbo-kit-tests COMMAND ${Python3_EXECUTABLE} -B
            ${CMAKE_SOURCE_DIR}/tests/turbo_kit_tests.py $<TARGET_FILE:strix-turbo-bundle-tests>)
        set_tests_properties(strix-turbo-kit-tests PROPERTIES LABELS "cpu;profile" TIMEOUT 120)
    endif()
    target_link_libraries(strix-decode-optimization-profile-tests PRIVATE strix_core)
    target_include_directories(strix-decode-optimization-profile-tests PRIVATE src)
    strix_target_warnings(strix-decode-optimization-profile-tests)
    add_test(NAME strix-decode-optimization-profile-tests COMMAND strix-decode-optimization-profile-tests)
    add_executable(strix-qwen-lever-capability-tests tests/qwen_lever_capability_tests.cpp)
    target_link_libraries(strix-qwen-lever-capability-tests PRIVATE strix_core)
    target_include_directories(strix-qwen-lever-capability-tests PRIVATE src)
    strix_target_warnings(strix-qwen-lever-capability-tests)
    add_test(NAME strix-qwen-lever-capability-tests COMMAND strix-qwen-lever-capability-tests)
    add_executable(strix-qwen-prompt-capability-tests tests/qwen_prompt_capability_tests.cpp)
    target_compile_definitions(strix-qwen-prompt-capability-tests PRIVATE STRIX_HAS_EXPERIMENTAL_Q4K_A8_RUNTIME=1)
    target_link_libraries(strix-qwen-prompt-capability-tests PRIVATE strix_core strix_serve)
    target_include_directories(strix-qwen-prompt-capability-tests PRIVATE src)
    strix_target_warnings(strix-qwen-prompt-capability-tests)
    if(MSVC)
        # These resolver fixtures keep many full decoder option sets in one stack frame.
        foreach(t strix-qwen-effective-config-tests strix-decode-optimization-profile-tests
                  strix-qwen-prompt-capability-tests)
            target_link_options(${t} PRIVATE /STACK:16777216)
        endforeach()
    endif()
    add_test(NAME strix-qwen-prompt-capability-tests COMMAND strix-qwen-prompt-capability-tests)
    add_executable(strix-moe-prompt-pass-plan-tests tests/moe_prompt_pass_plan_tests.cpp)
    target_include_directories(strix-moe-prompt-pass-plan-tests PRIVATE include)
    target_compile_features(strix-moe-prompt-pass-plan-tests PRIVATE cxx_std_20)
    strix_target_warnings(strix-moe-prompt-pass-plan-tests)
    add_test(NAME strix-moe-prompt-pass-plan-tests COMMAND strix-moe-prompt-pass-plan-tests)
    add_executable(strix-moe-route-bf16-pair-tests tests/moe_route_bf16_pair_tests.cpp)
    target_include_directories(strix-moe-route-bf16-pair-tests PRIVATE include)
    target_compile_features(strix-moe-route-bf16-pair-tests PRIVATE cxx_std_20)
    strix_target_warnings(strix-moe-route-bf16-pair-tests)
    add_test(NAME strix-moe-route-bf16-pair-tests COMMAND strix-moe-route-bf16-pair-tests)
    # Q5_1 down triplet levers on the qpf2k/moe-mi DA16 schedule (strix/moe_q51_prompt_plan.hpp): plain BF16 slots, FP16 h.
    add_executable(strix-moe-q51-prompt-plan-tests tests/moe_q51_prompt_plan_tests.cpp)
    target_include_directories(strix-moe-q51-prompt-plan-tests PRIVATE include src)
    target_compile_features(strix-moe-q51-prompt-plan-tests PRIVATE cxx_std_20)
    target_compile_options(strix-moe-q51-prompt-plan-tests PRIVATE -ffp-contract=off)
    strix_target_warnings(strix-moe-q51-prompt-plan-tests)
    add_test(NAME strix-moe-q51-prompt-plan-tests COMMAND strix-moe-q51-prompt-plan-tests)
    set_tests_properties(strix-moe-q51-prompt-plan-tests PROPERTIES LABELS "cpu;moe")
    add_executable(strix-gdn-chunk-scan-grid-tests tests/gdn_chunk_scan_grid_tests.cpp)
    target_include_directories(strix-gdn-chunk-scan-grid-tests PRIVATE src)
    target_compile_features(strix-gdn-chunk-scan-grid-tests PRIVATE cxx_std_20)
    strix_target_warnings(strix-gdn-chunk-scan-grid-tests)
    add_test(NAME strix-gdn-chunk-scan-grid-tests COMMAND strix-gdn-chunk-scan-grid-tests)
    add_executable(strix-moe-kquant-activation-plan-tests tests/moe_kquant_activation_plan_tests.cpp)
    target_include_directories(strix-moe-kquant-activation-plan-tests PRIVATE include)
    target_compile_features(strix-moe-kquant-activation-plan-tests PRIVATE cxx_std_20)
    strix_target_warnings(strix-moe-kquant-activation-plan-tests)
    add_test(NAME strix-moe-kquant-activation-plan-tests COMMAND strix-moe-kquant-activation-plan-tests)
    add_executable(strix-prefill-router-overlap-tests tests/prefill_router_overlap_tests.cpp)
    target_include_directories(strix-prefill-router-overlap-tests PRIVATE include)
    target_compile_features(strix-prefill-router-overlap-tests PRIVATE cxx_std_20)
    strix_target_warnings(strix-prefill-router-overlap-tests)
    add_test(NAME strix-prefill-router-overlap-tests COMMAND strix-prefill-router-overlap-tests)
    add_executable(strix-dense-site-masks-tests tests/dense_site_masks_tests.cpp)
    target_include_directories(strix-dense-site-masks-tests PRIVATE include)
    target_compile_features(strix-dense-site-masks-tests PRIVATE cxx_std_20)
    strix_target_warnings(strix-dense-site-masks-tests)
    add_test(NAME strix-dense-site-masks-tests COMMAND strix-dense-site-masks-tests)
    add_executable(strix-prompt-tail-plan-tests tests/prompt_tail_plan_tests.cpp)
    target_link_libraries(strix-prompt-tail-plan-tests PRIVATE strix_core)
    strix_target_warnings(strix-prompt-tail-plan-tests)
    add_test(NAME strix-prompt-tail-plan-tests COMMAND strix-prompt-tail-plan-tests)
    add_executable(strix-q8-grouped-rows-tests tests/q8_grouped_rows_tests.cpp)
    target_include_directories(strix-q8-grouped-rows-tests PRIVATE include)
    target_compile_features(strix-q8-grouped-rows-tests PRIVATE cxx_std_20)
    strix_target_warnings(strix-q8-grouped-rows-tests)
    add_test(NAME strix-q8-grouped-rows-tests COMMAND strix-q8-grouped-rows-tests)
    add_executable(strix-decode-optimization-profile-a8-cli-tests tests/decode_optimization_profile_tests.cpp)
    target_compile_definitions(strix-decode-optimization-profile-a8-cli-tests PRIVATE STRIX_HAS_EXPERIMENTAL_Q4K_A8_RUNTIME=1)
    target_link_libraries(strix-decode-optimization-profile-a8-cli-tests PRIVATE strix_core)
    strix_target_warnings(strix-decode-optimization-profile-a8-cli-tests)
    add_test(NAME strix-decode-optimization-profile-a8-cli-tests COMMAND strix-decode-optimization-profile-a8-cli-tests)
    foreach(target IN ITEMS strix-turbo-audit730-host-tests strix-turbo-audit730-a8-host-tests)
        add_executable(${target} tests/audit730_host_tests.cpp)
        target_compile_features(${target} PRIVATE cxx_std_20)
        target_include_directories(${target} PRIVATE include src)
        if(MSVC)
            target_compile_definitions(${target} PRIVATE _CRT_SECURE_NO_WARNINGS)
        endif()
        strix_target_warnings(${target})
        add_test(NAME ${target} COMMAND ${target})
        set_tests_properties(${target} PROPERTIES LABELS "cpu;profile" TIMEOUT 60)
    endforeach()
    target_compile_definitions(strix-turbo-audit730-a8-host-tests PRIVATE STRIX_HAS_EXPERIMENTAL_Q4K_A8_RUNTIME=1)
    add_executable(strix-spec-v1-integration-tests tests/spec_v1_integration_tests.cpp)
    target_link_libraries(strix-spec-v1-integration-tests PRIVATE strix_core)
    strix_target_warnings(strix-spec-v1-integration-tests)
    add_test(NAME strix-spec-v1-integration-tests COMMAND strix-spec-v1-integration-tests)
    add_executable(strix-qsa-input-prefetch-tests tests/qsa_input_prefetch_tests.cpp)
    target_link_libraries(strix-qsa-input-prefetch-tests PRIVATE strix_core)
    strix_target_warnings(strix-qsa-input-prefetch-tests)
    add_test(NAME strix-qsa-input-prefetch-tests COMMAND strix-qsa-input-prefetch-tests)
    add_executable(strix-shared-expert-prefetch-tests tests/shared_expert_prefetch_tests.cpp)
    target_link_libraries(strix-shared-expert-prefetch-tests PRIVATE strix_core)
    strix_target_warnings(strix-shared-expert-prefetch-tests)
    add_test(NAME strix-shared-expert-prefetch-tests COMMAND strix-shared-expert-prefetch-tests)
    add_executable(strix-moe-q4k-a8-contract-tests tests/moe_q4k_a8_contract_tests.cpp)
    target_link_libraries(strix-moe-q4k-a8-contract-tests PRIVATE strix_q4k_a8_contract strix_core)
    strix_target_warnings(strix-moe-q4k-a8-contract-tests)
    if(MSVC)
        target_compile_options(strix-moe-q4k-a8-contract-tests PRIVATE /fp:strict)
    else()
        target_compile_options(strix-moe-q4k-a8-contract-tests PRIVATE -fno-fast-math -ffp-contract=off)
    endif()
    add_test(NAME strix-moe-q4k-a8-contract-tests COMMAND strix-moe-q4k-a8-contract-tests)
    add_executable(strix-moe-q5k-a8-contract-tests tests/moe_q5k_a8_contract_tests.cpp)
    target_link_libraries(strix-moe-q5k-a8-contract-tests PRIVATE strix_q4k_a8_contract strix_core)
    strix_target_warnings(strix-moe-q5k-a8-contract-tests)
    if(MSVC)
        target_compile_options(strix-moe-q5k-a8-contract-tests PRIVATE /fp:strict)
    else()
        target_compile_options(strix-moe-q5k-a8-contract-tests PRIVATE -fno-fast-math -ffp-contract=off)
    endif()
    add_test(NAME strix-moe-q5k-a8-contract-tests COMMAND strix-moe-q5k-a8-contract-tests)
    add_executable(strix-hc-parallel-projection-oracle-tests tests/hc_parallel_projection_oracle_tests.cpp)
    target_compile_features(strix-hc-parallel-projection-oracle-tests PRIVATE cxx_std_20)
    target_include_directories(strix-hc-parallel-projection-oracle-tests PRIVATE include)
    strix_target_warnings(strix-hc-parallel-projection-oracle-tests)
    add_test(NAME strix-hc-parallel-projection-oracle-tests COMMAND strix-hc-parallel-projection-oracle-tests)
    add_executable(strix-hc-deferred-norm-oracle-tests tests/hc_deferred_norm_oracle_tests.cpp)
    target_link_libraries(strix-hc-deferred-norm-oracle-tests PRIVATE strix_q4k_a8_contract)
    strix_target_warnings(strix-hc-deferred-norm-oracle-tests)
    if(MSVC)
        target_compile_options(strix-hc-deferred-norm-oracle-tests PRIVATE /fp:strict)
    else()
        target_compile_options(strix-hc-deferred-norm-oracle-tests PRIVATE -fno-fast-math -ffp-contract=off)
    endif()
    add_test(NAME strix-hc-deferred-norm-oracle-tests COMMAND strix-hc-deferred-norm-oracle-tests)

    add_executable(strix-lane-chain-hyper-output-tests tests/lane_chain_hyper_output_tests.cpp)
    target_link_libraries(strix-lane-chain-hyper-output-tests PRIVATE strix_core)
    strix_target_warnings(strix-lane-chain-hyper-output-tests)
    add_test(NAME strix-lane-chain-hyper-output-tests COMMAND strix-lane-chain-hyper-output-tests)
    add_executable(strix-model-copy-source-tests tests/model_copy_source_tests.cpp)
    target_include_directories(strix-model-copy-source-tests PRIVATE include)
    target_compile_features(strix-model-copy-source-tests PRIVATE cxx_std_20)
    strix_target_warnings(strix-model-copy-source-tests)
    add_test(NAME strix-model-copy-source-tests COMMAND strix-model-copy-source-tests)
    add_executable(strix-model-selective-copy-layout-tests tests/model_selective_copy_layout_tests.cpp)
    target_link_libraries(strix-model-selective-copy-layout-tests PRIVATE strix_core)
    strix_target_warnings(strix-model-selective-copy-layout-tests)
    add_test(NAME strix-model-selective-copy-layout-tests COMMAND strix-model-selective-copy-layout-tests)
    add_executable(strix-gdn-output-admission-tests tests/gdn_output_admission_tests.cpp)
    target_link_libraries(strix-gdn-output-admission-tests PRIVATE strix_core)
    strix_target_warnings(strix-gdn-output-admission-tests)
    add_test(NAME strix-gdn-output-admission-tests COMMAND strix-gdn-output-admission-tests)
    add_executable(strix-gdn-r1-input-rows-tests tests/gdn_r1_input_rows_tests.cpp)
    target_include_directories(strix-gdn-r1-input-rows-tests PRIVATE include)
    target_compile_features(strix-gdn-r1-input-rows-tests PRIVATE cxx_std_20)
    strix_target_warnings(strix-gdn-r1-input-rows-tests)
    add_test(NAME strix-gdn-r1-input-rows-tests COMMAND strix-gdn-r1-input-rows-tests)
    add_executable(strix-gdn-cohort-tail-tests tests/gdn_cohort_tail_tests.cpp)
    target_include_directories(strix-gdn-cohort-tail-tests PRIVATE include)
    target_compile_features(strix-gdn-cohort-tail-tests PRIVATE cxx_std_20)
    strix_target_warnings(strix-gdn-cohort-tail-tests)
    add_test(NAME strix-gdn-cohort-tail-tests COMMAND strix-gdn-cohort-tail-tests)
    add_executable(strix-flash-pf-policy-tests tests/flash_pf_policy_tests.cpp)
    target_include_directories(strix-flash-pf-policy-tests PRIVATE src)
    target_link_libraries(strix-flash-pf-policy-tests PRIVATE strix_model_data)
    strix_target_warnings(strix-flash-pf-policy-tests)
    add_test(NAME strix-flash-pf-policy-tests COMMAND strix-flash-pf-policy-tests)
    add_executable(strix-kv-head-group-tests tests/kv_head_group_tests.cpp)
    target_include_directories(strix-kv-head-group-tests PRIVATE src)
    target_compile_features(strix-kv-head-group-tests PRIVATE cxx_std_20)
    strix_target_warnings(strix-kv-head-group-tests)
    add_test(NAME strix-kv-head-group-tests COMMAND strix-kv-head-group-tests)
    add_executable(strix-qsa-cohort-agenda-tests tests/qsa_cohort_agenda_tests.cpp)
    target_include_directories(strix-qsa-cohort-agenda-tests PRIVATE src include)
    target_compile_features(strix-qsa-cohort-agenda-tests PRIVATE cxx_std_20)
    strix_target_warnings(strix-qsa-cohort-agenda-tests)
    add_test(NAME strix-qsa-cohort-agenda-tests COMMAND strix-qsa-cohort-agenda-tests)
    add_executable(strix-recurrent-state-codec-tests tests/recurrent_state_codec_tests.cpp)
    target_link_libraries(strix-recurrent-state-codec-tests PRIVATE strix_core)
    target_include_directories(strix-recurrent-state-codec-tests PRIVATE src)
    strix_target_warnings(strix-recurrent-state-codec-tests)
    add_test(NAME strix-recurrent-state-codec-tests COMMAND strix-recurrent-state-codec-tests)
    add_executable(strix-recurrent-state-admission-tests tests/recurrent_state_admission_tests.cpp)
    target_link_libraries(strix-recurrent-state-admission-tests PRIVATE strix_core)
    target_include_directories(strix-recurrent-state-admission-tests PRIVATE src)
    strix_target_warnings(strix-recurrent-state-admission-tests)
    foreach(state IN ITEMS f32 f16 bf16 empty invalid)
        add_test(NAME strix-recurrent-state-admission-${state}
            COMMAND strix-recurrent-state-admission-tests ${state})
    endforeach()
    strix_find_python_interpreter(QUIET)
    if(Python3_Interpreter_FOUND)
        add_test(NAME strix-recurrent-state-boundary-tests
            COMMAND ${Python3_EXECUTABLE} -B ${CMAKE_SOURCE_DIR}/tests/recurrent_state_boundary_tests.py)
    endif()
    add_executable(strix-virtual-q8-gdn-oracle-tests tests/virtual_q8_gdn_oracle_tests.cpp)
    target_compile_features(strix-virtual-q8-gdn-oracle-tests PRIVATE cxx_std_20)
    strix_target_warnings(strix-virtual-q8-gdn-oracle-tests)
    add_test(NAME strix-virtual-q8-gdn-oracle-tests COMMAND strix-virtual-q8-gdn-oracle-tests)
    add_executable(strix-shared-router-gate-tests tests/shared_router_gate_tests.cpp)
    target_include_directories(strix-shared-router-gate-tests PRIVATE src)
    target_compile_features(strix-shared-router-gate-tests PRIVATE cxx_std_20)
    target_compile_options(strix-shared-router-gate-tests PRIVATE
        $<$<CXX_COMPILER_ID:GNU,Clang>:-ffp-contract=off> $<$<CXX_COMPILER_ID:MSVC>:/fp:strict>)
    strix_target_warnings(strix-shared-router-gate-tests)
    add_test(NAME strix-shared-router-gate-tests COMMAND strix-shared-router-gate-tests)
    set_tests_properties(strix-shared-router-gate-tests PROPERTIES LABELS "cpu")
    add_executable(strix-router-ranked-topk-tests tests/router_ranked_topk_tests.cpp)
    strix_target_warnings(strix-router-ranked-topk-tests)
    target_compile_features(strix-router-ranked-topk-tests PRIVATE cxx_std_20)
    add_test(NAME strix-router-ranked-topk-tests COMMAND strix-router-ranked-topk-tests)
    add_executable(strix-router-wave-topk-tests tests/router_wave_topk_tests.cpp)
    target_link_libraries(strix-router-wave-topk-tests PRIVATE strix_core)
    target_include_directories(strix-router-wave-topk-tests PRIVATE include)
    target_compile_features(strix-router-wave-topk-tests PRIVATE cxx_std_20)
    strix_target_warnings(strix-router-wave-topk-tests)
    add_test(NAME strix-router-wave-topk-tests COMMAND strix-router-wave-topk-tests)
    add_executable(strix-moe-topk-eq4-tests tests/moe_topk_eq4_tests.cpp)
    target_include_directories(strix-moe-topk-eq4-tests PRIVATE include src)
    target_compile_features(strix-moe-topk-eq4-tests PRIVATE cxx_std_20)
    strix_target_warnings(strix-moe-topk-eq4-tests)
    add_test(NAME strix-moe-topk-eq4-tests COMMAND strix-moe-topk-eq4-tests)
    set_tests_properties(strix-moe-topk-eq4-tests PROPERTIES LABELS "cpu;moe")

    add_executable(strix-moe-route-validation-tests tests/moe_route_validation_tests.cpp)
    target_include_directories(strix-moe-route-validation-tests PRIVATE include src)
    target_compile_features(strix-moe-route-validation-tests PRIVATE cxx_std_20)
    strix_target_warnings(strix-moe-route-validation-tests)
    add_test(NAME strix-moe-route-validation-tests COMMAND strix-moe-route-validation-tests)
    set_tests_properties(strix-moe-route-validation-tests PROPERTIES LABELS "cpu")

    add_executable(strix-deferred-moe-status-tests tests/deferred_moe_status_tests.cpp)
    target_link_libraries(strix-deferred-moe-status-tests PRIVATE strix_core)
    target_compile_features(strix-deferred-moe-status-tests PRIVATE cxx_std_20)
    strix_target_warnings(strix-deferred-moe-status-tests)
    add_test(NAME strix-deferred-moe-status-tests COMMAND strix-deferred-moe-status-tests)
    add_executable(strix-virtual-q8-oracle-tests tests/virtual_q8_oracle_tests.cpp)
    target_compile_features(strix-virtual-q8-oracle-tests PRIVATE cxx_std_20)
    strix_target_warnings(strix-virtual-q8-oracle-tests)
    add_test(NAME strix-virtual-q8-oracle-tests COMMAND strix-virtual-q8-oracle-tests)
    add_executable(strix-direct-gpu-stream-commissioning-tests
        tests/direct_gpu_stream_commissioning_tests.cpp
        lab/direct_gpu_stream/bounded_tcp_control.cpp)
    target_link_libraries(strix-direct-gpu-stream-commissioning-tests PRIVATE strix_core)
    strix_target_warnings(strix-direct-gpu-stream-commissioning-tests)
    add_test(NAME strix-direct-gpu-stream-commissioning-tests COMMAND strix-direct-gpu-stream-commissioning-tests)
    add_executable(strix-raw-baseline-recording-tests tests/raw_baseline_recording_tests.cpp)
    target_link_libraries(strix-raw-baseline-recording-tests PRIVATE strix_core)
    strix_target_warnings(strix-raw-baseline-recording-tests)
    add_test(NAME strix-raw-baseline-recording-tests COMMAND strix-raw-baseline-recording-tests)
    add_executable(strix-direct-transport-gpu-export-tests tests/direct_transport_gpu_export_tests.cpp)
    target_link_libraries(strix-direct-transport-gpu-export-tests PRIVATE strix_core)
    strix_target_warnings(strix-direct-transport-gpu-export-tests)
    add_test(NAME strix-direct-transport-gpu-export-tests COMMAND strix-direct-transport-gpu-export-tests)
    add_executable(strix-graph-ple-tests tests/graph_ple_tests.cpp)
    add_executable(strix-direct-gpu-boundary-staging-tests tests/direct_gpu_boundary_staging_tests.cpp)
    target_link_libraries(strix-direct-gpu-boundary-staging-tests PRIVATE strix_core)
    strix_target_warnings(strix-direct-gpu-boundary-staging-tests)
    add_test(NAME strix-direct-gpu-boundary-staging-tests COMMAND strix-direct-gpu-boundary-staging-tests)
    target_link_libraries(strix-graph-ple-tests PRIVATE strix_core)
    strix_target_warnings(strix-graph-ple-tests)
    add_test(NAME strix-graph-ple-tests COMMAND strix-graph-ple-tests)
    # Host-prefix split of a captured serial plan (strix/serial_graph_split.hpp): admission, routes, replay phases.
    add_executable(strix-serial-graph-split-tests tests/serial_graph_split_tests.cpp)
    target_link_libraries(strix-serial-graph-split-tests PRIVATE strix_core)
    strix_target_warnings(strix-serial-graph-split-tests)
    add_test(NAME strix-serial-graph-split-tests COMMAND strix-serial-graph-split-tests)
    set_tests_properties(strix-serial-graph-split-tests PROPERTIES LABELS "cpu")
    add_executable(strix-ple-device-gather-tests tests/ple_device_gather_tests.cpp)
    target_link_libraries(strix-ple-device-gather-tests PRIVATE strix_core)
    strix_target_warnings(strix-ple-device-gather-tests)
    add_test(NAME strix-ple-device-gather-tests COMMAND strix-ple-device-gather-tests)
    if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
        add_executable(strix-direct-gpu-stream-driver-observation-tests
            tests/direct_gpu_stream_driver_observation_tests.cpp $<TARGET_OBJECTS:strix_observe_driver>)
        target_link_libraries(strix-direct-gpu-stream-driver-observation-tests PRIVATE strix_core)
        strix_target_warnings(strix-direct-gpu-stream-driver-observation-tests)
        add_test(NAME strix-direct-gpu-stream-driver-observation-tests COMMAND strix-direct-gpu-stream-driver-observation-tests)
        enable_language(C)
        add_executable(strix-linux-direct-transport-driver-tests tests/linux_direct_transport_driver_tests.cpp)
        target_link_libraries(strix-linux-direct-transport-driver-tests PRIVATE strix_core)
        strix_target_warnings(strix-linux-direct-transport-driver-tests)
        add_test(NAME strix-linux-direct-transport-driver-tests COMMAND strix-linux-direct-transport-driver-tests)
        add_executable(strix-linux-direct-gpu-stream-logic-tests lab/direct_gpu_stream/kernel/logic_tests.c)
        target_include_directories(strix-linux-direct-gpu-stream-logic-tests PRIVATE include lab/direct_gpu_stream/kernel)
        target_compile_features(strix-linux-direct-gpu-stream-logic-tests PRIVATE c_std_11)
        strix_target_warnings(strix-linux-direct-gpu-stream-logic-tests)
        add_test(NAME strix-linux-direct-gpu-stream-logic-tests COMMAND strix-linux-direct-gpu-stream-logic-tests)
        add_executable(strix-linux-direct-gpu-stream-uapi-tests tests/linux_direct_gpu_stream_uapi_tests.cpp)
        target_include_directories(strix-linux-direct-gpu-stream-uapi-tests PRIVATE include)
        target_compile_features(strix-linux-direct-gpu-stream-uapi-tests PRIVATE cxx_std_20)
        strix_target_warnings(strix-linux-direct-gpu-stream-uapi-tests)
        add_test(NAME strix-linux-direct-gpu-stream-uapi-tests COMMAND strix-linux-direct-gpu-stream-uapi-tests)
    endif()
    add_executable(strix-integer-projection-runtime-tests tests/integer_projection_runtime_tests.cpp)
    target_link_libraries(strix-integer-projection-runtime-tests PRIVATE strix_core)
    strix_target_warnings(strix-integer-projection-runtime-tests)
    add_test(NAME strix-integer-projection-runtime-tests COMMAND strix-integer-projection-runtime-tests)
    add_executable(strix-graph-operator-control-tests tests/graph_operator_control_tests.cpp)
    target_link_libraries(strix-graph-operator-control-tests PRIVATE strix_core)
    strix_target_warnings(strix-graph-operator-control-tests)
    add_test(NAME strix-graph-operator-control-tests COMMAND strix-graph-operator-control-tests)
    add_executable(strix-integer-projection-execution-tests tests/integer_projection_execution_tests.cpp)
    target_link_libraries(strix-integer-projection-execution-tests PRIVATE strix_core)
    strix_target_warnings(strix-integer-projection-execution-tests)
    add_test(NAME strix-integer-projection-execution-tests COMMAND strix-integer-projection-execution-tests)
    add_executable(strix-graph-attention-state-tests tests/graph_attention_state_tests.cpp)
    target_link_libraries(strix-graph-attention-state-tests PRIVATE strix_core)
    strix_target_warnings(strix-graph-attention-state-tests)
    add_test(NAME strix-graph-attention-state-tests COMMAND strix-graph-attention-state-tests)
    add_executable(strix-direct-stream-control-tests tests/direct_stream_control_tests.cpp)
    target_link_libraries(strix-direct-stream-control-tests PRIVATE strix_core)
    strix_target_warnings(strix-direct-stream-control-tests)
    add_test(NAME strix-direct-stream-control-tests COMMAND strix-direct-stream-control-tests)
    add_executable(strix-direct-transport-driver-tests tests/direct_transport_driver_tests.cpp)
    target_link_libraries(strix-direct-transport-driver-tests PRIVATE strix_core)
    strix_target_warnings(strix-direct-transport-driver-tests)
    add_test(NAME strix-direct-transport-driver-tests COMMAND strix-direct-transport-driver-tests)
    add_executable(strix-integer-projection-tests tests/integer_projection_tests.cpp)
    target_link_libraries(strix-integer-projection-tests PRIVATE strix_core)
    strix_target_warnings(strix-integer-projection-tests)
    if(NOT MSVC)
        target_compile_options(strix-integer-projection-tests PRIVATE -ffp-contract=off)
    else()
        target_compile_options(strix-integer-projection-tests PRIVATE /fp:strict)
    endif()
    add_test(NAME strix-integer-projection-tests COMMAND strix-integer-projection-tests)
    add_executable(strix-decode-execution-options-tests tests/decode_execution_options_tests.cpp)
    target_link_libraries(strix-decode-execution-options-tests PRIVATE strix_core)
    strix_target_warnings(strix-decode-execution-options-tests)
    add_test(NAME strix-decode-execution-options-tests COMMAND strix-decode-execution-options-tests)
    add_executable(strix-native-setup-quiescence-tests tests/native_setup_quiescence_tests.cpp)
    target_link_libraries(strix-native-setup-quiescence-tests PRIVATE strix_core)
    strix_target_warnings(strix-native-setup-quiescence-tests)
    add_test(NAME strix-native-setup-quiescence-tests COMMAND strix-native-setup-quiescence-tests)
    add_executable(strix-graph-inputs-tests tests/graph_inputs_tests.cpp)
    target_link_libraries(strix-graph-inputs-tests PRIVATE strix_core)
    strix_target_warnings(strix-graph-inputs-tests)
    add_test(NAME strix-graph-inputs-tests COMMAND strix-graph-inputs-tests)
    add_executable(strix-host-upload-tests tests/host_upload_tests.cpp)
    target_link_libraries(strix-host-upload-tests PRIVATE strix_core)
    strix_target_warnings(strix-host-upload-tests)
    add_test(NAME strix-host-upload-tests COMMAND strix-host-upload-tests)

    add_executable(strix-qwen-moe-prepared-tests tests/qwen_moe_prepared_tests.cpp)
    target_link_libraries(strix-qwen-moe-prepared-tests PRIVATE strix_core)
    strix_target_warnings(strix-qwen-moe-prepared-tests)
    add_test(NAME strix-qwen-moe-prepared-tests COMMAND strix-qwen-moe-prepared-tests)
    add_executable(strix-graph-eligibility-tests tests/graph_eligibility_tests.cpp)
    target_link_libraries(strix-graph-eligibility-tests PRIVATE strix_core)
    strix_target_warnings(strix-graph-eligibility-tests)
    add_test(NAME strix-graph-eligibility-tests COMMAND strix-graph-eligibility-tests)
    add_executable(strix-projection-reduction-tests tests/projection_reduction_tests.cpp)
    target_link_libraries(strix-projection-reduction-tests PRIVATE strix_core)
    strix_target_warnings(strix-projection-reduction-tests)
    if(NOT MSVC)
        target_compile_options(strix-projection-reduction-tests PRIVATE -ffp-contract=off)
    endif()
    add_test(NAME strix-projection-reduction-tests COMMAND strix-projection-reduction-tests)
    add_executable(strix-low-precision-tests tests/low_precision_tests.cpp)
    target_link_libraries(strix-low-precision-tests PRIVATE strix_core)
    strix_target_warnings(strix-low-precision-tests)
    if(NOT MSVC)
        target_compile_options(strix-low-precision-tests PRIVATE -ffp-contract=off)
    endif()
    add_test(NAME strix-low-precision-tests COMMAND strix-low-precision-tests)
    add_test(NAME strix-low-precision-vectors COMMAND strix-low-precision-reference vectors)
    add_executable(strix-model-family-registry-tests tests/model_family_registry_tests.cpp)
    target_link_libraries(strix-model-family-registry-tests PRIVATE strix_core)
    strix_target_warnings(strix-model-family-registry-tests)
    add_test(NAME strix-model-family-registry-tests COMMAND strix-model-family-registry-tests)
    add_executable(strix-core-tests tests/core_tests.cpp)
    target_link_libraries(strix-core-tests PRIVATE strix_core)
    strix_target_warnings(strix-core-tests)
    add_test(NAME strix-core-tests COMMAND strix-core-tests)

    add_executable(strix-manifest-platform-tests tests/manifest_platform_tests.cpp)
    target_link_libraries(strix-manifest-platform-tests PRIVATE strix_core)
    strix_target_warnings(strix-manifest-platform-tests)
    add_test(NAME strix-manifest-platform-tests COMMAND strix-manifest-platform-tests)

    add_executable(strix-model-runtime-binding-tests tests/model_runtime_binding_tests.cpp)
    target_link_libraries(strix-model-runtime-binding-tests PRIVATE strix_core)
    strix_target_warnings(strix-model-runtime-binding-tests)
    add_test(NAME strix-model-runtime-binding-tests COMMAND strix-model-runtime-binding-tests)

    add_executable(strix-model-content-hash-tests tests/model_content_hash_tests.cpp)
    target_link_libraries(strix-model-content-hash-tests PRIVATE strix_core)
    strix_target_warnings(strix-model-content-hash-tests)
    add_test(NAME strix-model-content-hash-tests COMMAND strix-model-content-hash-tests)

    add_executable(strix-mapped-model-file-tests tests/mapped_model_file_tests.cpp)
    target_link_libraries(strix-mapped-model-file-tests PRIVATE strix_core)
    strix_target_warnings(strix-mapped-model-file-tests)
    add_test(NAME strix-mapped-model-file-tests COMMAND strix-mapped-model-file-tests)

    add_executable(strix-model-tensor-index-tests tests/model_tensor_index_tests.cpp)
    target_link_libraries(strix-model-tensor-index-tests PRIVATE strix_core)
    strix_target_warnings(strix-model-tensor-index-tests)
    add_test(NAME strix-model-tensor-index-tests COMMAND strix-model-tensor-index-tests)

    add_executable(strix-transport-tests tests/transport_tests.cpp)
    target_link_libraries(strix-transport-tests PRIVATE strix_core)
    strix_target_warnings(strix-transport-tests)
    add_test(NAME strix-transport-tests COMMAND strix-transport-tests)

    add_executable(strix-direct-transport-frame-tests tests/direct_transport_frames_tests.cpp)
    target_link_libraries(strix-direct-transport-frame-tests PRIVATE strix_core)
    strix_target_warnings(strix-direct-transport-frame-tests)
    add_test(NAME strix-direct-transport-frame-tests COMMAND strix-direct-transport-frame-tests)

    add_executable(strix-direct-transport-pool-tests tests/direct_transport_pool_tests.cpp)
    target_link_libraries(strix-direct-transport-pool-tests PRIVATE strix_core)
    strix_target_warnings(strix-direct-transport-pool-tests)
    add_test(NAME strix-direct-transport-pool-tests COMMAND strix-direct-transport-pool-tests)

    add_executable(strix-direct-transport-pool-memory-tests tests/direct_transport_pool_memory_tests.cpp)
    target_link_libraries(strix-direct-transport-pool-memory-tests PRIVATE strix_core)
    strix_target_warnings(strix-direct-transport-pool-memory-tests)
    add_test(NAME strix-direct-transport-pool-memory-tests COMMAND strix-direct-transport-pool-memory-tests)

    add_executable(strix-direct-transport-lease-tests tests/direct_transport_lease_tests.cpp)
    target_link_libraries(strix-direct-transport-lease-tests PRIVATE strix_core)
    strix_target_warnings(strix-direct-transport-lease-tests)
    add_test(NAME strix-direct-transport-lease-tests COMMAND strix-direct-transport-lease-tests)

    add_executable(strix-direct-transport-completion-tests tests/direct_transport_completion_tests.cpp)
    target_link_libraries(strix-direct-transport-completion-tests PRIVATE strix_core)
    strix_target_warnings(strix-direct-transport-completion-tests)
    add_test(NAME strix-direct-transport-completion-tests COMMAND strix-direct-transport-completion-tests)

    add_executable(strix-direct-transport-native-backend-tests tests/direct_transport_native_backend_tests.cpp)
    target_link_libraries(strix-direct-transport-native-backend-tests PRIVATE strix_core)
    strix_target_warnings(strix-direct-transport-native-backend-tests)
    add_test(NAME strix-direct-transport-native-backend-tests COMMAND strix-direct-transport-native-backend-tests)

    add_executable(strix-direct-transport-native-session-tests tests/direct_transport_native_session_tests.cpp)
    target_link_libraries(strix-direct-transport-native-session-tests PRIVATE strix_core)
    strix_target_warnings(strix-direct-transport-native-session-tests)
    add_test(NAME strix-direct-transport-native-session-tests COMMAND strix-direct-transport-native-session-tests)

    add_executable(strix-dual-link-runtime-tests tests/dual_link_runtime_tests.cpp)
    target_link_libraries(strix-dual-link-runtime-tests PRIVATE strix_core)
    strix_target_warnings(strix-dual-link-runtime-tests)
    add_test(NAME strix-dual-link-runtime-tests COMMAND strix-dual-link-runtime-tests)

    add_executable(strix-dual-link-telemetry-tests tests/dual_link_telemetry_tests.cpp)
    target_link_libraries(strix-dual-link-telemetry-tests PRIVATE strix_core)
    strix_target_warnings(strix-dual-link-telemetry-tests)
    add_test(NAME strix-dual-link-telemetry-tests COMMAND strix-dual-link-telemetry-tests)

    add_executable(strix-kernel-registry-tests tests/kernel_registry_tests.cpp)
    target_link_libraries(strix-kernel-registry-tests PRIVATE strix_core)
    strix_target_warnings(strix-kernel-registry-tests)
    add_test(NAME strix-kernel-registry-tests COMMAND strix-kernel-registry-tests)

    add_executable(strix-packed-projection-tests tests/packed_projection_tests.cpp)
    target_link_libraries(strix-packed-projection-tests PRIVATE strix_core)
    strix_target_warnings(strix-packed-projection-tests)
    add_test(NAME strix-packed-projection-tests COMMAND strix-packed-projection-tests)

    add_executable(strix-iq4-xs-tests tests/iq4_xs_tests.cpp)
    target_link_libraries(strix-iq4-xs-tests PRIVATE strix_core)
    strix_target_warnings(strix-iq4-xs-tests)
    add_test(NAME strix-iq4-xs-tests COMMAND strix-iq4-xs-tests)

    add_executable(strix-iq4-nl-tests tests/iq4_nl_tests.cpp)
    target_link_libraries(strix-iq4-nl-tests PRIVATE strix_core)
    strix_target_warnings(strix-iq4-nl-tests)
    add_test(NAME strix-iq4-nl-tests COMMAND strix-iq4-nl-tests)

    add_executable(
        strix-indexed-attention-workspace-tests
        tests/indexed_attention_workspace_tests.cpp
    )
    target_link_libraries(
        strix-indexed-attention-workspace-tests
        PRIVATE strix_core
    )
    strix_target_warnings(strix-indexed-attention-workspace-tests)
    add_test(
        NAME strix-indexed-attention-workspace-tests
        COMMAND strix-indexed-attention-workspace-tests
    )

    add_executable(strix-indexed-attention-state-tests tests/indexed_attention_state_tests.cpp)
    target_link_libraries(strix-indexed-attention-state-tests PRIVATE strix_core)
    strix_target_warnings(strix-indexed-attention-state-tests)
    add_test(NAME strix-indexed-attention-state-tests COMMAND strix-indexed-attention-state-tests)

    add_executable(strix-recurrent-plan-tests tests/recurrent_plan_tests.cpp)
    target_link_libraries(strix-recurrent-plan-tests PRIVATE strix_core)
    strix_target_warnings(strix-recurrent-plan-tests)
    add_test(NAME strix-recurrent-plan-tests COMMAND strix-recurrent-plan-tests)

    add_executable(strix-moe-i4-chain-host-tests tests/moe_i4_chain_host_tests.cpp)
    target_include_directories(strix-moe-i4-chain-host-tests PRIVATE src)
    target_compile_features(strix-moe-i4-chain-host-tests PRIVATE cxx_std_20)
    if(MSVC)
        target_compile_options(strix-moe-i4-chain-host-tests PRIVATE /fp:strict)
    else()
        target_compile_options(strix-moe-i4-chain-host-tests PRIVATE -ffp-contract=off -fno-fast-math)
    endif()
    add_test(NAME strix-moe-i4-chain-host-tests COMMAND strix-moe-i4-chain-host-tests)
    set_tests_properties(strix-moe-i4-chain-host-tests PROPERTIES LABELS "cpu;moe;fast-i4")
    if(Python3_Interpreter_FOUND)
        add_test(NAME strix-moe-i4-source-bytes COMMAND ${Python3_EXECUTABLE} -B ${CMAKE_CURRENT_SOURCE_DIR}/tests/moe_i4_source_bytes.py)
    endif()
    add_executable(strix-glm-pf-input-rows-host-tests tests/glm_pf_input_rows_host_tests.cpp)
    target_include_directories(strix-glm-pf-input-rows-host-tests PRIVATE src)
    target_compile_features(strix-glm-pf-input-rows-host-tests PRIVATE cxx_std_20)
    strix_target_warnings(strix-glm-pf-input-rows-host-tests)
    add_test(NAME strix-glm-pf-input-rows-host-tests COMMAND strix-glm-pf-input-rows-host-tests)
    set_tests_properties(strix-glm-pf-input-rows-host-tests PROPERTIES LABELS "cpu;moe;fast-i4;glm")
    add_executable(strix-moe-plan-tests tests/moe_plan_tests.cpp)
    target_link_libraries(strix-moe-plan-tests PRIVATE strix_core)
    strix_target_warnings(strix-moe-plan-tests)
    add_test(NAME strix-moe-plan-tests COMMAND strix-moe-plan-tests)

    add_executable(strix-moe-layer-schedule-tests tests/moe_layer_schedule_tests.cpp)
    target_link_libraries(strix-moe-layer-schedule-tests PRIVATE strix_core)
    strix_target_warnings(strix-moe-layer-schedule-tests)
    add_test(NAME strix-moe-layer-schedule-tests COMMAND strix-moe-layer-schedule-tests)

    add_executable(strix-moe-layer-runtime-tests tests/moe_layer_runtime_tests.cpp)
    target_link_libraries(strix-moe-layer-runtime-tests PRIVATE strix_core)
    strix_target_warnings(strix-moe-layer-runtime-tests)
    add_test(NAME strix-moe-layer-runtime-tests COMMAND strix-moe-layer-runtime-tests)

    add_executable(strix-partition-search-tests tests/partition_search_tests.cpp)
    target_link_libraries(strix-partition-search-tests PRIVATE strix_core)
    strix_target_warnings(strix-partition-search-tests)
    add_test(NAME strix-partition-search-tests COMMAND strix-partition-search-tests)

    add_executable(strix-sparse-lookup-tests tests/sparse_lookup_tests.cpp)
    target_link_libraries(strix-sparse-lookup-tests PRIVATE strix_core)
    strix_target_warnings(strix-sparse-lookup-tests)
    add_test(NAME strix-sparse-lookup-tests COMMAND strix-sparse-lookup-tests)

    add_executable(strix-sparse-lookup-executor-tests tests/sparse_lookup_executor_tests.cpp)
    target_link_libraries(strix-sparse-lookup-executor-tests PRIVATE strix_core)
    strix_target_warnings(strix-sparse-lookup-executor-tests)
    add_test(NAME strix-sparse-lookup-executor-tests COMMAND strix-sparse-lookup-executor-tests)

    add_executable(strix-ple-embedding-lookup-tests tests/ple_embedding_lookup_tests.cpp)
    target_link_libraries(strix-ple-embedding-lookup-tests PRIVATE strix_core)
    strix_target_warnings(strix-ple-embedding-lookup-tests)
    add_test(NAME strix-ple-embedding-lookup-tests COMMAND strix-ple-embedding-lookup-tests)

    add_executable(strix-bf16-rows-f16-plan-tests tests/bf16_rows_f16_plan_tests.cpp)
    target_link_libraries(strix-bf16-rows-f16-plan-tests PRIVATE strix_core)
    strix_target_warnings(strix-bf16-rows-f16-plan-tests)
    add_test(NAME strix-bf16-rows-f16-plan-tests COMMAND strix-bf16-rows-f16-plan-tests)

    add_executable(strix-ple-direct-tests tests/ple_direct_tests.cpp)
    target_link_libraries(strix-ple-direct-tests PRIVATE strix_core)
    strix_target_warnings(strix-ple-direct-tests)
    add_test(NAME strix-ple-direct-tests COMMAND strix-ple-direct-tests)
    set_tests_properties(strix-ple-direct-tests PROPERTIES TIMEOUT 120)

    add_executable(strix-ple-rolling-tests tests/ple_rolling_tests.cpp)
    target_link_libraries(strix-ple-rolling-tests PRIVATE strix_core)
    strix_target_warnings(strix-ple-rolling-tests)
    add_test(NAME strix-ple-rolling-tests COMMAND strix-ple-rolling-tests)
    # Keep the full 200K-row I/O fixture clear of other page-cache and I/O load.
    set_tests_properties(strix-ple-rolling-tests PROPERTIES TIMEOUT 120 RUN_SERIAL TRUE)

    add_executable(strix-ple-decode-value-norm-tests tests/ple_decode_value_norm_tests.cpp)
    target_compile_features(strix-ple-decode-value-norm-tests PRIVATE cxx_std_20)
    if(MSVC)
        target_compile_options(strix-ple-decode-value-norm-tests PRIVATE /fp:precise)
    else()
        target_compile_options(strix-ple-decode-value-norm-tests PRIVATE -ffp-contract=off)
    endif()
    strix_target_warnings(strix-ple-decode-value-norm-tests)
    add_test(NAME strix-ple-decode-value-norm-tests COMMAND strix-ple-decode-value-norm-tests)

    add_executable(strix-ple-discard-safety-tests tests/ple_discard_safety_tests.cpp)
    target_include_directories(strix-ple-discard-safety-tests PRIVATE include)
    target_compile_features(strix-ple-discard-safety-tests PRIVATE cxx_std_20)
    strix_target_warnings(strix-ple-discard-safety-tests)
    add_test(NAME strix-ple-discard-safety-tests COMMAND strix-ple-discard-safety-tests)

    add_executable(strix-hip-model-residency-release-host-tests
        tests/hip_model_residency_release_host_tests.cpp src/hip_model_residency.cpp)
    target_include_directories(strix-hip-model-residency-release-host-tests PRIVATE tests/stubs/hip_model_residency)
    target_link_libraries(strix-hip-model-residency-release-host-tests PRIVATE strix_core)
    strix_target_warnings(strix-hip-model-residency-release-host-tests)
    add_test(NAME strix-hip-model-residency-release-host-tests COMMAND strix-hip-model-residency-release-host-tests)
    set_tests_properties(strix-hip-model-residency-release-host-tests PROPERTIES
        LABELS "cpu" SKIP_RETURN_CODE 77 TIMEOUT 30)

    add_executable(strix-ple-iq4-nl-tests tests/ple_iq4_nl_tests.cpp)
    target_link_libraries(strix-ple-iq4-nl-tests PRIVATE strix_core)
    strix_target_warnings(strix-ple-iq4-nl-tests)
    add_test(NAME strix-ple-iq4-nl-tests COMMAND strix-ple-iq4-nl-tests)

    add_executable(strix-ple-gather-fixture-tests tests/ple_gather_fixture_tests.cpp)
    target_link_libraries(strix-ple-gather-fixture-tests PRIVATE strix_core)
    strix_target_warnings(strix-ple-gather-fixture-tests)
    add_test(NAME strix-ple-gather-fixture-tests COMMAND strix-ple-gather-fixture-tests)

    add_executable(strix-ple-workspace-tests tests/ple_workspace_tests.cpp)
    target_link_libraries(strix-ple-workspace-tests PRIVATE strix_core)
    strix_target_warnings(strix-ple-workspace-tests)
    add_test(NAME strix-ple-workspace-tests COMMAND strix-ple-workspace-tests)

    add_executable(strix-ple-staged-gather-tests tests/ple_staged_gather_tests.cpp)
    target_link_libraries(strix-ple-staged-gather-tests PRIVATE strix_core)
    strix_target_warnings(strix-ple-staged-gather-tests)
    add_test(NAME strix-ple-staged-gather-tests COMMAND strix-ple-staged-gather-tests)

    add_executable(strix-ple-serve-policy-tests tests/ple_serve_policy_tests.cpp)
    target_link_libraries(strix-ple-serve-policy-tests PRIVATE strix_core)
    strix_target_warnings(strix-ple-serve-policy-tests)
    add_test(NAME strix-ple-serve-policy-tests COMMAND strix-ple-serve-policy-tests)

    add_executable(strix-execution-plan-tests tests/execution_plan_tests.cpp)
    target_link_libraries(strix-execution-plan-tests PRIVATE strix_core)
    strix_target_warnings(strix-execution-plan-tests)
    add_test(NAME strix-execution-plan-tests COMMAND strix-execution-plan-tests)

    add_executable(strix-q51-grouped-down-contract-tests tests/q51_grouped_down_contract_tests.cpp)
    target_link_libraries(strix-q51-grouped-down-contract-tests PRIVATE strix_core)
    strix_target_warnings(strix-q51-grouped-down-contract-tests)
    if(NOT MSVC)
        target_compile_options(strix-q51-grouped-down-contract-tests PRIVATE -fno-fast-math -ffp-contract=off)
    endif()
    add_test(NAME strix-q51-grouped-down-contract-tests COMMAND strix-q51-grouped-down-contract-tests)

    add_executable(strix-q51-slot-parallel-contract-tests tests/q51_slot_parallel_contract_tests.cpp)
    target_link_libraries(strix-q51-slot-parallel-contract-tests PRIVATE strix_core)
    strix_target_warnings(strix-q51-slot-parallel-contract-tests)
    add_test(NAME strix-q51-slot-parallel-contract-tests COMMAND strix-q51-slot-parallel-contract-tests)

    add_executable(strix-moe-routed-window-batch-tests tests/moe_routed_window_batch_tests.cpp)
    target_compile_features(strix-moe-routed-window-batch-tests PRIVATE cxx_std_20)
    target_include_directories(strix-moe-routed-window-batch-tests PRIVATE include)
    strix_target_warnings(strix-moe-routed-window-batch-tests)
    add_test(NAME strix-moe-routed-window-batch-tests COMMAND strix-moe-routed-window-batch-tests)

    add_executable(strix-moe-q4k-a8-runtime-tests tests/moe_q4k_a8_runtime_tests.cpp)
    target_link_libraries(strix-moe-q4k-a8-runtime-tests PRIVATE strix_core)
    strix_target_warnings(strix-moe-q4k-a8-runtime-tests)
    add_test(NAME strix-moe-q4k-a8-runtime-tests COMMAND strix-moe-q4k-a8-runtime-tests)

    add_executable(strix-execution-buffer-tests tests/execution_buffers_tests.cpp)
    target_link_libraries(strix-execution-buffer-tests PRIVATE strix_core)
    strix_target_warnings(strix-execution-buffer-tests)
    add_test(NAME strix-execution-buffer-tests COMMAND strix-execution-buffer-tests)

    add_executable(strix-execution-binding-tests tests/execution_binding_tests.cpp)
    target_link_libraries(strix-execution-binding-tests PRIVATE strix_core)
    strix_target_warnings(strix-execution-binding-tests)
    add_test(NAME strix-execution-binding-tests COMMAND strix-execution-binding-tests)

    add_executable(strix-execution-runtime-tests tests/execution_runtime_tests.cpp)
    target_link_libraries(strix-execution-runtime-tests PRIVATE strix_core)
    strix_target_warnings(strix-execution-runtime-tests)
    add_test(NAME strix-execution-runtime-tests COMMAND strix-execution-runtime-tests)

    add_executable(strix-execution-tensor-binding-tests tests/execution_tensor_binding_tests.cpp)
    target_link_libraries(strix-execution-tensor-binding-tests PRIVATE strix_core)
    strix_target_warnings(strix-execution-tensor-binding-tests)
    add_test(NAME strix-execution-tensor-binding-tests COMMAND strix-execution-tensor-binding-tests)

    add_executable(strix-execution-io-tests tests/execution_io_tests.cpp)
    target_link_libraries(strix-execution-io-tests PRIVATE strix_core)
    strix_target_warnings(strix-execution-io-tests)
    add_test(NAME strix-execution-io-tests COMMAND strix-execution-io-tests)

    add_executable(strix-execution-arena-tests tests/execution_arena_tests.cpp)
    target_link_libraries(strix-execution-arena-tests PRIVATE strix_core)
    strix_target_warnings(strix-execution-arena-tests)
    add_test(NAME strix-execution-arena-tests COMMAND strix-execution-arena-tests)

    add_executable(strix-row-layout-tests tests/row_layout_tests.cpp)
    target_link_libraries(strix-row-layout-tests PRIVATE strix_core)
    strix_target_warnings(strix-row-layout-tests)
    add_test(NAME strix-row-layout-tests COMMAND strix-row-layout-tests)

    add_executable(strix-qsa-score-scratch-tests tests/qsa_score_scratch_tests.cpp)
    target_link_libraries(strix-qsa-score-scratch-tests PRIVATE strix_core)
    strix_target_warnings(strix-qsa-score-scratch-tests)
    add_test(NAME strix-qsa-score-scratch-tests COMMAND strix-qsa-score-scratch-tests)

    add_executable(strix-memory-plan-tests tests/memory_plan_tests.cpp)
    target_link_libraries(strix-memory-plan-tests PRIVATE strix_core)
    strix_target_warnings(strix-memory-plan-tests)
    add_test(NAME strix-memory-plan-tests COMMAND strix-memory-plan-tests)

    add_executable(strix-execution-memory-tests tests/execution_memory_tests.cpp)
    target_link_libraries(strix-execution-memory-tests PRIVATE strix_core)
    strix_target_warnings(strix-execution-memory-tests)
    add_test(NAME strix-execution-memory-tests COMMAND strix-execution-memory-tests)

    add_executable(strix-execution-resources-tests tests/execution_resources_tests.cpp)
    target_link_libraries(strix-execution-resources-tests PRIVATE strix_core)
    strix_target_warnings(strix-execution-resources-tests)
    add_test(NAME strix-execution-resources-tests COMMAND strix-execution-resources-tests)

    add_executable(strix-runtime-owner-inventory-receipt-tests tests/runtime_owner_inventory_receipt_tests.cpp)
    target_link_libraries(strix-runtime-owner-inventory-receipt-tests PRIVATE strix_core)
    strix_target_warnings(strix-runtime-owner-inventory-receipt-tests)
    add_test(NAME strix-runtime-owner-inventory-receipt-tests COMMAND strix-runtime-owner-inventory-receipt-tests)

    add_executable(strix-linux-uma-observation-tests tests/linux_uma_observation_tests.cpp)
    target_link_libraries(strix-linux-uma-observation-tests PRIVATE strix_core)
    strix_target_warnings(strix-linux-uma-observation-tests)
    add_test(NAME strix-linux-uma-observation-tests COMMAND strix-linux-uma-observation-tests)

    strix_find_python_interpreter(QUIET)
    option(STRIX_ASSET_CLI_TESTS "Require asset CLI qualification" ON)
    if(STRIX_ASSET_CLI_TESTS)
        if(Python3_Interpreter_FOUND)
            add_test(NAME strix-asset-manifest-cli-tests COMMAND ${Python3_EXECUTABLE}
                ${CMAKE_CURRENT_SOURCE_DIR}/tests/asset_manifest_cli_test.py $<TARGET_FILE:strix-model-manifest>)
        else()
            add_test(NAME strix-asset-manifest-cli-tests COMMAND ${CMAKE_COMMAND}
                -P ${CMAKE_CURRENT_SOURCE_DIR}/cmake/asset_cli_requires_python.cmake)
        endif()
    endif()
    add_executable(strix-asset-manifest-tests tests/asset_manifest_test.cpp src/asset_manifest.cpp src/serve/json.cpp)
    target_link_libraries(strix-asset-manifest-tests PRIVATE strix_core)
    target_compile_definitions(strix-asset-manifest-tests PRIVATE STRIX_ASSET_TEST_HOOKS=1)
    target_compile_definitions(strix-asset-manifest-tests PRIVATE STRIX_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}")
    strix_target_warnings(strix-asset-manifest-tests)
    add_test(NAME strix-asset-manifest-tests COMMAND strix-asset-manifest-tests)
    add_executable(strix-submit-window-tests tests/submit_window_test.cpp)
    target_include_directories(strix-submit-window-tests PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
    target_compile_features(strix-submit-window-tests PRIVATE cxx_std_20)
    strix_target_warnings(strix-submit-window-tests)
    add_test(NAME strix-submit-window-tests COMMAND strix-submit-window-tests)
    add_executable(strix-prefill-piece-plan-tests tests/prefill_piece_plan_test.cpp)
    target_include_directories(strix-prefill-piece-plan-tests PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
    target_compile_features(strix-prefill-piece-plan-tests PRIVATE cxx_std_20)
    strix_target_warnings(strix-prefill-piece-plan-tests)
    add_test(NAME strix-prefill-piece-plan-tests COMMAND strix-prefill-piece-plan-tests)

    add_executable(strix-preflight-tests tests/preflight_test.cpp $<TARGET_OBJECTS:strix_assets_json>)
    target_link_libraries(strix-preflight-tests PRIVATE strix_core)
    strix_target_warnings(strix-preflight-tests)
    add_test(NAME strix-preflight-tests COMMAND strix-preflight-tests)

    add_executable(strix-build-info-tests tests/build_info_test.cpp $<TARGET_OBJECTS:strix_assets_json>)
    target_link_libraries(strix-build-info-tests PRIVATE strix_core)
    strix_target_warnings(strix-build-info-tests)
    add_test(NAME strix-build-info-tests COMMAND strix-build-info-tests)

    add_executable(strix-distributed-stage-state-tests tests/distributed_stage_state_tests.cpp)
    target_link_libraries(strix-distributed-stage-state-tests PRIVATE strix_core)
    strix_target_warnings(strix-distributed-stage-state-tests)
    add_test(NAME strix-distributed-stage-state-tests COMMAND strix-distributed-stage-state-tests)

    add_executable(strix-distributed-greedy-control-tests tests/distributed_greedy_control_tests.cpp)
    target_link_libraries(strix-distributed-greedy-control-tests PRIVATE strix_core)
    strix_target_warnings(strix-distributed-greedy-control-tests)
    add_test(NAME strix-distributed-greedy-control-tests COMMAND strix-distributed-greedy-control-tests)

    add_executable(strix-distributed-token-transaction-tests tests/distributed_token_transaction_tests.cpp)
    target_link_libraries(strix-distributed-token-transaction-tests PRIVATE strix_core)
    strix_target_warnings(strix-distributed-token-transaction-tests)
    add_test(NAME strix-distributed-token-transaction-tests COMMAND strix-distributed-token-transaction-tests)

    add_executable(strix-distributed-placement-tests tests/distributed_placement_tests.cpp)
    target_link_libraries(strix-distributed-placement-tests PRIVATE strix_core)
    strix_target_warnings(strix-distributed-placement-tests)
    add_test(NAME strix-distributed-placement-tests COMMAND strix-distributed-placement-tests)

    add_executable(strix-distributed-flow-tests tests/distributed_flow_tests.cpp)
    target_link_libraries(strix-distributed-flow-tests PRIVATE strix_core)
    strix_target_warnings(strix-distributed-flow-tests)
    add_test(NAME strix-distributed-flow-tests COMMAND strix-distributed-flow-tests)

    add_executable(strix-distributed-data-plane-tests tests/distributed_data_plane_tests.cpp)
    target_link_libraries(strix-distributed-data-plane-tests PRIVATE strix_core)
    strix_target_warnings(strix-distributed-data-plane-tests)
    add_test(NAME strix-distributed-data-plane-tests COMMAND strix-distributed-data-plane-tests)

    add_executable(strix-distributed-runtime-tests tests/distributed_runtime_tests.cpp)
    target_link_libraries(strix-distributed-runtime-tests PRIVATE strix_core)
    strix_target_warnings(strix-distributed-runtime-tests)
    add_test(NAME strix-distributed-runtime-tests COMMAND strix-distributed-runtime-tests)

    add_executable(strix-distributed-native-backend-tests tests/distributed_native_backend_tests.cpp)
    target_link_libraries(strix-distributed-native-backend-tests PRIVATE strix_core)
    strix_target_warnings(strix-distributed-native-backend-tests)
    add_test(NAME strix-distributed-native-backend-tests COMMAND strix-distributed-native-backend-tests)

    add_executable(strix-distributed-remote-control-tests tests/distributed_remote_control_tests.cpp)
    target_link_libraries(strix-distributed-remote-control-tests PRIVATE strix_core)
    strix_target_warnings(strix-distributed-remote-control-tests)
    add_test(NAME strix-distributed-remote-control-tests COMMAND strix-distributed-remote-control-tests)

    add_executable(strix-distributed-control-wire-tests tests/distributed_control_wire_tests.cpp)
    target_link_libraries(strix-distributed-control-wire-tests PRIVATE strix_core)
    strix_target_warnings(strix-distributed-control-wire-tests)
    add_test(NAME strix-distributed-control-wire-tests COMMAND strix-distributed-control-wire-tests)

    add_executable(strix-distributed-session-tests tests/distributed_session_tests.cpp)
    target_link_libraries(strix-distributed-session-tests PRIVATE strix_core)
    strix_target_warnings(strix-distributed-session-tests)
    add_test(NAME strix-distributed-session-tests COMMAND strix-distributed-session-tests)

    add_executable(strix-execution-tensor-access-tests tests/execution_tensor_access_tests.cpp)
    target_link_libraries(strix-execution-tensor-access-tests PRIVATE strix_core)
    strix_target_warnings(strix-execution-tensor-access-tests)
    add_test(NAME strix-execution-tensor-access-tests COMMAND strix-execution-tensor-access-tests)

    add_executable(strix-dispatch-resources-tests tests/dispatch_resources_tests.cpp)
    target_link_libraries(strix-dispatch-resources-tests PRIVATE strix_core)
    strix_target_warnings(strix-dispatch-resources-tests)
    add_test(NAME strix-dispatch-resources-tests COMMAND strix-dispatch-resources-tests)

    add_executable(strix-launch-dispatch-tests tests/launch_dispatch_tests.cpp)
    target_link_libraries(strix-launch-dispatch-tests PRIVATE strix_core)
    strix_target_warnings(strix-launch-dispatch-tests)
    add_test(NAME strix-launch-dispatch-tests COMMAND strix-launch-dispatch-tests)

    add_executable(strix-speculative-verify-launch-dispatch-tests tests/speculative_verify_launch_dispatch_tests.cpp)
    target_link_libraries(strix-speculative-verify-launch-dispatch-tests PRIVATE strix_core)
    strix_target_warnings(strix-speculative-verify-launch-dispatch-tests)
    add_test(NAME strix-speculative-verify-launch-dispatch-tests COMMAND strix-speculative-verify-launch-dispatch-tests)

    add_executable(strix-runtime-launchers-tests tests/runtime_launchers_tests.cpp)
    target_link_libraries(strix-runtime-launchers-tests PRIVATE strix_core)
    strix_target_warnings(strix-runtime-launchers-tests)
    add_test(NAME strix-runtime-launchers-tests COMMAND strix-runtime-launchers-tests)

    add_executable(strix-compiled-execution-tests tests/compiled_execution_tests.cpp)
    target_link_libraries(strix-compiled-execution-tests PRIVATE strix_core)
    strix_target_warnings(strix-compiled-execution-tests)
    add_test(NAME strix-compiled-execution-tests COMMAND strix-compiled-execution-tests)

    add_executable(strix-serial-session-tests tests/serial_session_tests.cpp)
    target_link_libraries(strix-serial-session-tests PRIVATE strix_core)
    strix_target_warnings(strix-serial-session-tests)
    add_test(NAME strix-serial-session-tests COMMAND strix-serial-session-tests)

    add_executable(strix-session-executor-handoff-tests tests/session_executor_handoff_tests.cpp)
    target_link_libraries(strix-session-executor-handoff-tests PRIVATE strix_core)
    strix_target_warnings(strix-session-executor-handoff-tests)
    add_test(NAME strix-session-executor-handoff-tests COMMAND strix-session-executor-handoff-tests)

    add_executable(strix-bitcalc-measurement-tests tests/bitcalc_measurement_tests.cpp)
    target_link_libraries(strix-bitcalc-measurement-tests PRIVATE strix_core)
    strix_target_warnings(strix-bitcalc-measurement-tests)
    add_test(NAME strix-bitcalc-measurement-tests COMMAND strix-bitcalc-measurement-tests)

    add_executable(strix-serial-generation-cli-tests tests/serial_generation_cli_tests.cpp)
    target_link_libraries(strix-serial-generation-cli-tests PRIVATE strix_serve)
    target_include_directories(strix-serial-generation-cli-tests BEFORE PRIVATE tests/stubs/cuda_status)
    strix_target_warnings(strix-serial-generation-cli-tests)
    add_test(NAME strix-serial-generation-cli-tests COMMAND strix-serial-generation-cli-tests)
    add_test(NAME strix-adaptive-draft-cli-tests COMMAND strix-serial-generation-cli-tests --adaptive-draft)

    add_executable(strix-qgate-runner-tests tests/qgate_runner_tests.cpp)
    target_link_libraries(strix-qgate-runner-tests PRIVATE strix_serve)
    strix_target_warnings(strix-qgate-runner-tests)
    add_test(NAME strix-qgate-runner-tests COMMAND strix-qgate-runner-tests)

    add_executable(strix-serial-request-tests tests/serial_request_tests.cpp)
    target_link_libraries(strix-serial-request-tests PRIVATE strix_core)
    strix_target_warnings(strix-serial-request-tests)
    add_test(NAME strix-serial-request-tests COMMAND strix-serial-request-tests)

    add_executable(strix-serial-prefix-lifecycle-tests tests/serial_prefix_lifecycle_tests.cpp)
    target_link_libraries(strix-serial-prefix-lifecycle-tests PRIVATE strix_core)
    strix_target_warnings(strix-serial-prefix-lifecycle-tests)
    add_test(NAME strix-serial-prefix-lifecycle-tests COMMAND strix-serial-prefix-lifecycle-tests)

    add_executable(strix-serial-prefix-cache-tests tests/serial_prefix_cache_tests.cpp)
    target_link_libraries(strix-serial-prefix-cache-tests PRIVATE strix_core)
    strix_target_warnings(strix-serial-prefix-cache-tests)
    add_test(NAME strix-serial-prefix-cache-tests COMMAND strix-serial-prefix-cache-tests)

    add_executable(strix-serial-decode-replay-tests tests/serial_decode_replay_tests.cpp)
    target_link_libraries(strix-serial-decode-replay-tests PRIVATE strix_core)
    strix_target_warnings(strix-serial-decode-replay-tests)
    add_test(NAME strix-serial-decode-replay-tests COMMAND strix-serial-decode-replay-tests)

    add_executable(strix-serial-decode-reference-tests tests/serial_decode_reference_tests.cpp)
    target_link_libraries(strix-serial-decode-reference-tests PRIVATE strix_core)
    strix_target_warnings(strix-serial-decode-reference-tests)
    add_test(NAME strix-serial-decode-reference-tests COMMAND strix-serial-decode-reference-tests)

    add_executable(strix-session-state-layout-tests tests/session_state_layout_tests.cpp)
    target_link_libraries(strix-session-state-layout-tests PRIVATE strix_core)
    strix_target_warnings(strix-session-state-layout-tests)
    add_test(NAME strix-session-state-layout-tests COMMAND strix-session-state-layout-tests)

    add_executable(strix-session-conv-tape-tests tests/session_conv_tape_tests.cpp)
    target_link_libraries(strix-session-conv-tape-tests PRIVATE strix_core)
    strix_target_warnings(strix-session-conv-tape-tests)
    add_test(NAME strix-session-conv-tape-tests COMMAND strix-session-conv-tape-tests)

    add_executable(strix-session-lag-ring-tests tests/session_lag_ring_tests.cpp)
    target_link_libraries(strix-session-lag-ring-tests PRIVATE strix_core)
    strix_target_warnings(strix-session-lag-ring-tests)
    add_test(NAME strix-session-lag-ring-tests COMMAND strix-session-lag-ring-tests)

    add_executable(strix-session-device-commit-tests tests/session_device_commit_tests.cpp)
    target_link_libraries(strix-session-device-commit-tests PRIVATE strix_core)
    target_include_directories(strix-session-device-commit-tests PRIVATE src)
    strix_target_warnings(strix-session-device-commit-tests)
    add_test(NAME strix-session-device-commit-tests COMMAND strix-session-device-commit-tests)

    add_executable(strix-session-state-memory-tests tests/session_state_memory_tests.cpp)
    target_link_libraries(strix-session-state-memory-tests PRIVATE strix_core)
    strix_target_warnings(strix-session-state-memory-tests)
    add_test(NAME strix-session-state-memory-tests COMMAND strix-session-state-memory-tests)

    add_executable(strix-session-snapshot-tests tests/session_snapshot_tests.cpp)
    target_link_libraries(strix-session-snapshot-tests PRIVATE strix_core)
    strix_target_warnings(strix-session-snapshot-tests)
    add_test(NAME strix-session-snapshot-tests COMMAND strix-session-snapshot-tests)

    add_executable(strix-session-snapshot-memory-tests tests/session_snapshot_memory_tests.cpp)
    target_link_libraries(strix-session-snapshot-memory-tests PRIVATE strix_core)
    strix_target_warnings(strix-session-snapshot-memory-tests)
    add_test(NAME strix-session-snapshot-memory-tests COMMAND strix-session-snapshot-memory-tests)

    add_executable(strix-session-restore-tests tests/session_restore_tests.cpp)
    target_link_libraries(strix-session-restore-tests PRIVATE strix_core)
    strix_target_warnings(strix-session-restore-tests)
    add_test(NAME strix-session-restore-tests COMMAND strix-session-restore-tests)

    add_executable(strix-session-snapshot-transfer-tests tests/session_snapshot_transfer_tests.cpp)
    target_link_libraries(strix-session-snapshot-transfer-tests PRIVATE strix_core)
    strix_target_warnings(strix-session-snapshot-transfer-tests)
    add_test(NAME strix-session-snapshot-transfer-tests COMMAND strix-session-snapshot-transfer-tests)

    add_executable(strix-runtime-allocator-tests tests/runtime_allocator_tests.cpp)
    target_link_libraries(strix-runtime-allocator-tests PRIVATE strix_core)
    strix_target_warnings(strix-runtime-allocator-tests)
    add_test(NAME strix-runtime-allocator-tests COMMAND strix-runtime-allocator-tests)

    add_executable(strix-speculation-tests tests/speculation_tests.cpp)
    target_link_libraries(strix-speculation-tests PRIVATE strix_core)
    strix_target_warnings(strix-speculation-tests)
    add_test(NAME strix-speculation-tests COMMAND strix-speculation-tests)

    add_executable(strix-speculation-sampling-tests tests/speculation_sampling_tests.cpp)
    target_link_libraries(strix-speculation-sampling-tests PRIVATE strix_core)
    strix_target_warnings(strix-speculation-sampling-tests)
    add_test(NAME strix-speculation-sampling-tests COMMAND strix-speculation-sampling-tests)

    add_executable(strix-speculation-multi-draft-tests tests/speculation_multi_draft_tests.cpp)
    target_link_libraries(strix-speculation-multi-draft-tests PRIVATE strix_core)
    strix_target_warnings(strix-speculation-multi-draft-tests)
    add_test(NAME strix-speculation-multi-draft-tests COMMAND strix-speculation-multi-draft-tests)

    add_executable(strix-speculation-sampling-distribution-tests tests/speculation_sampling_distribution_tests.cpp)
    target_link_libraries(strix-speculation-sampling-distribution-tests PRIVATE strix_core)
    strix_target_warnings(strix-speculation-sampling-distribution-tests)
    add_test(NAME strix-speculation-sampling-distribution-tests COMMAND strix-speculation-sampling-distribution-tests)

    add_executable(strix-speculation-sampling-cycle-tests tests/speculation_sampling_cycle_tests.cpp)
    target_link_libraries(strix-speculation-sampling-cycle-tests PRIVATE strix_core)
    strix_target_warnings(strix-speculation-sampling-cycle-tests)
    add_test(NAME strix-speculation-sampling-cycle-tests COMMAND strix-speculation-sampling-cycle-tests)

    add_executable(strix-speculation-sampling-executor-tests tests/speculation_sampling_executor_tests.cpp)
    target_link_libraries(strix-speculation-sampling-executor-tests PRIVATE strix_core)
    strix_target_warnings(strix-speculation-sampling-executor-tests)
    add_test(NAME strix-speculation-sampling-executor-tests COMMAND strix-speculation-sampling-executor-tests)

    add_executable(strix-thinking-loop-guard-tests tests/thinking_loop_guard_tests.cpp src/serve/thinking_loop_guard.cpp)
    target_include_directories(strix-thinking-loop-guard-tests PRIVATE include src/serve)
    target_compile_features(strix-thinking-loop-guard-tests PRIVATE cxx_std_20)
    target_link_libraries(strix-thinking-loop-guard-tests PRIVATE strix_token_sampling)
    strix_target_warnings(strix-thinking-loop-guard-tests)
    add_test(NAME strix-thinking-loop-guard-tests COMMAND strix-thinking-loop-guard-tests)

    add_executable(strix-token-sampling-tests tests/token_sampling_tests.cpp)
    target_link_libraries(strix-token-sampling-tests PRIVATE strix_core)
    strix_target_warnings(strix-token-sampling-tests)
    add_test(NAME strix-token-sampling-tests COMMAND strix-token-sampling-tests)
    add_executable(strix-token-penalties-tests tests/token_penalties_tests.cpp)
    target_link_libraries(strix-token-penalties-tests PRIVATE strix_serve)
    strix_target_warnings(strix-token-penalties-tests)
    add_test(NAME strix-token-penalties-tests COMMAND strix-token-penalties-tests)
    add_executable(strix-moe-topk-options-tests tests/moe_topk_options_tests.cpp)
    target_link_libraries(strix-moe-topk-options-tests PRIVATE strix_model_preset strix_serve_json)
    strix_target_warnings(strix-moe-topk-options-tests)
    add_test(NAME strix-moe-topk-options-tests COMMAND strix-moe-topk-options-tests "${CMAKE_CURRENT_SOURCE_DIR}")
    set_tests_properties(strix-moe-topk-options-tests PROPERTIES LABELS "cpu;moe;profile" TIMEOUT 30)

    add_executable(strix-loop-cli-tests tests/loop_cli_tests.cpp)
    target_link_libraries(strix-loop-cli-tests PRIVATE strix_model_preset strix_serve_json)
    strix_target_warnings(strix-loop-cli-tests)
    add_test(NAME strix-loop-cli-tests COMMAND strix-loop-cli-tests "${CMAKE_CURRENT_SOURCE_DIR}")
    set_tests_properties(strix-loop-cli-tests PROPERTIES LABELS "cpu;profile" TIMEOUT 30)
    add_executable(strix-serial-tp-slot-tests tests/serial_tp_slot_tests.cpp)
    target_link_libraries(strix-serial-tp-slot-tests PRIVATE strix_serve)
    strix_target_warnings(strix-serial-tp-slot-tests)
    add_test(NAME strix-serial-tp-slot-tests COMMAND strix-serial-tp-slot-tests)
    add_executable(strix-token-sampling-device-plan-tests tests/token_sampling_device_plan_tests.cpp)
    target_link_libraries(strix-token-sampling-device-plan-tests PRIVATE strix_core)
    strix_target_warnings(strix-token-sampling-device-plan-tests)
    add_test(NAME strix-token-sampling-device-plan-tests COMMAND strix-token-sampling-device-plan-tests)
    add_test(NAME strix-token-sampling-host-path-tests COMMAND strix-token-sampling-device-plan-tests --expect-host-path)
    set_tests_properties(strix-token-sampling-host-path-tests PROPERTIES ENVIRONMENT "STRIX_SAMPLE_PATH=host")
    add_executable(strix-job-sampling-tests tests/job_sampling_tests.cpp)
    target_link_libraries(strix-job-sampling-tests PRIVATE strix_core)
    strix_target_warnings(strix-job-sampling-tests)
    add_test(NAME strix-job-sampling-tests COMMAND strix-job-sampling-tests)
    set_tests_properties(strix-job-sampling-tests PROPERTIES ENVIRONMENT "STRIX_SAMPLING_REQUEST_IDENTITY=single")

    add_executable(strix-pair-sampling-host-tests tests/pair_sampling_host_tests.cpp)
    target_include_directories(strix-pair-sampling-host-tests PRIVATE src)
    target_link_libraries(strix-pair-sampling-host-tests PRIVATE strix_core)
    strix_target_warnings(strix-pair-sampling-host-tests)
    add_test(NAME strix-pair-sampling-host-tests COMMAND strix-pair-sampling-host-tests)

    add_executable(strix-cuda-serve-sampling-tests tests/cuda_serve_sampling_tests.cpp)
    target_link_libraries(strix-cuda-serve-sampling-tests PRIVATE strix_core)
    strix_target_warnings(strix-cuda-serve-sampling-tests)
    add_test(NAME strix-cuda-serve-sampling-tests COMMAND strix-cuda-serve-sampling-tests)
    set_tests_properties(strix-cuda-serve-sampling-tests PROPERTIES
        ENVIRONMENT "STRIX_SAMPLING_REQUEST_IDENTITY=single")

    add_executable(strix-cohort-sampling-tests tests/cohort_sampling_tests.cpp)
    target_link_libraries(strix-cohort-sampling-tests PRIVATE strix_serve)
    strix_target_warnings(strix-cohort-sampling-tests)
    add_test(NAME strix-cohort-sampling-tests COMMAND strix-cohort-sampling-tests)

    add_executable(strix-token-sampling-coupled-tests tests/token_sampling_coupled_tests.cpp)
    target_link_libraries(strix-token-sampling-coupled-tests PRIVATE strix_core)
    strix_target_warnings(strix-token-sampling-coupled-tests)
    add_test(NAME strix-token-sampling-coupled-tests COMMAND strix-token-sampling-coupled-tests)

    add_executable(strix-speculation-rng-tests tests/speculation_rng_tests.cpp)
    target_link_libraries(strix-speculation-rng-tests PRIVATE strix_core)
    strix_target_warnings(strix-speculation-rng-tests)
    add_test(NAME strix-speculation-rng-tests COMMAND strix-speculation-rng-tests)

    add_executable(strix-speculation-controller-tests tests/speculation_controller_tests.cpp)
    target_link_libraries(strix-speculation-controller-tests PRIVATE strix_core)
    strix_target_warnings(strix-speculation-controller-tests)
    add_test(NAME strix-speculation-controller-tests COMMAND strix-speculation-controller-tests)

    add_executable(strix-speculation-measurement-tests tests/speculation_measurement_tests.cpp)
    target_link_libraries(strix-speculation-measurement-tests PRIVATE strix_core)
    strix_target_warnings(strix-speculation-measurement-tests)
    add_test(NAME strix-speculation-measurement-tests COMMAND strix-speculation-measurement-tests)

    add_executable(strix-speculation-cycle-tests tests/speculation_cycle_tests.cpp)
    target_link_libraries(strix-speculation-cycle-tests PRIVATE strix_core)
    strix_target_warnings(strix-speculation-cycle-tests)
    add_test(NAME strix-speculation-cycle-tests COMMAND strix-speculation-cycle-tests)



    add_executable(strix-prompt-lookup-draft-tests tests/prompt_lookup_draft_tests.cpp)
    target_link_libraries(strix-prompt-lookup-draft-tests PRIVATE strix_core)
    strix_target_warnings(strix-prompt-lookup-draft-tests)
    add_test(NAME strix-prompt-lookup-draft-tests COMMAND strix-prompt-lookup-draft-tests)

    add_executable(strix-qsa-committed-pool-lease-tests tests/qsa_committed_pool_lease_tests.cpp)
    target_link_libraries(strix-qsa-committed-pool-lease-tests PRIVATE strix_core)
    strix_target_warnings(strix-qsa-committed-pool-lease-tests)
    add_test(NAME strix-qsa-committed-pool-lease-tests COMMAND strix-qsa-committed-pool-lease-tests)

    add_executable(strix-mtp-step-logits-digest-tests tests/mtp_step_logits_digest_tests.cpp)
    target_link_libraries(strix-mtp-step-logits-digest-tests PRIVATE strix_core)
    strix_target_warnings(strix-mtp-step-logits-digest-tests)
    add_test(NAME strix-mtp-step-logits-digest-tests COMMAND strix-mtp-step-logits-digest-tests)
    add_executable(strix-qsa-committed-pool-tests tests/qsa_committed_pool_tests.cpp)
    target_link_libraries(strix-qsa-committed-pool-tests PRIVATE strix_core)
    strix_target_warnings(strix-qsa-committed-pool-tests)
    add_test(NAME strix-qsa-committed-pool-tests COMMAND strix-qsa-committed-pool-tests)

    add_executable(strix-sparse-key-selection-plan-tests tests/sparse_key_selection_plan_tests.cpp)
    target_link_libraries(strix-sparse-key-selection-plan-tests PRIVATE strix_core)
    strix_target_warnings(strix-sparse-key-selection-plan-tests)
    add_test(NAME strix-sparse-key-selection-plan-tests COMMAND strix-sparse-key-selection-plan-tests)

    add_executable(strix-compiled-mtp-draft-plan-tests tests/compiled_mtp_draft_plan_tests.cpp)
    target_link_libraries(strix-compiled-mtp-draft-plan-tests PRIVATE strix_core)
    strix_target_warnings(strix-compiled-mtp-draft-plan-tests)
    add_test(NAME strix-compiled-mtp-draft-plan-tests COMMAND strix-compiled-mtp-draft-plan-tests)

    add_executable(strix-mtp-draft-cycle-input-tests tests/mtp_draft_cycle_input_tests.cpp)
    target_link_libraries(strix-mtp-draft-cycle-input-tests PRIVATE strix_core)
    strix_target_warnings(strix-mtp-draft-cycle-input-tests)
    add_test(NAME strix-mtp-draft-cycle-input-tests COMMAND strix-mtp-draft-cycle-input-tests)

    add_executable(strix-mtp-fast-draft-geometry-tests tests/mtp_fast_draft_geometry_tests.cpp)
    target_link_libraries(strix-mtp-fast-draft-geometry-tests PRIVATE strix_core)
    strix_target_warnings(strix-mtp-fast-draft-geometry-tests)
    add_test(NAME strix-mtp-fast-draft-geometry-tests COMMAND strix-mtp-fast-draft-geometry-tests)

    add_executable(strix-mtp-ngram-draft-tests tests/mtp_ngram_draft_tests.cpp)
    target_link_libraries(strix-mtp-ngram-draft-tests PRIVATE strix_core)
    strix_target_warnings(strix-mtp-ngram-draft-tests)
    add_test(NAME strix-mtp-ngram-draft-tests COMMAND strix-mtp-ngram-draft-tests)

    add_executable(strix-mtp-frame-draft-tests tests/mtp_frame_draft_tests.cpp)
    target_link_libraries(strix-mtp-frame-draft-tests PRIVATE strix_core)
    strix_target_warnings(strix-mtp-frame-draft-tests)
    add_test(NAME strix-mtp-frame-draft-tests COMMAND strix-mtp-frame-draft-tests)

    add_executable(strix-mtp-context-draft-tests tests/mtp_context_draft_tests.cpp)
    target_link_libraries(strix-mtp-context-draft-tests PRIVATE strix_core)
    strix_target_warnings(strix-mtp-context-draft-tests)
    add_test(NAME strix-mtp-context-draft-tests COMMAND strix-mtp-context-draft-tests)

    add_executable(strix-mtp-draft-activation-tests tests/mtp_draft_activation_tests.cpp)
    target_link_libraries(strix-mtp-draft-activation-tests PRIVATE strix_core)
    strix_target_warnings(strix-mtp-draft-activation-tests)
    add_test(NAME strix-mtp-draft-activation-tests COMMAND strix-mtp-draft-activation-tests)

    add_executable(strix-mtp-forward-replay-tests tests/mtp_forward_replay_tests.cpp)
    target_link_libraries(strix-mtp-forward-replay-tests PRIVATE strix_core)
    strix_target_warnings(strix-mtp-forward-replay-tests)
    add_test(NAME strix-mtp-forward-replay-tests COMMAND strix-mtp-forward-replay-tests)

    add_executable(strix-hip-mtp-decode-options-tests tests/hip_mtp_decode_options_tests.cpp)
    target_link_libraries(strix-hip-mtp-decode-options-tests PRIVATE strix_core)
    strix_target_warnings(strix-hip-mtp-decode-options-tests)
    add_test(NAME strix-hip-mtp-decode-options-tests COMMAND strix-hip-mtp-decode-options-tests)
    add_executable(strix-pair-baseline-tests tests/pair_baseline_tests.cpp)
    target_link_libraries(strix-pair-baseline-tests PRIVATE strix_core strix_serve_config strix_serve_json)
    target_include_directories(strix-pair-baseline-tests PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
    strix_target_warnings(strix-pair-baseline-tests)
    foreach(mode cli env default)
        add_test(NAME strix-pair-baseline-${mode}-tests COMMAND strix-pair-baseline-tests ${mode})
    endforeach()

    add_executable(strix-mtp-forward-golden-file-tests tests/mtp_forward_golden_file_tests.cpp)
    target_link_libraries(strix-mtp-forward-golden-file-tests PRIVATE strix_core)
    strix_target_warnings(strix-mtp-forward-golden-file-tests)
    add_test(NAME strix-mtp-forward-golden-file-tests COMMAND strix-mtp-forward-golden-file-tests)

    add_executable(strix-mtp-target-window-policy-tests tests/mtp_target_window_policy_tests.cpp)
    target_link_libraries(strix-mtp-target-window-policy-tests PRIVATE strix_core)
    strix_target_warnings(strix-mtp-target-window-policy-tests)
    add_test(NAME strix-mtp-target-window-policy-tests COMMAND strix-mtp-target-window-policy-tests)

    add_executable(strix-mtp-window-controller-tests tests/mtp_window_controller_tests.cpp)
    target_link_libraries(strix-mtp-window-controller-tests PRIVATE strix_core)
    strix_target_warnings(strix-mtp-window-controller-tests)
    add_test(NAME strix-mtp-window-controller-tests COMMAND strix-mtp-window-controller-tests)
    add_executable(strix-cost-table-cache-tests tests/cost_table_cache_tests.cpp)
    target_link_libraries(strix-cost-table-cache-tests PRIVATE strix_core)
    strix_target_warnings(strix-cost-table-cache-tests)
    add_test(NAME strix-cost-table-cache-tests COMMAND strix-cost-table-cache-tests)
    add_executable(strix-mtp-depth-window-controller-tests tests/mtp_depth_window_controller_tests.cpp)
    target_link_libraries(strix-mtp-depth-window-controller-tests PRIVATE strix_core)
    strix_target_warnings(strix-mtp-depth-window-controller-tests)
    add_test(NAME strix-mtp-depth-window-controller-tests COMMAND strix-mtp-depth-window-controller-tests)
    if(NOT STRIX_CUDA_DS41_ONLY)
        add_executable(strix-mtp-profile-data-tests tests/mtp_profile_data_tests.cpp)
        target_compile_features(strix-mtp-profile-data-tests PRIVATE cxx_std_20)
        target_include_directories(strix-mtp-profile-data-tests PRIVATE "${CMAKE_CURRENT_BINARY_DIR}/generated")
        strix_target_warnings(strix-mtp-profile-data-tests)
        add_test(NAME strix-mtp-profile-data-tests COMMAND strix-mtp-profile-data-tests "${CMAKE_CURRENT_SOURCE_DIR}/models")
    endif()
    add_executable(strix-mtp-draft-cut-tests tests/mtp_draft_cut_tests.cpp)
    target_link_libraries(strix-mtp-draft-cut-tests PRIVATE strix_core)
    strix_target_warnings(strix-mtp-draft-cut-tests)
    add_test(NAME strix-mtp-draft-cut-tests COMMAND strix-mtp-draft-cut-tests)
    add_executable(strix-mtp-draft-split-tests tests/mtp_draft_split_tests.cpp)
    target_link_libraries(strix-mtp-draft-split-tests PRIVATE strix_core)
    strix_target_warnings(strix-mtp-draft-split-tests)
    add_test(NAME strix-mtp-draft-split-tests COMMAND strix-mtp-draft-split-tests)
    add_executable(strix-mtp-shared-execution-witness-tests tests/mtp_shared_execution_witness_tests.cpp)
    target_link_libraries(strix-mtp-shared-execution-witness-tests PRIVATE strix_core)
    strix_target_warnings(strix-mtp-shared-execution-witness-tests)
    add_test(NAME strix-mtp-shared-execution-witness-tests COMMAND strix-mtp-shared-execution-witness-tests)

    add_executable(strix-mtp-sidecar-binding-tests tests/mtp_sidecar_binding_tests.cpp)
    target_link_libraries(strix-mtp-sidecar-binding-tests PRIVATE strix_core)
    strix_target_warnings(strix-mtp-sidecar-binding-tests)
    add_test(NAME strix-mtp-sidecar-binding-tests COMMAND strix-mtp-sidecar-binding-tests)

    add_executable(strix-mtp-forward-semantics-tests tests/mtp_forward_semantics_tests.cpp)
    target_link_libraries(strix-mtp-forward-semantics-tests PRIVATE strix_core)
    strix_target_warnings(strix-mtp-forward-semantics-tests)
    add_test(NAME strix-mtp-forward-semantics-tests COMMAND strix-mtp-forward-semantics-tests)

    add_executable(strix-mtp-forward-contract-tests tests/mtp_forward_contract_tests.cpp)
    target_link_libraries(strix-mtp-forward-contract-tests PRIVATE strix_core)
    strix_target_warnings(strix-mtp-forward-contract-tests)
    add_test(NAME strix-mtp-forward-contract-tests COMMAND strix-mtp-forward-contract-tests)

    add_executable(strix-mtp-forward-runtime-tests tests/mtp_forward_runtime_tests.cpp)
    target_link_libraries(strix-mtp-forward-runtime-tests PRIVATE strix_core)
    strix_target_warnings(strix-mtp-forward-runtime-tests)
    add_test(NAME strix-mtp-forward-runtime-tests COMMAND strix-mtp-forward-runtime-tests)

    add_executable(strix-mtp-draft-readiness-tests tests/mtp_draft_readiness_tests.cpp)
    target_link_libraries(strix-mtp-draft-readiness-tests PRIVATE strix_core)
    strix_target_warnings(strix-mtp-draft-readiness-tests)
    add_test(NAME strix-mtp-draft-readiness-tests COMMAND strix-mtp-draft-readiness-tests)

    add_executable(strix-mtp-draft-qualification-tests tests/mtp_draft_qualification_tests.cpp)
    target_link_libraries(strix-mtp-draft-qualification-tests PRIVATE strix_core)
    strix_target_warnings(strix-mtp-draft-qualification-tests)
    add_test(NAME strix-mtp-draft-qualification-tests COMMAND strix-mtp-draft-qualification-tests)

    add_executable(strix-qualified-mtp-draft-backend-tests tests/qualified_mtp_draft_backend_tests.cpp)
    target_link_libraries(strix-qualified-mtp-draft-backend-tests PRIVATE strix_core)
    strix_target_warnings(strix-qualified-mtp-draft-backend-tests)
    add_test(NAME strix-qualified-mtp-draft-backend-tests COMMAND strix-qualified-mtp-draft-backend-tests)

    add_executable(strix-qualified-mtp-forward-runtime-tests tests/qualified_mtp_forward_runtime_tests.cpp)
    target_link_libraries(strix-qualified-mtp-forward-runtime-tests PRIVATE strix_core)
    strix_target_warnings(strix-qualified-mtp-forward-runtime-tests)
    add_test(NAME strix-qualified-mtp-forward-runtime-tests COMMAND strix-qualified-mtp-forward-runtime-tests)

    add_executable(strix-mtp-attention-contract-tests tests/mtp_attention_contract_tests.cpp)
    target_link_libraries(strix-mtp-attention-contract-tests PRIVATE strix_core)
    strix_target_warnings(strix-mtp-attention-contract-tests)
    add_test(NAME strix-mtp-attention-contract-tests COMMAND strix-mtp-attention-contract-tests)

    add_executable(strix-mtp-memory-state-tests tests/mtp_memory_state_tests.cpp)
    target_link_libraries(strix-mtp-memory-state-tests PRIVATE strix_core)
    strix_target_warnings(strix-mtp-memory-state-tests)
    add_test(NAME strix-mtp-memory-state-tests COMMAND strix-mtp-memory-state-tests)

    add_executable(strix-mtp-draft-state-contract-tests tests/mtp_draft_state_contract_tests.cpp)
    target_link_libraries(strix-mtp-draft-state-contract-tests PRIVATE strix_core)
    strix_target_warnings(strix-mtp-draft-state-contract-tests)
    add_test(NAME strix-mtp-draft-state-contract-tests COMMAND strix-mtp-draft-state-contract-tests)

    add_executable(strix-mtp-draft-state-memory-tests tests/mtp_draft_state_memory_tests.cpp)
    target_link_libraries(strix-mtp-draft-state-memory-tests PRIVATE strix_core)
    strix_target_warnings(strix-mtp-draft-state-memory-tests)
    add_test(NAME strix-mtp-draft-state-memory-tests COMMAND strix-mtp-draft-state-memory-tests)

    add_executable(strix-mtp-output-contract-tests tests/mtp_output_contract_tests.cpp)
    target_link_libraries(strix-mtp-output-contract-tests PRIVATE strix_core)
    strix_target_warnings(strix-mtp-output-contract-tests)
    add_test(NAME strix-mtp-output-contract-tests COMMAND strix-mtp-output-contract-tests)

    add_executable(strix-mtp-input-fusion-tests tests/mtp_input_fusion_tests.cpp)
    target_link_libraries(strix-mtp-input-fusion-tests PRIVATE strix_core)
    strix_target_warnings(strix-mtp-input-fusion-tests)
    add_test(NAME strix-mtp-input-fusion-tests COMMAND strix-mtp-input-fusion-tests)

    add_executable(strix-mtp-draft-tensor-audit-tests tests/mtp_draft_tensor_audit_tests.cpp)
    target_link_libraries(strix-mtp-draft-tensor-audit-tests PRIVATE strix_core)
    strix_target_warnings(strix-mtp-draft-tensor-audit-tests)
    add_test(NAME strix-mtp-draft-tensor-audit-tests COMMAND strix-mtp-draft-tensor-audit-tests)

    add_executable(strix-mtp-draft-contract-tests tests/mtp_draft_contract_tests.cpp)
    target_link_libraries(strix-mtp-draft-contract-tests PRIVATE strix_core)
    strix_target_warnings(strix-mtp-draft-contract-tests)
    add_test(NAME strix-mtp-draft-contract-tests COMMAND strix-mtp-draft-contract-tests)

    add_executable(strix-mtp-draft-binding-tests tests/mtp_draft_binding_tests.cpp)
    target_link_libraries(strix-mtp-draft-binding-tests PRIVATE strix_core)
    strix_target_warnings(strix-mtp-draft-binding-tests)
    add_test(NAME strix-mtp-draft-binding-tests COMMAND strix-mtp-draft-binding-tests)

    add_executable(strix-draft-proposal-state-tests tests/draft_proposal_state_tests.cpp)
    target_link_libraries(strix-draft-proposal-state-tests PRIVATE strix_core)
    strix_target_warnings(strix-draft-proposal-state-tests)
    add_test(NAME strix-draft-proposal-state-tests COMMAND strix-draft-proposal-state-tests)

    add_executable(strix-speculation-executor-tests tests/speculation_executor_tests.cpp)
    target_link_libraries(strix-speculation-executor-tests PRIVATE strix_core)
    strix_target_warnings(strix-speculation-executor-tests)
    add_test(NAME strix-speculation-executor-tests COMMAND strix-speculation-executor-tests)

    add_executable(strix-compiled-speculation-backend-tests tests/compiled_speculation_backend_tests.cpp)
    target_link_libraries(strix-compiled-speculation-backend-tests PRIVATE strix_core)
    strix_target_warnings(strix-compiled-speculation-backend-tests)
    add_test(NAME strix-compiled-speculation-backend-tests COMMAND strix-compiled-speculation-backend-tests)

    add_executable(strix-compiled-sampled-speculation-backend-tests tests/compiled_sampled_speculation_backend_tests.cpp)
    target_link_libraries(strix-compiled-sampled-speculation-backend-tests PRIVATE strix_core)
    strix_target_warnings(strix-compiled-sampled-speculation-backend-tests)
    add_test(NAME strix-compiled-sampled-speculation-backend-tests COMMAND strix-compiled-sampled-speculation-backend-tests)

    add_executable(strix-speculative-verify-plan-tests tests/speculative_verify_plan_tests.cpp)
    target_link_libraries(strix-speculative-verify-plan-tests PRIVATE strix_core)
    strix_target_warnings(strix-speculative-verify-plan-tests)
    add_test(NAME strix-speculative-verify-plan-tests COMMAND strix-speculative-verify-plan-tests)

    add_executable(strix-speculative-verify-binding-tests tests/speculative_verify_binding_tests.cpp)
    target_link_libraries(strix-speculative-verify-binding-tests PRIVATE strix_core)
    strix_target_warnings(strix-speculative-verify-binding-tests)
    add_test(NAME strix-speculative-verify-binding-tests COMMAND strix-speculative-verify-binding-tests)

    add_executable(strix-arithmetic-lineage-scale-tests tests/arithmetic_lineage_scale_tests.cpp)
    target_link_libraries(strix-arithmetic-lineage-scale-tests PRIVATE strix_core)
    strix_target_warnings(strix-arithmetic-lineage-scale-tests)
    add_test(NAME strix-arithmetic-lineage-scale-tests COMMAND strix-arithmetic-lineage-scale-tests)

    add_executable(strix-compiled-speculative-verify-tests tests/compiled_speculative_verify_tests.cpp)
    target_link_libraries(strix-compiled-speculative-verify-tests PRIVATE strix_core)
    strix_target_warnings(strix-compiled-speculative-verify-tests)
    add_test(NAME strix-compiled-speculative-verify-tests COMMAND strix-compiled-speculative-verify-tests)
    add_test(NAME strix-compiled-speculative-verify-gdn-q8-rows-tests COMMAND strix-compiled-speculative-verify-tests)
    set_tests_properties(strix-compiled-speculative-verify-gdn-q8-rows-tests PROPERTIES ENVIRONMENT "STRIX_PREFILL_GDN_Q8_ROWS=1")
    add_test(NAME strix-compiled-speculative-verify-compact-images-off-tests COMMAND strix-compiled-speculative-verify-tests)
    set_tests_properties(strix-compiled-speculative-verify-compact-images-off-tests PROPERTIES ENVIRONMENT "STRIX_QPF2K_COMPACT_IMAGES=0")
    add_test(NAME strix-compiled-speculative-verify-compact-inputs-tests COMMAND strix-compiled-speculative-verify-tests)
    set_tests_properties(strix-compiled-speculative-verify-compact-inputs-tests PROPERTIES ENVIRONMENT "STRIX_QPF2K_COMPACT_INPUTS=1")
    add_test(NAME strix-compiled-speculative-verify-compact-inputs-only-tests COMMAND strix-compiled-speculative-verify-tests)
    set_tests_properties(strix-compiled-speculative-verify-compact-inputs-only-tests PROPERTIES
        ENVIRONMENT "STRIX_QPF2K_COMPACT_INPUTS=1;STRIX_QPF2K_COMPACT_IMAGES=0")

    add_executable(strix-hip-gdn-identity-tests tests/hip_gdn_identity_tests.cpp)
    target_link_libraries(strix-hip-gdn-identity-tests PRIVATE strix_core)
    strix_target_warnings(strix-hip-gdn-identity-tests)
    foreach(fuse IN ITEMS 0 1)
        add_test(NAME strix-hip-gdn-identity-fuse-${fuse}-tests COMMAND strix-hip-gdn-identity-tests ${fuse})
        add_test(NAME strix-compiled-speculative-verify-fuse-${fuse}-tests COMMAND strix-compiled-speculative-verify-tests)
        set_tests_properties(strix-hip-gdn-identity-fuse-${fuse}-tests strix-compiled-speculative-verify-fuse-${fuse}-tests
            PROPERTIES LABELS "cpu" ENVIRONMENT "STRIX_QWEN_DECODE_FUSE=${fuse};STRIX_BASELINE=0;STRIX_QPF2K_DEFAULTS=1")
    endforeach()

    add_executable(strix-speculative-verify-runtime-tests tests/speculative_verify_runtime_tests.cpp)
    target_link_libraries(strix-speculative-verify-runtime-tests PRIVATE strix_core)
    strix_target_warnings(strix-speculative-verify-runtime-tests)
    add_test(NAME strix-speculative-verify-runtime-tests COMMAND strix-speculative-verify-runtime-tests)

    add_executable(strix-known-window-rows-binding-tests tests/known_window_rows_binding_tests.cpp)
    target_include_directories(strix-known-window-rows-binding-tests PRIVATE include)
    target_compile_features(strix-known-window-rows-binding-tests PRIVATE cxx_std_20)
    strix_target_warnings(strix-known-window-rows-binding-tests)
    add_test(NAME strix-known-window-rows-binding-tests COMMAND strix-known-window-rows-binding-tests)

    strix_find_python_interpreter(QUIET)
    if(Python3_Interpreter_FOUND)
        add_test(NAME strix-qwen-yarn-python-check
            COMMAND ${Python3_EXECUTABLE} -B ${CMAKE_SOURCE_DIR}/tools/oracles/qwen_yarn_table_check.py
                --emitter $<TARGET_FILE:strix-qwen-yarn-table-tests>)
        add_test(NAME strix-qsa-score-split-loads-tests
            COMMAND ${Python3_EXECUTABLE} -B ${CMAKE_SOURCE_DIR}/tests/qsa_score_split_loads_tests.py)
        add_test(NAME strix-session-gate-tests
            COMMAND ${Python3_EXECUTABLE} -B ${CMAKE_SOURCE_DIR}/tests/session_gate_tests.py)
        add_test(NAME strix-ds41-pair-setup-tests
            COMMAND ${Python3_EXECUTABLE} -B ${CMAKE_SOURCE_DIR}/tests/ds41_pair_setup_tests.py)
        add_test(NAME strix-sampled-coupled-gate-tests
            COMMAND ${Python3_EXECUTABLE} -B ${CMAKE_SOURCE_DIR}/tests/sampled_coupled_gate_tests.py)
        add_test(NAME strix-qwen-prefill-public-controls-gate-tests
            COMMAND ${Python3_EXECUTABLE} -B ${CMAKE_SOURCE_DIR}/tests/qwen_prefill_public_controls_gate_tests.py)
        add_test(NAME strix-qwen-decode-fuse-gate-tests
            COMMAND ${Python3_EXECUTABLE} -B ${CMAKE_SOURCE_DIR}/tests/qwen_decode_fuse_gate_tests.py)
        add_test(NAME strix-ctest-evidence-tests
            COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/ctest_evidence_tests.py)
        add_test(NAME strix-queue-trace-evidence-tests
            COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/queue_trace_evidence_tests.py)
        add_test(NAME strix-serve-cycles-tests
            COMMAND ${Python3_EXECUTABLE} -B ${CMAKE_CURRENT_SOURCE_DIR}/tests/serve_cycles_tests.py)
        add_test(NAME strix-runtime-inventory-tests
            COMMAND ${Python3_EXECUTABLE} -B ${CMAKE_SOURCE_DIR}/tests/runtime_inventory_tests.py)
        # Option qualification kit (needs numpy). Package imports, so run from the source root.
        add_test(NAME strix-turbo-bar-python-tests
            COMMAND ${Python3_EXECUTABLE} -B -m unittest discover -s tools/qualification/turbo_bar/tests
            WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})
        add_test(NAME strix-turbo-bench-python-tests
            COMMAND ${Python3_EXECUTABLE} -B -m unittest discover -s scripts/bench/turbo
            WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})
        add_test(NAME strix-option-qual-core-tests
            COMMAND ${Python3_EXECUTABLE} -B -m unittest tools.qualification.option_qual.tests.test_core
            WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})
        set_tests_properties(strix-option-qual-core-tests PROPERTIES
            TIMEOUT 3600 ENVIRONMENT "OMP_NUM_THREADS=1;OPENBLAS_NUM_THREADS=1")
        # The end-to-end module is the longest host test (~8.5 min serial on a 4-core CI runner). It runs as
        # deterministic shards (every test id in exactly one shard, tools/ci/unittest_shard.py) so a parallel
        # ctest spreads it; the high COST makes a parallel ctest start the shards first.
        set(strix_option_qual_e2e_shards 6)
        math(EXPR strix_option_qual_e2e_last "${strix_option_qual_e2e_shards} - 1")
        foreach(strix_shard RANGE ${strix_option_qual_e2e_last})
            add_test(NAME strix-option-qual-end-to-end-tests-${strix_shard}
                COMMAND ${Python3_EXECUTABLE} -B ${CMAKE_SOURCE_DIR}/tools/ci/unittest_shard.py
                    tools.qualification.option_qual.tests.test_end_to_end ${strix_shard} ${strix_option_qual_e2e_shards}
                WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})
            set_tests_properties(strix-option-qual-end-to-end-tests-${strix_shard} PROPERTIES
                TIMEOUT 3600 COST 1000 ENVIRONMENT "OMP_NUM_THREADS=1;OPENBLAS_NUM_THREADS=1")
        endforeach()
        # FAST gate v2 statistics (per-window null-relative KL, held-out dNLL + se, route replay bookkeeping).
        add_test(NAME strix-fast-gate-v2-tests
            COMMAND ${Python3_EXECUTABLE} -B -m unittest discover -s tools/strix-gate -p test_gate_v2.py
            WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})
        add_test(NAME strix-gate-promotion-tests
            COMMAND ${Python3_EXECUTABLE} -B -m unittest discover -s tools/strix-gate -p test_promote.py
            WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})
        add_test(NAME strix-paired-quality-tests
            COMMAND ${Python3_EXECUTABLE} -B -m unittest discover -s tools/strix-gate -p test_paired_quality.py
            WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})
    endif()
    if(Python3_Interpreter_FOUND)
        add_test(NAME strix-long-heldout-tests
            COMMAND ${Python3_EXECUTABLE} -B -m unittest discover -s tools/strix-gate -p test_long_windows.py
            WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})
        add_test(NAME strix-profile-receipts-tests
            COMMAND ${Python3_EXECUTABLE} -B ${CMAKE_SOURCE_DIR}/tools/ci/check_profile_receipts.py)
        add_test(NAME strix-dual-transport-runner-tests
            COMMAND ${Python3_EXECUTABLE} -B -W error::ResourceWarning ${CMAKE_SOURCE_DIR}/lab/transport/test_dual_tbstream.py)
        add_test(NAME strix-private-kernel-preparation-tests
            COMMAND ${Python3_EXECUTABLE} -B ${CMAKE_SOURCE_DIR}/lab/direct_gpu_stream/kernel/test_build_private_kernel.py)
        add_test(NAME strix-native-numerical-campaign-tests
            COMMAND ${Python3_EXECUTABLE} -B ${CMAKE_SOURCE_DIR}/lab/native_campaign/numerical/test_campaign.py)
        add_test(NAME strix-native-raw-import-tests
            COMMAND ${Python3_EXECUTABLE} -B ${CMAKE_SOURCE_DIR}/lab/native_campaign/numerical/test_raw_import.py)
        add_test(
            NAME strix-python-oracle-tests
            COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/tools/oracles/test_qwen4_exp_oracle.py
        )
        add_test(
            NAME strix-ple-qualification-tests
            COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/lab/sparse_lookup/test_qualify_serial_ple.py
        )
        add_test(
            NAME strix-ple-policy-sweep-tests
            COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/lab/sparse_lookup/test_sweep_serial_ple.py
        )
    endif()
endif()


option(STRIX_DPP_REDUCE "Use exact DPP exchanges in guarded Qwen reductions (build-time lever, off unless requested)" OFF)

if(BUILD_TESTING)
    add_executable(strix-stored-i4-host-tests tests/stored_i4_host_tests.cpp)
    target_include_directories(strix-stored-i4-host-tests PRIVATE src)
    target_compile_features(strix-stored-i4-host-tests PRIVATE cxx_std_20)
    add_test(NAME strix-stored-i4-host-tests COMMAND strix-stored-i4-host-tests)
    add_executable(strix-moe-int4-layer-policy-host-tests tests/moe_int4_layer_policy_host_tests.cpp)
    target_include_directories(strix-moe-int4-layer-policy-host-tests PRIVATE src)
    target_compile_features(strix-moe-int4-layer-policy-host-tests PRIVATE cxx_std_20)
    add_test(NAME strix-moe-int4-layer-policy-host-tests COMMAND strix-moe-int4-layer-policy-host-tests)
    add_executable(strix-iu4-route-host-tests tests/iu4_route_host_tests.cpp)
    target_include_directories(strix-iu4-route-host-tests PRIVATE src include)
    target_compile_features(strix-iu4-route-host-tests PRIVATE cxx_std_20)
    strix_target_warnings(strix-iu4-route-host-tests)
    add_test(NAME strix-iu4-route-host-tests COMMAND strix-iu4-route-host-tests)
endif()

if(STRIX_ENABLE_HIP_RUNTIME)
    enable_language(HIP)
    # Standalone probes and fixtures also include the shared wave reductions.
    add_library(strix_hip_policy INTERFACE)
    target_compile_definitions(strix_hip_policy INTERFACE STRIX_DPP_REDUCE=$<BOOL:${STRIX_DPP_REDUCE}>)
    link_libraries(strix_hip_policy)
    strix_guard_hip_ccache()
    include_directories("$<$<COMPILE_LANGUAGE:HIP>:${CMAKE_CURRENT_SOURCE_DIR}/include>")

    # CMake's HIP language drives device compilation directly. ROCm 7.x
    # development images do not necessarily ship the legacy hipConfig.cmake /
    # hip::host package target, so locate the runtime header/library from the
    # toolkit instead of requiring that package surface. The compiler's own ROCm root comes before
    # /opt/rocm so a toolkit selected only by CMAKE_HIP_COMPILER gets its own headers and runtime.
    find_path(
        STRIX_HIP_INCLUDE_DIR
        NAMES hip/hip_runtime.h
        HINTS "$ENV{ROCM_PATH}" "${CMAKE_HIP_COMPILER_ROCM_ROOT}" /opt/rocm
        PATH_SUFFIXES include
        REQUIRED
    )
    find_library(
        STRIX_HIP_RUNTIME_LIBRARY
        NAMES amdhip64
        HINTS "$ENV{ROCM_PATH}" "${CMAKE_HIP_COMPILER_ROCM_ROOT}" /opt/rocm
        PATH_SUFFIXES lib lib64
        REQUIRED
    )
    if(TARGET strix_tierstream AND NOT STRIX_ENABLE_CUDA_DS41)
        target_link_libraries(strix_tierstream INTERFACE "${STRIX_HIP_RUNTIME_LIBRARY}")
        strix_check_tierstream()
    endif()
    add_library(strix_hip_tiered_head STATIC src/hip_tiered_head_launcher.hip)
    target_include_directories(strix_hip_tiered_head PUBLIC src include PRIVATE "${STRIX_HIP_INCLUDE_DIR}")
    target_compile_options(strix_hip_tiered_head PRIVATE -O3 ${STRIX_HIP_WAVE32_FLAG} -fno-fast-math
        -ffp-contract=off -fdenormal-fp-math=ieee)
    set_target_properties(strix_hip_tiered_head PROPERTIES HIP_STANDARD 20 HIP_STANDARD_REQUIRED ON
        HIP_ARCHITECTURES "${STRIX_HIP_ARCHS}")
    strix_target_warnings(strix_hip_tiered_head)
    target_link_libraries(strix_hip_tiered_head PUBLIC strix_tiered_head_plan "${STRIX_HIP_RUNTIME_LIBRARY}")

    add_library(strix_tiled_core STATIC src/core/wmma_tiled.hip src/core/hip_prompt_projection.hip)
    target_include_directories(strix_tiled_core PUBLIC src include PRIVATE "${STRIX_HIP_INCLUDE_DIR}")
    target_compile_options(strix_tiled_core PRIVATE -O3 ${STRIX_HIP_WAVE32_FLAG} -fno-fast-math -ffp-contract=off
        -fhip-fp32-correctly-rounded-divide-sqrt)
    set_target_properties(strix_tiled_core PROPERTIES HIP_STANDARD 20 HIP_STANDARD_REQUIRED ON HIP_ARCHITECTURES "${STRIX_HIP_ARCHS}")
    target_link_libraries(strix_tiled_core PUBLIC "${STRIX_HIP_RUNTIME_LIBRARY}" strix_hip_tiered_head)
    # Compiled launches of rot-lut4-g32-v1 / rot-lut6-g32-v1 matrices (row decode, batch decode, prefill), the upload
    # of a pack entry, and the binding registry the shared families consult (strix/hip_rot_lut_binding.hpp). Its own
    # library, model-agnostic: an engine links it and offers its matrices; with no pack bound every family keeps its
    # incumbent launch. Its bench and the Qwen decoder's opt-in --dflash-rot-lut drafter images link it as well; no
    # default route launches it. It also holds the device half of the hybrid sidecar overlay
    # (strix/hip_hybrid_rot_lut_overlay.hpp): the engines that bind the overlay link it; with the overlay switches unset
    # nothing of it runs.
    # The overlay's device half is host code over the HIP runtime: compiled as HIP like the launcher, so the target's
    # wave32 / denormal options and the HIP platform macros apply to both sources.
    set_source_files_properties(src/hip_hybrid_rot_lut_overlay.cpp PROPERTIES LANGUAGE HIP)
    add_library(strix_hip_rot_lut STATIC src/hip_rot_lut_launcher.hip src/hip_rot_lut_binding.hip
        src/hip_rot_lut325_launcher.hip src/hip_rot_lut275_launcher.hip src/hip_rot_lut225_launcher.hip
        src/hip_hybrid_rot_lut_overlay.cpp)
    target_include_directories(strix_hip_rot_lut PUBLIC src include PRIVATE "${STRIX_HIP_INCLUDE_DIR}")
    target_compile_options(strix_hip_rot_lut PRIVATE
        -O3 ${STRIX_HIP_WAVE32_FLAG} -fno-fast-math -ffp-contract=off -fdenormal-fp-math=ieee)
    set_target_properties(strix_hip_rot_lut PROPERTIES HIP_STANDARD 20 HIP_STANDARD_REQUIRED ON HIP_ARCHITECTURES "${STRIX_HIP_ARCHS}")
    target_link_libraries(strix_hip_rot_lut PUBLIC strix-weight "${STRIX_HIP_RUNTIME_LIBRARY}")
    strix_target_warnings(strix_hip_rot_lut)
    # Device half of the H64 pair plain coder (strix_rot_lut_pack_hip, defined with strix-rot-lut-pack-build).
    # No contraction and IEEE denormals: the FP32 rotation and the FP64 scale search round exactly as the host coder.
    target_sources(strix_rot_lut_pack_hip PRIVATE src/core/rot_lut_pair_coder.hip)
    target_compile_definitions(strix_rot_lut_pack_hip PRIVATE STRIX_ROT_LUT_PACK_HIP_ENABLED=1)
    target_include_directories(strix_rot_lut_pack_hip PRIVATE "${STRIX_HIP_INCLUDE_DIR}")
    target_link_libraries(strix_rot_lut_pack_hip PRIVATE strix_hip_policy "${STRIX_HIP_RUNTIME_LIBRARY}")
    target_compile_options(strix_rot_lut_pack_hip PRIVATE
        "$<$<COMPILE_LANGUAGE:HIP>:-O3;${STRIX_HIP_WAVE32_FLAG};-fno-fast-math;-ffp-contract=off;-fdenormal-fp-math=ieee>")
    if(NOT MSVC)
        set(_strix_rlp_hip_warn -Wall -Wextra -Wpedantic -Wconversion -Wshadow)
        if(STRIX_WARNINGS_AS_ERRORS)
            list(APPEND _strix_rlp_hip_warn -Werror)
        endif()
        target_compile_options(strix_rot_lut_pack_hip PRIVATE "$<$<COMPILE_LANGUAGE:HIP>:${_strix_rlp_hip_warn}>")
    endif()
    set_target_properties(strix_rot_lut_pack_hip PROPERTIES HIP_STANDARD 20 HIP_STANDARD_REQUIRED ON
        HIP_ARCHITECTURES "${STRIX_HIP_ARCHS}")
    # The tool links the HIP objects of the coder, so it links as HIP and needs the device targets too.
    set_target_properties(strix-rot-lut-pack-build PROPERTIES HIP_ARCHITECTURES "${STRIX_HIP_ARCHS}")
    if(STRIX_CHECK_KERNEL_SCRATCH)
        strix_check_kernel_scratch(strix-rot-lut-pack-build)
    endif()
    if(BUILD_TESTING)
        # Host C++ only: links the coder library and the HIP runtime. --bench prints CPU vs device coder timings.
        add_executable(strix-hip-rot-lut-pack-coder-tests tests/hip_rot_lut_pack_coder_tests.cpp)
        target_compile_definitions(strix-hip-rot-lut-pack-coder-tests PRIVATE __HIP_PLATFORM_AMD__=1)
        target_include_directories(strix-hip-rot-lut-pack-coder-tests SYSTEM PRIVATE "${STRIX_HIP_INCLUDE_DIR}")
        target_include_directories(strix-hip-rot-lut-pack-coder-tests PRIVATE include src)
        target_link_libraries(strix-hip-rot-lut-pack-coder-tests PRIVATE strix_rot_lut_pack_hip strix-weight
            "${STRIX_HIP_RUNTIME_LIBRARY}" Threads::Threads)
        set_target_properties(strix-hip-rot-lut-pack-coder-tests PROPERTIES HIP_ARCHITECTURES "${STRIX_HIP_ARCHS}")
        strix_target_warnings(strix-hip-rot-lut-pack-coder-tests)
        if(NOT MSVC)
            target_compile_options(strix-hip-rot-lut-pack-coder-tests PRIVATE -ffp-contract=off)
        endif()
        add_test(NAME strix-hip-rot-lut-pack-coder-tests COMMAND strix-hip-rot-lut-pack-coder-tests)
        set_tests_properties(strix-hip-rot-lut-pack-coder-tests PROPERTIES SKIP_RETURN_CODE 77 LABELS "gpu;hip")
    endif()
    add_executable(strix-hip-rot-lut325-bench EXCLUDE_FROM_ALL tools/bench/rot_lut325_bandwidth.cpp)
    target_compile_definitions(strix-hip-rot-lut325-bench PRIVATE __HIP_PLATFORM_AMD__=1)
    target_include_directories(strix-hip-rot-lut325-bench SYSTEM PRIVATE "${STRIX_HIP_INCLUDE_DIR}")
    target_link_libraries(strix-hip-rot-lut325-bench PRIVATE strix_hip_rot_lut)
    strix_target_warnings(strix-hip-rot-lut325-bench)
    if(BUILD_TESTING)
        add_executable(strix-hip-rot-lut325-tests tests/hip_rot_lut325_tests.hip)
        set_target_properties(strix-hip-rot-lut325-tests PROPERTIES
            HIP_STANDARD 20 HIP_STANDARD_REQUIRED ON HIP_ARCHITECTURES "${STRIX_HIP_ARCHS}")
        target_include_directories(strix-hip-rot-lut325-tests PRIVATE "${STRIX_HIP_INCLUDE_DIR}")
        target_link_libraries(strix-hip-rot-lut325-tests PRIVATE strix_hip_rot_lut)
        target_compile_options(strix-hip-rot-lut325-tests PRIVATE ${STRIX_HIP_WAVE32_FLAG} -fno-fast-math -ffp-contract=off)
        strix_target_warnings(strix-hip-rot-lut325-tests)
        add_test(NAME strix-hip-rot-lut325-tests COMMAND strix-hip-rot-lut325-tests)
        set_tests_properties(strix-hip-rot-lut325-tests PROPERTIES SKIP_RETURN_CODE 77 LABELS "gpu;hip")
        # Integer routed-expert walk (rot-lut325-h64-pair-a8g64-v1): device bits against the host statement, and with
        # --bench the no-model timing of one routed block at a serving shape.
        add_executable(strix-hip-rot-lut325-moe-tests tests/hip_rot_lut325_moe_tests.hip)
        set_target_properties(strix-hip-rot-lut325-moe-tests PROPERTIES
            HIP_STANDARD 20 HIP_STANDARD_REQUIRED ON HIP_ARCHITECTURES "${STRIX_HIP_ARCHS}")
        target_include_directories(strix-hip-rot-lut325-moe-tests PRIVATE "${STRIX_HIP_INCLUDE_DIR}")
        target_link_libraries(strix-hip-rot-lut325-moe-tests PRIVATE strix_hip_rot_lut)
        target_compile_options(strix-hip-rot-lut325-moe-tests PRIVATE ${STRIX_HIP_WAVE32_FLAG} -fno-fast-math -ffp-contract=off)
        strix_target_warnings(strix-hip-rot-lut325-moe-tests)
        add_test(NAME strix-hip-rot-lut325-moe-tests COMMAND strix-hip-rot-lut325-moe-tests)
        set_tests_properties(strix-hip-rot-lut325-moe-tests PROPERTIES SKIP_RETURN_CODE 77 LABELS "gpu;hip")
        # The same device cases on rot-lut275 (the shared walks with the 2.75-bit decode).
        add_executable(strix-hip-rot-lut275-tests tests/hip_rot_lut275_tests.hip)
        set_target_properties(strix-hip-rot-lut275-tests PROPERTIES
            HIP_STANDARD 20 HIP_STANDARD_REQUIRED ON HIP_ARCHITECTURES "${STRIX_HIP_ARCHS}")
        target_include_directories(strix-hip-rot-lut275-tests PRIVATE "${STRIX_HIP_INCLUDE_DIR}")
        target_link_libraries(strix-hip-rot-lut275-tests PRIVATE strix_hip_rot_lut)
        target_compile_options(strix-hip-rot-lut275-tests PRIVATE ${STRIX_HIP_WAVE32_FLAG} -fno-fast-math -ffp-contract=off)
        strix_target_warnings(strix-hip-rot-lut275-tests)
        add_test(NAME strix-hip-rot-lut275-tests COMMAND strix-hip-rot-lut275-tests)
        set_tests_properties(strix-hip-rot-lut275-tests PROPERTIES SKIP_RETURN_CODE 77 LABELS "gpu;hip")
        add_executable(strix-hip-rot-lut275-moe-tests tests/hip_rot_lut275_moe_tests.hip)
        set_target_properties(strix-hip-rot-lut275-moe-tests PROPERTIES
            HIP_STANDARD 20 HIP_STANDARD_REQUIRED ON HIP_ARCHITECTURES "${STRIX_HIP_ARCHS}")
        target_include_directories(strix-hip-rot-lut275-moe-tests PRIVATE "${STRIX_HIP_INCLUDE_DIR}")
        target_link_libraries(strix-hip-rot-lut275-moe-tests PRIVATE strix_hip_rot_lut)
        target_compile_options(strix-hip-rot-lut275-moe-tests PRIVATE ${STRIX_HIP_WAVE32_FLAG} -fno-fast-math -ffp-contract=off)
        strix_target_warnings(strix-hip-rot-lut275-moe-tests)
        add_test(NAME strix-hip-rot-lut275-moe-tests COMMAND strix-hip-rot-lut275-moe-tests)
        set_tests_properties(strix-hip-rot-lut275-moe-tests PROPERTIES SKIP_RETURN_CODE 77 LABELS "gpu;hip")
        # Schedule switches are cached on first use. Exercise each in a fresh process.
        foreach(bits IN ITEMS 275 325)
            set(moe_test strix-hip-rot-lut${bits}-moe-tests)
            foreach(mode IN ITEMS 1 auto split pipeline bm64)
                set(tile "${mode}")
                set(pipe 0)
                if(mode STREQUAL "pipeline")
                    set(tile 0)
                    set(pipe 1)
                endif()
                add_test(NAME ${moe_test}-${mode} COMMAND ${moe_test})
                set_tests_properties(${moe_test}-${mode} PROPERTIES SKIP_RETURN_CODE 77 LABELS "gpu;hip"
                    ENVIRONMENT "STRIX_ROT_LUT_WMMA_M16=${tile};STRIX_ROT_LUT_WMMA_PIPELINE=${pipe};STRIX_ROT_LUT_PREFILL_ROWS=1024")
            endforeach()
        endforeach()
        # The same device cases on rot-lut225 (the shared walks with single v_perm_b32 decode).
        add_executable(strix-hip-rot-lut225-tests tests/hip_rot_lut225_tests.hip)
        set_target_properties(strix-hip-rot-lut225-tests PROPERTIES
            HIP_STANDARD 20 HIP_STANDARD_REQUIRED ON HIP_ARCHITECTURES "${STRIX_HIP_ARCHS}")
        target_include_directories(strix-hip-rot-lut225-tests PRIVATE "${STRIX_HIP_INCLUDE_DIR}")
        target_link_libraries(strix-hip-rot-lut225-tests PRIVATE strix_hip_rot_lut)
        target_compile_options(strix-hip-rot-lut225-tests PRIVATE ${STRIX_HIP_WAVE32_FLAG} -fno-fast-math -ffp-contract=off)
        strix_target_warnings(strix-hip-rot-lut225-tests)
        add_test(NAME strix-hip-rot-lut225-tests COMMAND strix-hip-rot-lut225-tests)
        set_tests_properties(strix-hip-rot-lut225-tests PROPERTIES SKIP_RETURN_CODE 77 LABELS "gpu;hip")
        add_executable(strix-hip-rot-lut225-moe-tests tests/hip_rot_lut225_moe_tests.hip)
        set_target_properties(strix-hip-rot-lut225-moe-tests PROPERTIES
            HIP_STANDARD 20 HIP_STANDARD_REQUIRED ON HIP_ARCHITECTURES "${STRIX_HIP_ARCHS}")
        target_include_directories(strix-hip-rot-lut225-moe-tests PRIVATE "${STRIX_HIP_INCLUDE_DIR}")
        target_link_libraries(strix-hip-rot-lut225-moe-tests PRIVATE strix_hip_rot_lut)
        target_compile_options(strix-hip-rot-lut225-moe-tests PRIVATE ${STRIX_HIP_WAVE32_FLAG} -fno-fast-math -ffp-contract=off)
        strix_target_warnings(strix-hip-rot-lut225-moe-tests)
        add_test(NAME strix-hip-rot-lut225-moe-tests COMMAND strix-hip-rot-lut225-moe-tests)
        set_tests_properties(strix-hip-rot-lut225-moe-tests PROPERTIES SKIP_RETURN_CODE 77 LABELS "gpu;hip")
    endif()
    # Device qualification and timing of a rot-lut pack through that launcher (no model); --synthetic is its fixture.
    add_executable(strix-hip-rot-lut-pack-bench tools/bench/hip_rot_lut_pack_bench.hip)
    set_target_properties(strix-hip-rot-lut-pack-bench PROPERTIES
        HIP_STANDARD 20 HIP_STANDARD_REQUIRED ON HIP_ARCHITECTURES "${STRIX_HIP_ARCHS}")
    target_include_directories(strix-hip-rot-lut-pack-bench PRIVATE include src "${STRIX_HIP_INCLUDE_DIR}")
    target_compile_options(strix-hip-rot-lut-pack-bench PRIVATE -fno-fast-math -ffp-contract=off)
    target_link_libraries(strix-hip-rot-lut-pack-bench PRIVATE strix_hip_rot_lut)
    strix_target_warnings(strix-hip-rot-lut-pack-bench)
    if(BUILD_TESTING)
        add_test(NAME strix-hip-rot-lut-pack-bench-synthetic
                 COMMAND ${CMAKE_COMMAND} -DBENCH=$<TARGET_FILE:strix-hip-rot-lut-pack-bench>
                         -DDIR=${CMAKE_CURRENT_BINARY_DIR}/rot-lut-pack-synthetic
                         -P ${CMAKE_CURRENT_SOURCE_DIR}/cmake/RotLutPackSynthetic.cmake)
        set_tests_properties(strix-hip-rot-lut-pack-bench-synthetic PROPERTIES LABELS "hip;core" SKIP_REGULAR_EXPRESSION "SKIP no HIP device")
    endif()
    # No-model bench of the streamed W4A4 encoder (production-sized banks, distinct data per expert, interleaved
    # configurations, FNV-1a digests of codes and steps for A/B identity); the smoke test is a tiny bank.
    add_executable(strix-hip-w4a4-stream-codes-bench tools/bench/hip_w4a4_stream_codes_bench.hip)
    set_target_properties(strix-hip-w4a4-stream-codes-bench PROPERTIES
        HIP_STANDARD 20 HIP_STANDARD_REQUIRED ON HIP_ARCHITECTURES "${STRIX_HIP_ARCHS}")
    target_include_directories(strix-hip-w4a4-stream-codes-bench PRIVATE include src "${STRIX_HIP_INCLUDE_DIR}")
    target_compile_options(strix-hip-w4a4-stream-codes-bench PRIVATE -O3 ${STRIX_HIP_WAVE32_FLAG} -fno-fast-math -ffp-contract=off
        -fhip-fp32-correctly-rounded-divide-sqrt -fdenormal-fp-math=ieee)
    target_link_libraries(strix-hip-w4a4-stream-codes-bench PRIVATE strix_tiled_core)
    strix_target_warnings(strix-hip-w4a4-stream-codes-bench)
    if(BUILD_TESTING)
        add_test(NAME strix-hip-w4a4-stream-codes-bench-smoke
                 COMMAND strix-hip-w4a4-stream-codes-bench --experts 2 --hidden 512 --inter 256 --repeats 2)
        set_tests_properties(strix-hip-w4a4-stream-codes-bench-smoke PROPERTIES SKIP_RETURN_CODE 77 LABELS "hip;moe")
    endif()
    # No-model probe of the operand-class question for EXL3 prefill GEMMs: the production folded FP16 core against
    # an INT8 WMMA body of the same CTA (best case of the integer class), cycled production-sized matrices.
    add_executable(strix-hip-exl3-iu8-probe tools/bench/hip_exl3_iu8_probe.hip)
    set_target_properties(strix-hip-exl3-iu8-probe PROPERTIES
        HIP_STANDARD 20 HIP_STANDARD_REQUIRED ON HIP_ARCHITECTURES "${STRIX_HIP_ARCHS}")
    target_include_directories(strix-hip-exl3-iu8-probe PRIVATE include src "${STRIX_HIP_INCLUDE_DIR}")
    target_compile_options(strix-hip-exl3-iu8-probe PRIVATE -O3 ${STRIX_HIP_WAVE32_FLAG} -fno-fast-math -ffp-contract=off
        -fhip-fp32-correctly-rounded-divide-sqrt -fdenormal-fp-math=ieee)
    strix_target_warnings(strix-hip-exl3-iu8-probe)
    if(BUILD_TESTING)
        add_test(NAME strix-hip-exl3-iu8-probe-smoke
                 COMMAND strix-hip-exl3-iu8-probe --rows 128 --in 256 --out 256 --mats 1 --repeats 1)
        set_tests_properties(strix-hip-exl3-iu8-probe-smoke PROPERTIES SKIP_RETURN_CODE 77 LABELS "hip;moe")
    endif()

    add_executable(strix-inkling2-mini-hip apps/inkling2_mini_hip.hip)
    target_link_libraries(strix-inkling2-mini-hip PRIVATE strix_tiled_core strix_hip_runtime strix_inkling2_mini_checkpoint strix_core strix_serve strix_device_hip
        strix_spec_dflash strix_draft_runner strix_hip_token_sampling)  # a low-bit load binds its declared device
    strix_target_warnings(strix-inkling2-mini-hip)
    target_compile_options(strix-inkling2-mini-hip PRIVATE -O3 -mno-wavefrontsize64 -ffp-contract=off -fno-fast-math
        -fdenormal-fp-math=ieee -fhip-fp32-correctly-rounded-divide-sqrt)
    set_target_properties(strix-inkling2-mini-hip PROPERTIES HIP_STANDARD 20 HIP_STANDARD_REQUIRED ON HIP_ARCHITECTURES "${STRIX_HIP_ARCHS}")

    # Resident block drafter over a post-mix tap target (strix/spec/dflash/post_mix_drafter.hpp): the one HIP
    # instantiation of the shared drafter for a target that lends its tables in their checkpoint layout (Q8_0, Q5_1,
    # Q4_K, Q6_K, BF16, F16, F32 rows read in place). An entry point binds it through the host
    # interface and compiles no drafter kernel itself.
    add_library(strix_spec_dflash_post_mix_hip STATIC src/spec/dflash/post_mix_drafter.hip)
    target_include_directories(strix_spec_dflash_post_mix_hip PUBLIC include PRIVATE src "${STRIX_HIP_INCLUDE_DIR}")
    target_link_libraries(strix_spec_dflash_post_mix_hip PUBLIC strix_spec_dflash
        PRIVATE strix_tiled_core strix_hip_runtime strix_core strix_serve strix_device_hip strix_draft_runner
        strix_hip_token_sampling)
    strix_target_warnings(strix_spec_dflash_post_mix_hip)
    target_compile_options(strix_spec_dflash_post_mix_hip PRIVATE -O3 -mno-wavefrontsize64 -ffp-contract=off -fno-fast-math
        -fdenormal-fp-math=ieee -fhip-fp32-correctly-rounded-divide-sqrt)
    set_target_properties(strix_spec_dflash_post_mix_hip PROPERTIES
        HIP_STANDARD 20 HIP_STANDARD_REQUIRED ON HIP_ARCHITECTURES "${STRIX_HIP_ARCHS}")

    # Inkling 2 Mini pair route: prefill on two ranks (visit cut), state relay, decode on one (strix/pair/first_token.hpp).
    add_executable(strix-inkling2-mini-pair apps/inkling2_mini_pair_main.hip)
    target_link_libraries(strix-inkling2-mini-pair PRIVATE strix_tiled_core strix_hip_runtime strix_inkling2_mini_checkpoint strix_embed_splice_hip strix_core
        strix_serve strix_device_hip strix_device strix_dist)
    target_link_libraries(strix-inkling2-mini-pair PRIVATE strix_lockstep strix_spec_dflash strix_draft_runner strix_hip_token_sampling)
    target_include_directories(strix-inkling2-mini-pair PRIVATE src)
    strix_target_warnings(strix-inkling2-mini-pair)
    target_compile_options(strix-inkling2-mini-pair PRIVATE -O3 -mno-wavefrontsize64 -ffp-contract=off -fno-fast-math
        -fdenormal-fp-math=ieee -fhip-fp32-correctly-rounded-divide-sqrt)
    set_target_properties(strix-inkling2-mini-pair PROPERTIES HIP_STANDARD 20 HIP_STANDARD_REQUIRED ON HIP_ARCHITECTURES "${STRIX_HIP_ARCHS}")

    # ERNIE pair rank runner: native device forward on shared families (src/ernie/hip), seam over the pair link
    add_executable(strix-ernie-rank apps/ernie_rank_main.hip)
    target_link_libraries(strix-ernie-rank PRIVATE strix_tp_xport strix_ernie_engine strix_hc strix_tiled_core strix_dist strix_serve
        strix_hip_runtime)  # shared device argmax (core::ResidentGreedy) of the verify rows and the DSpark pick
    target_include_directories(strix-ernie-rank PRIVATE include src)
    strix_target_warnings(strix-ernie-rank)
    target_compile_options(strix-ernie-rank PRIVATE -O3 -mno-wavefrontsize64 -ffp-contract=off -fno-fast-math)
    set_target_properties(strix-ernie-rank PROPERTIES
        HIP_STANDARD 20 HIP_STANDARD_REQUIRED ON HIP_ARCHITECTURES "${STRIX_HIP_ARCHS}")
    # ERNIE serve device binding: the pair session protocol over the same HipRank as the native rank; linked into the
    # serve shell by cmake/StrixErnieServe.cmake
    add_library(strix_ernie_hip_session STATIC src/ernie/serve/hip_session.hip)
    target_link_libraries(strix_ernie_hip_session PUBLIC strix_tp_xport strix_ernie_engine strix_hc strix_tiled_core
        strix_dist strix_serve strix_hip_runtime)  # strix_tp_xport: the pair gather of --pair-layout tensor
    target_include_directories(strix_ernie_hip_session PUBLIC include src)
    strix_target_warnings(strix_ernie_hip_session)
    target_compile_options(strix_ernie_hip_session PRIVATE -O3 -mno-wavefrontsize64 -ffp-contract=off -fno-fast-math)
    set_target_properties(strix_ernie_hip_session PROPERTIES
        HIP_STANDARD 20 HIP_STANDARD_REQUIRED ON HIP_ARCHITECTURES "${STRIX_HIP_ARCHS}")

    if(BUILD_TESTING)
        add_executable(strix-hip-resident-q8-tile-tests tests/hip_resident_q8_tile_tests.hip)
        set_target_properties(strix-hip-resident-q8-tile-tests PROPERTIES
            HIP_STANDARD 20 HIP_STANDARD_REQUIRED ON HIP_ARCHITECTURES "${STRIX_HIP_ARCHS}")
        target_include_directories(strix-hip-resident-q8-tile-tests PRIVATE include src "${STRIX_HIP_INCLUDE_DIR}")
        target_compile_options(strix-hip-resident-q8-tile-tests PRIVATE
            -O3 ${STRIX_HIP_WAVE32_FLAG} -fno-fast-math -ffp-contract=off -fdenormal-fp-math=ieee)
        target_link_libraries(strix-hip-resident-q8-tile-tests PRIVATE strix-weight "${STRIX_HIP_RUNTIME_LIBRARY}")
        strix_target_warnings(strix-hip-resident-q8-tile-tests)
        add_test(NAME strix-hip-resident-q8-tile-tests COMMAND strix-hip-resident-q8-tile-tests)
        # No-model fixture of the resident dense rows storages (bf16 / q8_0 / q4_g64 / q6_g64): check + GB/s (GPU).
        add_executable(strix-hip-dense-lowbit-bench tests/hip_dense_lowbit_bench.hip)
        set_target_properties(strix-hip-dense-lowbit-bench PROPERTIES
            HIP_STANDARD 20 HIP_STANDARD_REQUIRED ON HIP_ARCHITECTURES "${STRIX_HIP_ARCHS}")
        target_include_directories(strix-hip-dense-lowbit-bench PRIVATE include src "${STRIX_HIP_INCLUDE_DIR}")
        target_compile_options(strix-hip-dense-lowbit-bench PRIVATE
            -O3 ${STRIX_HIP_WAVE32_FLAG} -fno-fast-math -ffp-contract=off -fdenormal-fp-math=ieee)
        target_link_libraries(strix-hip-dense-lowbit-bench PRIVATE strix-weight "${STRIX_HIP_RUNTIME_LIBRARY}")
        strix_target_warnings(strix-hip-dense-lowbit-bench)
        add_executable(strix-hip-iu4r-projection-pack-tests tests/hip_iu4r_projection_pack_tests.hip)
        set_target_properties(strix-hip-iu4r-projection-pack-tests PROPERTIES
            HIP_STANDARD 20 HIP_STANDARD_REQUIRED ON HIP_ARCHITECTURES "${STRIX_HIP_ARCHS}")
        target_include_directories(strix-hip-iu4r-projection-pack-tests PRIVATE include src "${STRIX_HIP_INCLUDE_DIR}")
        target_compile_options(strix-hip-iu4r-projection-pack-tests PRIVATE
            ${STRIX_HIP_WAVE32_FLAG} -fno-fast-math -ffp-contract=off -fdenormal-fp-math=ieee)
        target_link_libraries(strix-hip-iu4r-projection-pack-tests PRIVATE "${STRIX_HIP_RUNTIME_LIBRARY}")
        strix_target_warnings(strix-hip-iu4r-projection-pack-tests)
        # rot-lut4-g32-v1 / rot-lut6-g32-v1 device parity: byte-select rule, input packs, lane (M = 1..4) == tensor
        # (M = 5..64) == host bits, FP16 tile at 1 / 2 / 4 / 8 waves == its one-wave reference (GPU).
        add_executable(strix-hip-rot-lut-g32-parity-tests tests/hip_rot_lut_g32_parity_tests.hip)
        set_target_properties(strix-hip-rot-lut-g32-parity-tests PROPERTIES
            HIP_STANDARD 20 HIP_STANDARD_REQUIRED ON HIP_ARCHITECTURES "${STRIX_HIP_ARCHS}")
        target_include_directories(strix-hip-rot-lut-g32-parity-tests PRIVATE include src "${STRIX_HIP_INCLUDE_DIR}")
        target_compile_options(strix-hip-rot-lut-g32-parity-tests PRIVATE
            -O3 ${STRIX_HIP_WAVE32_FLAG} -fno-fast-math -ffp-contract=off -fdenormal-fp-math=ieee)
        target_link_libraries(strix-hip-rot-lut-g32-parity-tests PRIVATE "${STRIX_HIP_RUNTIME_LIBRARY}")
        strix_target_warnings(strix-hip-rot-lut-g32-parity-tests)
        # Device half of the model-family rot-lut binding (strix/hip_rot_lut_family.hpp): consumed classes only,
        # expert views, both calls bitwise equal to the shared launcher called directly (GPU).
        add_executable(strix-hip-rot-lut-family-tests tests/hip_rot_lut_family_tests.hip tests/rot_lut_family_fixture.cpp)
        set_target_properties(strix-hip-rot-lut-family-tests PROPERTIES
            HIP_STANDARD 20 HIP_STANDARD_REQUIRED ON HIP_ARCHITECTURES "${STRIX_HIP_ARCHS}")
        target_include_directories(strix-hip-rot-lut-family-tests PRIVATE include src tests "${STRIX_HIP_INCLUDE_DIR}")
        # The device options belong to the HIP unit; the pack coder of the fixture is host code without contraction.
        set_source_files_properties(tests/hip_rot_lut_family_tests.hip PROPERTIES COMPILE_OPTIONS
            "-O3;${STRIX_HIP_WAVE32_FLAG};-fno-fast-math;-ffp-contract=off;-fdenormal-fp-math=ieee")
        set_source_files_properties(tests/rot_lut_family_fixture.cpp PROPERTIES COMPILE_OPTIONS "-ffp-contract=off")
        target_link_libraries(strix-hip-rot-lut-family-tests PRIVATE strix_hip_rot_lut Threads::Threads)
        strix_target_warnings(strix-hip-rot-lut-family-tests)
        # Hybrid overlay head window (GPU): a TP rank's vocabulary rows only, bit for bit the whole-head load's window.
        add_executable(strix-hip-hybrid-rot-lut-window-tests tests/hip_hybrid_rot_lut_window_tests.hip tests/rot_lut_family_fixture.cpp)
        set_target_properties(strix-hip-hybrid-rot-lut-window-tests PROPERTIES
            HIP_STANDARD 20 HIP_STANDARD_REQUIRED ON HIP_ARCHITECTURES "${STRIX_HIP_ARCHS}")
        target_include_directories(strix-hip-hybrid-rot-lut-window-tests PRIVATE include src tests "${STRIX_HIP_INCLUDE_DIR}")
        set_source_files_properties(tests/hip_hybrid_rot_lut_window_tests.hip PROPERTIES COMPILE_OPTIONS
            "-O3;${STRIX_HIP_WAVE32_FLAG};-fno-fast-math;-ffp-contract=off;-fdenormal-fp-math=ieee")
        target_link_libraries(strix-hip-hybrid-rot-lut-window-tests PRIVATE strix_hip_rot_lut Threads::Threads)
        strix_target_warnings(strix-hip-hybrid-rot-lut-window-tests)
        # Lossless banded BF16 rows (bf16_band128) against plain BF16 through the same tight-row sweep: bits + GB/s (GPU).
        add_executable(strix-hip-bf16-band-rows-fixture tests/hip_bf16_band_rows_fixture.hip)
        set_target_properties(strix-hip-bf16-band-rows-fixture PROPERTIES
            HIP_STANDARD 20 HIP_STANDARD_REQUIRED ON HIP_ARCHITECTURES "${STRIX_HIP_ARCHS}")
        target_include_directories(strix-hip-bf16-band-rows-fixture PRIVATE include src "${STRIX_HIP_INCLUDE_DIR}")
        target_compile_options(strix-hip-bf16-band-rows-fixture PRIVATE
            -O3 ${STRIX_HIP_WAVE32_FLAG} -fno-fast-math -ffp-contract=off -fdenormal-fp-math=ieee)
        target_link_libraries(strix-hip-bf16-band-rows-fixture PRIVATE strix-weight "${STRIX_HIP_RUNTIME_LIBRARY}")
        strix_target_warnings(strix-hip-bf16-band-rows-fixture)
        # BK128 panel qualification on synthetic Q8_0 and A8 operands.
        add_executable(strix-hip-wmma-tiled-panel-tests tests/hip_wmma_tiled_panel_tests.hip)
        set_target_properties(strix-hip-wmma-tiled-panel-tests PROPERTIES
            HIP_STANDARD 20 HIP_STANDARD_REQUIRED ON HIP_ARCHITECTURES "${STRIX_HIP_ARCHS}")
        target_include_directories(strix-hip-wmma-tiled-panel-tests PRIVATE include src "${STRIX_HIP_INCLUDE_DIR}")
        target_compile_options(strix-hip-wmma-tiled-panel-tests PRIVATE
            ${STRIX_HIP_WAVE32_FLAG} -fno-fast-math -ffp-contract=off -fdenormal-fp-math=ieee)
        target_link_libraries(strix-hip-wmma-tiled-panel-tests PRIVATE "${STRIX_HIP_RUNTIME_LIBRARY}")
        strix_target_warnings(strix-hip-wmma-tiled-panel-tests)
        # kRows2 (two row tiles per wave) of the Q8_0 x A8 dense core: bitwise equal to the one-row-tile form (device).
        add_executable(strix-hip-q8a8-rows2-tests tests/hip_q8a8_rows2_tests.hip)
        set_target_properties(strix-hip-q8a8-rows2-tests PROPERTIES
            HIP_STANDARD 20 HIP_STANDARD_REQUIRED ON HIP_ARCHITECTURES "${STRIX_HIP_ARCHS}")
        target_include_directories(strix-hip-q8a8-rows2-tests PRIVATE include src "${STRIX_HIP_INCLUDE_DIR}")
        target_compile_options(strix-hip-q8a8-rows2-tests PRIVATE
            ${STRIX_HIP_WAVE32_FLAG} -fno-fast-math -ffp-contract=off -fdenormal-fp-math=ieee)
        target_link_libraries(strix-hip-q8a8-rows2-tests PRIVATE "${STRIX_HIP_RUNTIME_LIBRARY}")
        strix_target_warnings(strix-hip-q8a8-rows2-tests)
        # No-model fixture of candidate block layouts on the dense kernels (sweep / small-M / tile traits, A8 probe): GPU.
        add_executable(strix-hip-strixpack-bench tests/hip_strixpack_bench.hip)
        set_target_properties(strix-hip-strixpack-bench PROPERTIES
            HIP_STANDARD 20 HIP_STANDARD_REQUIRED ON HIP_ARCHITECTURES "${STRIX_HIP_ARCHS}")
        target_include_directories(strix-hip-strixpack-bench PRIVATE include src "${STRIX_HIP_INCLUDE_DIR}")
        target_compile_options(strix-hip-strixpack-bench PRIVATE
            -O3 ${STRIX_HIP_WAVE32_FLAG} -fno-fast-math -ffp-contract=off -fdenormal-fp-math=ieee)
        target_link_libraries(strix-hip-strixpack-bench PRIVATE strix-weight "${STRIX_HIP_RUNTIME_LIBRARY}")
        strix_target_warnings(strix-hip-strixpack-bench)
        # strix.sp4t resident rows (small-M SP4 operand): host-reference check, row-count bits, --bench vs q4_g64 (GPU).
        add_executable(strix-hip-sp4-rows-tests tests/hip_sp4_rows_tests.hip)
        set_target_properties(strix-hip-sp4-rows-tests PROPERTIES
            HIP_STANDARD 20 HIP_STANDARD_REQUIRED ON HIP_ARCHITECTURES "${STRIX_HIP_ARCHS}")
        target_include_directories(strix-hip-sp4-rows-tests PRIVATE include src "${STRIX_HIP_INCLUDE_DIR}")
        target_compile_options(strix-hip-sp4-rows-tests PRIVATE
            -O3 ${STRIX_HIP_WAVE32_FLAG} -fno-fast-math -ffp-contract=off -fdenormal-fp-math=ieee)
        target_link_libraries(strix-hip-sp4-rows-tests PRIVATE strix-weight "${STRIX_HIP_RUNTIME_LIBRARY}")
        strix_target_warnings(strix-hip-sp4-rows-tests)
        add_test(NAME strix-hip-sp4-rows-tests COMMAND strix-hip-sp4-rows-tests)
        # SP4 output projection with its store tail (refill policy, round + conv/add + readout/RMS epilogue) == the
        # separate launches, bitwise; the Inkling 2 Mini HIP engine's floating-point options.
        add_executable(strix-hip-sp4-row-tail-test tests/core/sp4_row_tail_hip.hip)
        set_target_properties(strix-hip-sp4-row-tail-test PROPERTIES
            HIP_STANDARD 20 HIP_STANDARD_REQUIRED ON HIP_ARCHITECTURES "${STRIX_HIP_ARCHS}")
        target_include_directories(strix-hip-sp4-row-tail-test PRIVATE include src "${STRIX_HIP_INCLUDE_DIR}")
        target_compile_options(strix-hip-sp4-row-tail-test PRIVATE -O3 ${STRIX_HIP_WAVE32_FLAG} -ffp-contract=off
            -fno-fast-math -fdenormal-fp-math=ieee -fhip-fp32-correctly-rounded-divide-sqrt)
        target_link_libraries(strix-hip-sp4-row-tail-test PRIVATE strix-weight strix_tiled_core
            "${STRIX_HIP_RUNTIME_LIBRARY}")
        strix_target_warnings(strix-hip-sp4-row-tail-test)
        add_test(NAME strix-hip-sp4-row-tail-test COMMAND strix-hip-sp4-row-tail-test)
        # F9 recur: the rows launch against single-row step launches (padded strides, distinct gate rows); GPU run lanes only.
        add_executable(strix-hip-recur-gated-delta-rows-tests tests/recur_gated_delta_rows_hip_tests.hip)
        set_target_properties(strix-hip-recur-gated-delta-rows-tests PROPERTIES
            HIP_STANDARD 20 HIP_STANDARD_REQUIRED ON HIP_ARCHITECTURES "${STRIX_HIP_ARCHS}")
        target_include_directories(strix-hip-recur-gated-delta-rows-tests PRIVATE include src "${STRIX_HIP_INCLUDE_DIR}")
        target_compile_options(strix-hip-recur-gated-delta-rows-tests PRIVATE
            -O3 ${STRIX_HIP_WAVE32_FLAG} -fno-fast-math -ffp-contract=off -fdenormal-fp-math=ieee)
        target_link_libraries(strix-hip-recur-gated-delta-rows-tests PRIVATE "${STRIX_HIP_RUNTIME_LIBRARY}")
        strix_target_warnings(strix-hip-recur-gated-delta-rows-tests)
        add_test(NAME strix-hip-recur-gated-delta-rows-tests COMMAND strix-hip-recur-gated-delta-rows-tests)
        # F9 recur window form: consecutive deferred windows (alternating saved slots, cohort segments) against the serial form; GPU run lanes only.
        add_executable(strix-hip-recur-gdn-row-span-tests tests/recur_gdn_row_span_hip_tests.hip)
        set_target_properties(strix-hip-recur-gdn-row-span-tests PROPERTIES
            HIP_STANDARD 20 HIP_STANDARD_REQUIRED ON HIP_ARCHITECTURES "${STRIX_HIP_ARCHS}")
        target_include_directories(strix-hip-recur-gdn-row-span-tests PRIVATE include src "${STRIX_HIP_INCLUDE_DIR}")
        target_compile_options(strix-hip-recur-gdn-row-span-tests PRIVATE
            -O3 ${STRIX_HIP_WAVE32_FLAG} -fno-fast-math -ffp-contract=off -fdenormal-fp-math=ieee)
        target_link_libraries(strix-hip-recur-gdn-row-span-tests PRIVATE "${STRIX_HIP_RUNTIME_LIBRARY}")
        strix_target_warnings(strix-hip-recur-gdn-row-span-tests)
        add_test(NAME strix-hip-recur-gdn-row-span-tests COMMAND strix-hip-recur-gdn-row-span-tests)
        # Shared Radix3 select device entry point (src/attn_core/select_radix3.hpp) vs the host rule, eager + graph forms,
        # blocks <= k and k == 0 boundaries with guarded outputs. Needs a gfx1151 device (exit 77 = no device).
        add_executable(strix-hip-select-radix3-tests tests/hip_select_radix3_tests.hip)
        set_target_properties(strix-hip-select-radix3-tests PROPERTIES
            HIP_STANDARD 20 HIP_STANDARD_REQUIRED ON HIP_ARCHITECTURES "${STRIX_HIP_ARCHS}")
        target_include_directories(strix-hip-select-radix3-tests PRIVATE include src "${STRIX_HIP_INCLUDE_DIR}")
        target_compile_options(strix-hip-select-radix3-tests PRIVATE
            -O3 ${STRIX_HIP_WAVE32_FLAG} -fno-fast-math -ffp-contract=off -fdenormal-fp-math=ieee)
        target_link_libraries(strix-hip-select-radix3-tests PRIVATE "${STRIX_HIP_RUNTIME_LIBRARY}")
        strix_target_warnings(strix-hip-select-radix3-tests)
        add_test(NAME strix-hip-select-radix3-tests COMMAND strix-hip-select-radix3-tests)
        set_tests_properties(strix-hip-select-radix3-tests PROPERTIES SKIP_RETURN_CODE 77 LABELS "gpu;attn;exactness")
        # Device fixtures of the block-tiled paged KV kernels (src/attn_core/paged_kv_block_tiled.hpp), of the hybrid
        # sink + recent page policy kernels (src/attn_core/paged_kv_hybrid.hpp) and of the paged trigram lookup kernels
        # (src/spec/lookup/device_paged_lookup_hip.hpp) against their host references, byte for byte. Off until their first device build is recorded (-DSTRIX_BUILD_PAGED_KV_LOOKUP_FIXTURES=ON); exit 77 = no device.
        option(STRIX_BUILD_PAGED_KV_LOOKUP_FIXTURES "Build the paged KV / paged lookup HIP device fixtures" OFF)
        if(STRIX_BUILD_PAGED_KV_LOOKUP_FIXTURES)
            # hip-paged-engine-binding: the engine binding scenario (tests/attn_core/paged_engine_binding_scenario.hpp)
            # with every piece of page work and every lookup round repeated on the device.
            # hip-mtp-paged-lookup: the HIP device of the shared draft owner (src/spec/mtp/hip/hip_mtp_paged_lookup.hip)
            # with the oracle on: every device proposal of one-lane and eight-lane rounds against the host statement.
            foreach(fixture hip-paged-kv-block-tiled hip-paged-kv-hybrid hip-device-paged-lookup hip-paged-engine-binding
                    hip-mtp-paged-lookup)
                string(REPLACE "-" "_" fixture_source "${fixture}")
                add_executable(strix-${fixture}-tests tests/${fixture_source}_tests.hip)
                if(fixture STREQUAL "hip-mtp-paged-lookup")
                    target_sources(strix-${fixture}-tests PRIVATE src/spec/mtp/hip/hip_mtp_paged_lookup.hip)
                endif()
                set_target_properties(strix-${fixture}-tests PROPERTIES
                    HIP_STANDARD 20 HIP_STANDARD_REQUIRED ON HIP_ARCHITECTURES "${STRIX_HIP_ARCHS}")
                target_include_directories(strix-${fixture}-tests PRIVATE include src tests "${STRIX_HIP_INCLUDE_DIR}")
                target_compile_options(strix-${fixture}-tests PRIVATE
                    -O3 ${STRIX_HIP_WAVE32_FLAG} -fno-fast-math -ffp-contract=off -fdenormal-fp-math=ieee)
                target_link_libraries(strix-${fixture}-tests PRIVATE "${STRIX_HIP_RUNTIME_LIBRARY}")
                strix_target_warnings(strix-${fixture}-tests)
                add_test(NAME strix-${fixture}-tests COMMAND strix-${fixture}-tests)
                set_tests_properties(strix-${fixture}-tests PROPERTIES SKIP_RETURN_CODE 77 LABELS "gpu;exactness")
            endforeach()
        endif()
        # Shared EXACT chunk-partial combine device entry point (src/attn_core/chunk_exact_combine.hpp) vs the host rule, output
        # bits, plus the empty-row canary. Needs a gfx1151 device (exit 77 = no device).
        add_executable(strix-hip-chunk-exact-combine-tests tests/hip_chunk_exact_combine_tests.hip)
        set_target_properties(strix-hip-chunk-exact-combine-tests PROPERTIES
            HIP_STANDARD 20 HIP_STANDARD_REQUIRED ON HIP_ARCHITECTURES "${STRIX_HIP_ARCHS}")
        target_include_directories(strix-hip-chunk-exact-combine-tests PRIVATE include src "${STRIX_HIP_INCLUDE_DIR}")
        target_compile_options(strix-hip-chunk-exact-combine-tests PRIVATE
            -O3 ${STRIX_HIP_WAVE32_FLAG} -fno-fast-math -ffp-contract=off -fdenormal-fp-math=ieee -fhip-fp32-correctly-rounded-divide-sqrt)
        target_link_libraries(strix-hip-chunk-exact-combine-tests PRIVATE "${STRIX_HIP_RUNTIME_LIBRARY}")
        strix_target_warnings(strix-hip-chunk-exact-combine-tests)
        add_test(NAME strix-hip-chunk-exact-combine-tests COMMAND strix-hip-chunk-exact-combine-tests)
        set_tests_properties(strix-hip-chunk-exact-combine-tests PROPERTIES SKIP_RETURN_CODE 77 LABELS "gpu;attn;exactness")

        # The verify fixture requires a separately supplied model checkpoint.
        add_executable(strix-hip-inkling2-mini-verify-rows-test tests/inkling2/mini_verify_rows_hip.hip)
        target_link_libraries(strix-hip-inkling2-mini-verify-rows-test PRIVATE
            strix_tiled_core strix_hip_runtime strix_inkling2_mini_checkpoint strix_core)
        strix_target_warnings(strix-hip-inkling2-mini-verify-rows-test)
        target_compile_options(strix-hip-inkling2-mini-verify-rows-test PRIVATE
            -O3 -mno-wavefrontsize64 -ffp-contract=off -fno-fast-math
            -fdenormal-fp-math=ieee -fhip-fp32-correctly-rounded-divide-sqrt)
        set_target_properties(strix-hip-inkling2-mini-verify-rows-test PROPERTIES
            HIP_STANDARD 20 HIP_STANDARD_REQUIRED ON HIP_ARCHITECTURES "${STRIX_HIP_ARCHS}")
        # Serving cohort lanes vs each lane alone (bitwise logits, K/V rows, histories); needs the model checkpoint.
        add_executable(strix-hip-inkling2-mini-cohort-lanes-test tests/inkling2/mini_cohort_lanes_hip.hip)
        # strix_serve: the serving adapter the fixture drives (serve::FixedKvCohort over serve::CohortBackend).
        target_link_libraries(strix-hip-inkling2-mini-cohort-lanes-test PRIVATE
            strix_tiled_core strix_hip_runtime strix_inkling2_mini_checkpoint strix_embed_splice_hip strix_serve strix_core)
        strix_target_warnings(strix-hip-inkling2-mini-cohort-lanes-test)
        target_compile_options(strix-hip-inkling2-mini-cohort-lanes-test PRIVATE
            -O3 -mno-wavefrontsize64 -ffp-contract=off -fno-fast-math
            -fdenormal-fp-math=ieee -fhip-fp32-correctly-rounded-divide-sqrt)
        set_target_properties(strix-hip-inkling2-mini-cohort-lanes-test PROPERTIES
            HIP_STANDARD 20 HIP_STANDARD_REQUIRED ON HIP_ARCHITECTURES "${STRIX_HIP_ARCHS}")
        # Grouped prompt prefill (serve::FixedKvCohort::prefill_group) vs each member's solo prefill, bitwise; needs the model checkpoint.
        add_executable(strix-hip-inkling2-mini-prompt-group-test tests/inkling2/mini_prompt_group_hip.hip)
        target_link_libraries(strix-hip-inkling2-mini-prompt-group-test PRIVATE
            strix_tiled_core strix_hip_runtime strix_inkling2_mini_checkpoint strix_embed_splice_hip strix_serve strix_core strix_spec_dflash strix_draft_runner)
        strix_target_warnings(strix-hip-inkling2-mini-prompt-group-test)
        target_compile_options(strix-hip-inkling2-mini-prompt-group-test PRIVATE
            -O3 -mno-wavefrontsize64 -ffp-contract=off -fno-fast-math
            -fdenormal-fp-math=ieee -fhip-fp32-correctly-rounded-divide-sqrt)
        set_target_properties(strix-hip-inkling2-mini-prompt-group-test PROPERTIES
            HIP_STANDARD 20 HIP_STANDARD_REQUIRED ON HIP_ARCHITECTURES "${STRIX_HIP_ARCHS}")
        # Sampled serving lanes read the scores of their own (screened) step; also needs the model checkpoint.
        add_executable(strix-hip-inkling2-mini-screened-scores-test tests/inkling2/mini_screened_scores_hip.hip)
        target_link_libraries(strix-hip-inkling2-mini-screened-scores-test PRIVATE
            strix_tiled_core strix_hip_runtime strix_inkling2_mini_checkpoint strix_core)
        strix_target_warnings(strix-hip-inkling2-mini-screened-scores-test)
        target_compile_options(strix-hip-inkling2-mini-screened-scores-test PRIVATE
            -O3 -mno-wavefrontsize64 -ffp-contract=off -fno-fast-math
            -fdenormal-fp-math=ieee -fhip-fp32-correctly-rounded-divide-sqrt)
        set_target_properties(strix-hip-inkling2-mini-screened-scores-test PROPERTIES
            HIP_STANDARD 20 HIP_STANDARD_REQUIRED ON HIP_ARCHITECTURES "${STRIX_HIP_ARCHS}")
        add_executable(strix-hip-moe-route-wave-grid-tests tests/hip_moe_route_wave_grid_tests.hip)
        target_link_libraries(strix-hip-moe-route-wave-grid-tests PRIVATE strix_tiled_core)
        strix_target_warnings(strix-hip-moe-route-wave-grid-tests)
        target_compile_options(strix-hip-moe-route-wave-grid-tests PRIVATE -O3 -mno-wavefrontsize64
            -ffp-contract=off -fno-fast-math -fdenormal-fp-math=ieee -fhip-fp32-correctly-rounded-divide-sqrt)
        set_target_properties(strix-hip-moe-route-wave-grid-tests PROPERTIES
            HIP_STANDARD 20 HIP_STANDARD_REQUIRED ON HIP_ARCHITECTURES "${STRIX_HIP_ARCHS}")
        add_test(NAME strix-hip-moe-route-wave-grid-tests COMMAND strix-hip-moe-route-wave-grid-tests)
        set_tests_properties(strix-hip-moe-route-wave-grid-tests PROPERTIES LABELS "hip;moe")
        add_executable(strix-hip-inkling2-mini-attention-prepare-test tests/inkling2/mini_attention_prepare_hip.hip)
        add_executable(strix-hip-inkling2-mini-attention-projected-bias-test tests/inkling2/mini_attention_projected_bias_hip.hip)
        add_executable(strix-hip-inkling2-mini-prepared-round-fold-test tests/inkling2/mini_prepared_round_fold_hip.hip)
        add_executable(strix-hip-inkling2-mini-prepared-glue-test tests/inkling2/mini_prepared_glue_hip.hip)
        add_executable(strix-hip-inkling2-mini-dense-test tests/inkling2/mini_dense_hip.hip)
        add_executable(strix-hip-inkling2-mini-gemv-test tests/inkling2/mini_gemv_hip.hip)
        add_executable(strix-hip-inkling2-mini-residual-test tests/inkling2/mini_residual_device.hip)
        add_executable(strix-hip-inkling2-mini-attention-test tests/inkling2/mini_attention_policy_hip.hip)
        # No-model fixture of the FAST small-M form of the grouped microscaled tile: checks + ms / GB/s vs R1, the tile and
        # the full route (GPU).
        add_executable(strix-hip-grouped-small-microscaled-bench tests/moe_core/grouped_small_microscaled_hip.hip)
        set_target_properties(strix-hip-grouped-small-microscaled-bench PROPERTIES
            HIP_STANDARD 20 HIP_STANDARD_REQUIRED ON HIP_ARCHITECTURES "${STRIX_HIP_ARCHS}")
        target_include_directories(strix-hip-grouped-small-microscaled-bench PRIVATE include src "${STRIX_HIP_INCLUDE_DIR}")
        target_compile_options(strix-hip-grouped-small-microscaled-bench PRIVATE
            -O3 ${STRIX_HIP_WAVE32_FLAG} -fno-fast-math -ffp-contract=off -fdenormal-fp-math=ieee)
        target_link_libraries(strix-hip-grouped-small-microscaled-bench PRIVATE strix_core strix-weight "${STRIX_HIP_RUNTIME_LIBRARY}")
        strix_target_warnings(strix-hip-grouped-small-microscaled-bench)
        # GPU check of the form (no timings): finite outputs, tile rows 1..64 per position, full route batch invariance.
        add_test(NAME strix-hip-grouped-small-microscaled-check COMMAND strix-hip-grouped-small-microscaled-bench --check-only)
        set_tests_properties(strix-hip-grouped-small-microscaled-check PROPERTIES LABELS "gpu;moe;fast")
        add_executable(strix-hip-inkling2-mini-attention-keysplit-test tests/inkling2/mini_attention_keysplit_hip.hip)

        add_executable(strix-hip-long-context-attention-bench tests/attn_core/long_context_attention_hip.hip)
        target_link_libraries(strix-hip-long-context-attention-bench PRIVATE strix_tiled_core)
        strix_target_warnings(strix-hip-long-context-attention-bench)
        target_compile_options(strix-hip-long-context-attention-bench PRIVATE -O3 -mno-wavefrontsize64
            -ffp-contract=off -fno-fast-math -fdenormal-fp-math=ieee -fhip-fp32-correctly-rounded-divide-sqrt)
        set_target_properties(strix-hip-long-context-attention-bench PROPERTIES
            HIP_STANDARD 20 HIP_STANDARD_REQUIRED ON HIP_ARCHITECTURES "${STRIX_HIP_ARCHS}")
        add_executable(strix-hip-inkling2-mini-short-conv-test tests/inkling2/mini_short_conv_hip.hip)
        add_executable(strix-hip-inkling2-mini-grouped-test tests/inkling2/mini_grouped_microscaled_hip.hip)
        add_executable(strix-hip-inkling2-mini-grouped-rows-test tests/inkling2/mini_grouped_rows_hip.hip)
        add_executable(strix-hip-inkling2-mini-expert-activation-test tests/inkling2/mini_expert_activation_hip.hip)
        add_executable(strix-hip-inkling2-mini-moe-test tests/inkling2/mini_moe_hip.hip)
        add_executable(strix-hip-inkling2-mini-dspark-test tests/inkling2/mini_dspark_device.hip)
        target_link_libraries(strix-hip-inkling2-mini-dspark-test PRIVATE
            strix_hip_runtime strix_inkling2_mini_checkpoint strix_core strix_serve)
        add_executable(strix-hip-inkling2-mini-nvfp4-table-test tests/inkling2/mini_nvfp4_table_test.hip)
        add_executable(strix-hip-short-bf16-projection-test tests/core/short_bf16_projection_hip.hip)
        add_executable(strix-hip-dense-flash-projected-bias-test tests/attn_core/dense_flash_projected_bias_hip.hip)
        add_executable(strix-hip-bf16-controller-rows-test tests/core/bf16_controller_rows_hip.hip)
        add_executable(strix-hip-controller-image-test tests/core/controller_image_hip.hip)
        add_executable(strix-hip-projection-image-packed-test tests/core/projection_image_packed_hip.hip)
        add_executable(strix-hip-controller-rms-test tests/core/controller_rms_hip.hip)
        add_executable(strix-hip-controller-block-test tests/core/controller_block_hip.hip)
        add_executable(strix-hip-mix-serial-registers-test tests/core/mix_serial_registers_hip.hip)
        add_executable(strix-hip-rms-wave-rows-test tests/core/rms_wave_rows_hip.hip)
        add_executable(strix-hip-dense-linear-tight-rows-test tests/core/dense_linear_tight_rows_hip.hip)
        add_executable(strix-hip-screened-head-test tests/core/screened_head_hip.hip)
        add_executable(strix-hip-round-fold-test tests/core/round_fold_hip.hip)
        add_executable(strix-hip-round-store-incumbent-test tests/core/round_store_incumbent_hip.hip)
        add_executable(strix-hip-combine-image-test tests/moe_core/combine_image_hip.hip)
        foreach(target strix-hip-inkling2-mini-attention-prepare-test strix-hip-inkling2-mini-attention-projected-bias-test
                       strix-hip-inkling2-mini-prepared-round-fold-test strix-hip-inkling2-mini-prepared-glue-test
                       strix-hip-inkling2-mini-dense-test strix-hip-inkling2-mini-residual-test
                       strix-hip-inkling2-mini-gemv-test
                       strix-hip-inkling2-mini-attention-test strix-hip-inkling2-mini-short-conv-test
                       strix-hip-inkling2-mini-attention-keysplit-test
                       strix-hip-inkling2-mini-grouped-test strix-hip-inkling2-mini-grouped-rows-test
                       strix-hip-inkling2-mini-expert-activation-test strix-hip-inkling2-mini-moe-test
                       strix-hip-inkling2-mini-dspark-test
                       strix-hip-inkling2-mini-nvfp4-table-test strix-hip-short-bf16-projection-test strix-hip-bf16-controller-rows-test
                       strix-hip-controller-image-test
                       strix-hip-projection-image-packed-test
                       strix-hip-controller-rms-test
                       strix-hip-controller-block-test
                       strix-hip-mix-serial-registers-test
                       strix-hip-rms-wave-rows-test
                       strix-hip-dense-linear-tight-rows-test strix-hip-dense-flash-projected-bias-test
                       strix-hip-screened-head-test strix-hip-round-fold-test strix-hip-combine-image-test
                       strix-hip-round-store-incumbent-test)
            target_link_libraries(${target} PRIVATE strix_tiled_core)
            strix_target_warnings(${target})
            target_compile_options(${target} PRIVATE -O3 -mno-wavefrontsize64 -ffp-contract=off -fno-fast-math)
            set_target_properties(${target} PROPERTIES
                HIP_STANDARD 20 HIP_STANDARD_REQUIRED ON HIP_ARCHITECTURES "${STRIX_HIP_ARCHS}")
            add_test(NAME ${target} COMMAND ${target})
            set_tests_properties(${target} PROPERTIES LABELS "hip;inkling2")
        endforeach()
        # ERNIE device-vs-host identity fixtures on real checkpoint tensors (needs a rank copy, so not a ctest)
        add_executable(strix-hip-ernie-device-fixture tests/ernie/device_fixture_hip.hip)
        target_link_libraries(strix-hip-ernie-device-fixture PRIVATE strix_ernie_engine strix_hc strix_tiled_core)
        target_include_directories(strix-hip-ernie-device-fixture PRIVATE include src)
        strix_target_warnings(strix-hip-ernie-device-fixture)
        target_compile_options(strix-hip-ernie-device-fixture PRIVATE -O3 -mno-wavefrontsize64 -ffp-contract=off -fno-fast-math)
        set_target_properties(strix-hip-ernie-device-fixture PROPERTIES
            HIP_STANDARD 20 HIP_STANDARD_REQUIRED ON HIP_ARCHITECTURES "${STRIX_HIP_ARCHS}")
        add_executable(strix-hip-ernie-attention-fixture tests/ernie/attention_fixture_hip.hip)
        target_link_libraries(strix-hip-ernie-attention-fixture PRIVATE strix_ernie_engine strix_hc strix_tiled_core)
        target_include_directories(strix-hip-ernie-attention-fixture PRIVATE include src)
        strix_target_warnings(strix-hip-ernie-attention-fixture)
        target_compile_options(strix-hip-ernie-attention-fixture PRIVATE -O3 -mno-wavefrontsize64 -ffp-contract=off -fno-fast-math)
        set_target_properties(strix-hip-ernie-attention-fixture PROPERTIES
            HIP_STANDARD 20 HIP_STANDARD_REQUIRED ON HIP_ARCHITECTURES "${STRIX_HIP_ARCHS}")
        add_executable(strix-hip-ernie-ffn-fixture tests/ernie/ffn_fixture_hip.hip)
        target_link_libraries(strix-hip-ernie-ffn-fixture PRIVATE strix_ernie_engine strix_hc strix_tiled_core)
        target_include_directories(strix-hip-ernie-ffn-fixture PRIVATE include src)
        strix_target_warnings(strix-hip-ernie-ffn-fixture)
        target_compile_options(strix-hip-ernie-ffn-fixture PRIVATE -O3 -mno-wavefrontsize64 -ffp-contract=off -fno-fast-math)
        set_target_properties(strix-hip-ernie-ffn-fixture PROPERTIES
            HIP_STANDARD 20 HIP_STANDARD_REQUIRED ON HIP_ARCHITECTURES "${STRIX_HIP_ARCHS}")
        # resident picker over a reply the screened head produced (enqueue_produced)
        target_link_libraries(strix-hip-screened-head-test PRIVATE strix_hip_runtime)
        # lanes form of the screened head: several activation rows against one head (verify rows, cohort lanes)
        add_executable(strix-hip-tiered-head-test tests/core/tiered_head_hip.hip)
        target_link_libraries(strix-hip-tiered-head-test PRIVATE strix_hip_tiered_head)
        strix_target_warnings(strix-hip-tiered-head-test)
        target_compile_options(strix-hip-tiered-head-test PRIVATE -O3 ${STRIX_HIP_WAVE32_FLAG}
            -fno-fast-math -ffp-contract=off -fdenormal-fp-math=ieee)
        set_target_properties(strix-hip-tiered-head-test PROPERTIES HIP_STANDARD 20 HIP_STANDARD_REQUIRED ON
            HIP_ARCHITECTURES "${STRIX_HIP_ARCHS}")
        add_test(NAME strix-hip-tiered-head-test COMMAND strix-hip-tiered-head-test)
        set_tests_properties(strix-hip-tiered-head-test PROPERTIES LABELS "hip;core;exactness" TIMEOUT 600)

        add_executable(strix-hip-screened-head-lanes-test tests/core/screened_head_lanes_hip.hip)
        target_link_libraries(strix-hip-screened-head-lanes-test PRIVATE strix_tiled_core strix_hip_runtime)
        strix_target_warnings(strix-hip-screened-head-lanes-test)
        target_compile_options(strix-hip-screened-head-lanes-test PRIVATE -O3 -mno-wavefrontsize64 -ffp-contract=off
            -fno-fast-math)
        set_target_properties(strix-hip-screened-head-lanes-test PROPERTIES
            HIP_STANDARD 20 HIP_STANDARD_REQUIRED ON HIP_ARCHITECTURES "${STRIX_HIP_ARCHS}")
        add_test(NAME strix-hip-screened-head-lanes-test COMMAND strix-hip-screened-head-lanes-test)
        set_tests_properties(strix-hip-screened-head-lanes-test PROPERTIES LABELS "hip;core")
        # rescore trait of the screened head: exact rows for the largest approximate scores (--bench: no-model timing)
        add_executable(strix-hip-screened-head-rescore-test tests/core/screened_head_rescore_hip.hip)
        target_link_libraries(strix-hip-screened-head-rescore-test PRIVATE strix_tiled_core)
        strix_target_warnings(strix-hip-screened-head-rescore-test)
        target_compile_options(strix-hip-screened-head-rescore-test PRIVATE -O3 -mno-wavefrontsize64 -ffp-contract=off
            -fno-fast-math)
        set_target_properties(strix-hip-screened-head-rescore-test PROPERTIES
            HIP_STANDARD 20 HIP_STANDARD_REQUIRED ON HIP_ARCHITECTURES "${STRIX_HIP_ARCHS}")
        add_test(NAME strix-hip-screened-head-rescore-test COMMAND strix-hip-screened-head-rescore-test)
        set_tests_properties(strix-hip-screened-head-rescore-test PROPERTIES LABELS "hip;core")
        target_compile_options(strix-hip-inkling2-mini-short-conv-test PRIVATE -fdenormal-fp-math=ieee)
        target_compile_options(strix-hip-inkling2-mini-nvfp4-table-test PRIVATE -fdenormal-fp-math=ieee)
        target_compile_options(strix-hip-short-bf16-projection-test PRIVATE -fdenormal-fp-math=ieee)
        target_compile_options(strix-hip-dense-flash-projected-bias-test PRIVATE -fdenormal-fp-math=ieee
            -fhip-fp32-correctly-rounded-divide-sqrt)
        target_compile_options(strix-hip-dense-linear-tight-rows-test PRIVATE -fdenormal-fp-math=ieee)
        # Grouped row-image expert GEMM (MXFP4 sweep images on the packed tile, FAST): FP64 / sweep identity; --timing.
        add_executable(strix-hip-grouped-row-image-test tests/moe_core/grouped_row_image_hip.hip)
        target_link_libraries(strix-hip-grouped-row-image-test PRIVATE strix_tiled_core)
        target_include_directories(strix-hip-grouped-row-image-test PRIVATE include src)
        strix_target_warnings(strix-hip-grouped-row-image-test)
        target_compile_options(strix-hip-grouped-row-image-test PRIVATE -O3 -mno-wavefrontsize64 -ffp-contract=off -fno-fast-math)
        set_target_properties(strix-hip-grouped-row-image-test PROPERTIES
            HIP_STANDARD 20 HIP_STANDARD_REQUIRED ON HIP_ARCHITECTURES "${STRIX_HIP_ARCHS}")
        # Integer W4A4 g64 grouped expert body (FAST / TURBO class): every output bit vs the CPU integer reference, both
        # activation variants and tile plans; --timing = kernel-only rate. Skip = 77 without integer 4-bit WMMA.
        add_executable(strix-hip-grouped-iu4-g64-test tests/moe_core/grouped_iu4_g64_hip.hip)
        target_link_libraries(strix-hip-grouped-iu4-g64-test PRIVATE strix_tiled_core)
        target_include_directories(strix-hip-grouped-iu4-g64-test PRIVATE include src)
        strix_target_warnings(strix-hip-grouped-iu4-g64-test)
        target_compile_options(strix-hip-grouped-iu4-g64-test PRIVATE -O3 -mno-wavefrontsize64 -ffp-contract=off -fno-fast-math
            -fhip-fp32-correctly-rounded-divide-sqrt -fdenormal-fp-math=ieee)
        set_target_properties(strix-hip-grouped-iu4-g64-test PROPERTIES
            HIP_STANDARD 20 HIP_STANDARD_REQUIRED ON HIP_ARCHITECTURES "${STRIX_HIP_ARCHS}")
        add_test(NAME strix-hip-grouped-iu4-g64-test COMMAND strix-hip-grouped-iu4-g64-test)
        set_tests_properties(strix-hip-grouped-iu4-g64-test PROPERTIES SKIP_RETURN_CODE 77 LABELS "hip;moe")
        # Streamed W4A4 encoder (grouped_iu4a4_csr enqueue_stream_gguf) on crafted steps: value / step on and +-1..4 ULP
        # around k + 0.5, subnormal / huge / Inf / NaN steps, NaN / Inf values; every code vs the host rule. Skip = 77.
        add_executable(strix-hip-w4a4-stream-codes-edge-test tests/moe_core/w4a4_stream_codes_edge_hip.hip)
        target_link_libraries(strix-hip-w4a4-stream-codes-edge-test PRIVATE strix_tiled_core strix_core)
        target_include_directories(strix-hip-w4a4-stream-codes-edge-test PRIVATE include src)
        strix_target_warnings(strix-hip-w4a4-stream-codes-edge-test)
        target_compile_options(strix-hip-w4a4-stream-codes-edge-test PRIVATE -O3 -mno-wavefrontsize64 -ffp-contract=off -fno-fast-math
            -fhip-fp32-correctly-rounded-divide-sqrt -fdenormal-fp-math=ieee)
        set_target_properties(strix-hip-w4a4-stream-codes-edge-test PROPERTIES
            HIP_STANDARD 20 HIP_STANDARD_REQUIRED ON HIP_ARCHITECTURES "${STRIX_HIP_ARCHS}")
        add_test(NAME strix-hip-w4a4-stream-codes-edge-test COMMAND strix-hip-w4a4-stream-codes-edge-test)
        set_tests_properties(strix-hip-w4a4-stream-codes-edge-test PROPERTIES SKIP_RETURN_CODE 77 LABELS "hip;moe")
        # EXL3 source of the rotated W4A4 class (moe_core/exl3_rot_source.hpp): trellis decode and the plain-basis weight
        # block against the independent identity, host side (no device launch).
        set_source_files_properties(tests/moe_core/exl3_rot_source_host_test.cpp PROPERTIES LANGUAGE HIP)
        add_executable(strix-exl3-rot-source-host-test tests/moe_core/exl3_rot_source_host_test.cpp)
        target_include_directories(strix-exl3-rot-source-host-test PRIVATE include src)
        strix_target_warnings(strix-exl3-rot-source-host-test)
        target_compile_options(strix-exl3-rot-source-host-test PRIVATE -O2 -ffp-contract=off)
        set_target_properties(strix-exl3-rot-source-host-test PROPERTIES
            HIP_STANDARD 20 HIP_STANDARD_REQUIRED ON HIP_ARCHITECTURES "${STRIX_HIP_ARCHS}")
        add_test(NAME strix-exl3-rot-source-host-test COMMAND strix-exl3-rot-source-host-test)
        set_tests_properties(strix-exl3-rot-source-host-test PROPERTIES LABELS "hip;moe")
        # Low-precision GEMM bodies (src/core/lowprec_hip) and the quantised KV read (src/attn_core/kv_q_read.hpp)
        # against the CPU oracle / an independent dense reference; skip = 77 without a matching device.
        foreach(_lp_case lowprec kv-q-read)
            if(_lp_case STREQUAL "lowprec")
                add_executable(strix-hip-lowprec-tests tests/hip_lowprec_tests.hip)
                # The packed candidate head fixture (--packed-head) picks rows through the resident greedy reply.
                target_link_libraries(strix-hip-lowprec-tests PRIVATE strix_tiled_core strix_lowprec_ref strix_hip_runtime)
            else()
                add_executable(strix-hip-relu-score-screen-test tests/attn_core/relu_score_screen_hip.hip)
                target_include_directories(strix-hip-relu-score-screen-test PRIVATE include src "${STRIX_HIP_INCLUDE_DIR}")
                target_compile_options(strix-hip-relu-score-screen-test PRIVATE
                    -O3 ${STRIX_HIP_WAVE32_FLAG} -fno-fast-math -ffp-contract=off -fdenormal-fp-math=ieee
                    -fhip-fp32-correctly-rounded-divide-sqrt)
                target_link_libraries(strix-hip-relu-score-screen-test PRIVATE "${STRIX_HIP_RUNTIME_LIBRARY}")
                set_target_properties(strix-hip-relu-score-screen-test PROPERTIES
                    HIP_STANDARD 20 HIP_STANDARD_REQUIRED ON HIP_ARCHITECTURES "${STRIX_HIP_ARCHS}")
                add_executable(strix-hip-q4-kv-prelude-test tests/attn_core/q4_kv_prelude_hip.hip)
                target_include_directories(strix-hip-q4-kv-prelude-test PRIVATE include src "${STRIX_HIP_INCLUDE_DIR}")
                target_compile_options(strix-hip-q4-kv-prelude-test PRIVATE
                    -O3 ${STRIX_HIP_WAVE32_FLAG} -fno-fast-math -ffp-contract=off -fdenormal-fp-math=ieee
                    -fhip-fp32-correctly-rounded-divide-sqrt)
                target_link_libraries(strix-hip-q4-kv-prelude-test PRIVATE "${STRIX_HIP_RUNTIME_LIBRARY}")
                set_target_properties(strix-hip-q4-kv-prelude-test PROPERTIES
                    HIP_STANDARD 20 HIP_STANDARD_REQUIRED ON HIP_ARCHITECTURES "${STRIX_HIP_ARCHS}")
                add_executable(strix-hip-kv-q-read-tests tests/attn_core/kv_q_read_hip.hip)
                target_link_libraries(strix-hip-kv-q-read-tests PRIVATE strix_tiled_core)
            endif()
            target_include_directories(strix-hip-${_lp_case}-tests PRIVATE include src)
            strix_target_warnings(strix-hip-${_lp_case}-tests)
            target_compile_options(strix-hip-${_lp_case}-tests PRIVATE -O3 -mno-wavefrontsize64 -ffp-contract=off -fno-fast-math)
            set_target_properties(strix-hip-${_lp_case}-tests PROPERTIES
                HIP_STANDARD 20 HIP_STANDARD_REQUIRED ON HIP_ARCHITECTURES "${STRIX_HIP_ARCHS}")
            add_test(NAME strix-hip-${_lp_case}-tests COMMAND strix-hip-${_lp_case}-tests)
            set_tests_properties(strix-hip-${_lp_case}-tests PROPERTIES SKIP_RETURN_CODE 77 LABELS "gpu;lowprec;exactness")
        endforeach()
        # TURBO register-B W6 arm: row bits replay across heights 1..65 (determinism of served rounds).
        if(TARGET strix-hip-lowprec-tests)
            add_test(NAME strix-hip-lowprec-register-b-tests COMMAND strix-hip-lowprec-tests --w6-register-b)
            set_tests_properties(strix-hip-lowprec-register-b-tests PROPERTIES SKIP_RETURN_CODE 77
                ENVIRONMENT "STRIX_W6_REGISTER_B=1" LABELS "gpu;lowprec")
        endif()
        # Keys-trait flash policy on the shared sparse flash core (FAST): layout bits vs the latent policy, window + pooled
        # rows vs FP64 with the sink; `bench`: 2048-token throughput.
        add_executable(strix-hip-attn-core-sparse-keys-tests tests/hip_attn_core_sparse_keys_tests.hip)
        target_link_libraries(strix-hip-attn-core-sparse-keys-tests PRIVATE strix_tiled_core)
        target_include_directories(strix-hip-attn-core-sparse-keys-tests PRIVATE include src)
        strix_target_warnings(strix-hip-attn-core-sparse-keys-tests)
        target_compile_options(strix-hip-attn-core-sparse-keys-tests PRIVATE -O3 -mno-wavefrontsize64)
        set_target_properties(strix-hip-attn-core-sparse-keys-tests PROPERTIES
            HIP_STANDARD 20 HIP_STANDARD_REQUIRED ON HIP_ARCHITECTURES "${STRIX_HIP_ARCHS}")
        # Folded value head mix, tile form vs the per-element form: bit for bit (ctest); `bench` times both.
        add_executable(strix-hip-value-head-mix-tests tests/hip_value_head_mix_tests.hip)
        target_link_libraries(strix-hip-value-head-mix-tests PRIVATE strix_tiled_core)
        target_include_directories(strix-hip-value-head-mix-tests PRIVATE include src)
        strix_target_warnings(strix-hip-value-head-mix-tests)
        target_compile_options(strix-hip-value-head-mix-tests PRIVATE -O3 -mno-wavefrontsize64 -ffp-contract=off -fno-fast-math)
        set_target_properties(strix-hip-value-head-mix-tests PROPERTIES
            HIP_STANDARD 20 HIP_STANDARD_REQUIRED ON HIP_ARCHITECTURES "${STRIX_HIP_ARCHS}")
        add_test(NAME strix-hip-value-head-mix-tests COMMAND strix-hip-value-head-mix-tests)
        set_tests_properties(strix-hip-value-head-mix-tests PROPERTIES LABELS "hip;attn")
        # No-model bench of the packed tile schedules (grouped expert projection, Inkling shapes); not a ctest.
        add_executable(strix-hip-grouped-tile-schedules tests/moe_core/grouped_tile_schedules_hip.hip)
        target_link_libraries(strix-hip-grouped-tile-schedules PRIVATE strix_tiled_core)
        strix_target_warnings(strix-hip-grouped-tile-schedules)
        target_compile_options(strix-hip-grouped-tile-schedules PRIVATE -O3 -mno-wavefrontsize64 -ffp-contract=off -fno-fast-math)
        set_target_properties(strix-hip-grouped-tile-schedules PROPERTIES
            HIP_STANDARD 20 HIP_STANDARD_REQUIRED ON HIP_ARCHITECTURES "${STRIX_HIP_ARCHS}")
        # Decode-height schedules of the grouped expert tile: same bits for every schedule (ctest); --bench times them.
        add_executable(strix-hip-grouped-schedule-test tests/moe_core/grouped_schedule_hip.hip)
        target_link_libraries(strix-hip-grouped-schedule-test PRIVATE strix_tiled_core)
        strix_target_warnings(strix-hip-grouped-schedule-test)
        target_compile_options(strix-hip-grouped-schedule-test PRIVATE -O3 -mno-wavefrontsize64 -ffp-contract=off
            -fno-fast-math -fdenormal-fp-math=ieee)
        set_target_properties(strix-hip-grouped-schedule-test PROPERTIES
            HIP_STANDARD 20 HIP_STANDARD_REQUIRED ON HIP_ARCHITECTURES "${STRIX_HIP_ARCHS}")
        add_test(NAME strix-hip-grouped-schedule-test COMMAND strix-hip-grouped-schedule-test)
        set_tests_properties(strix-hip-grouped-schedule-test PROPERTIES LABELS "hip;moe")
        # TURBO FP16 pretile arithmetic: identity gates plus closeness to the BF16 control at decode and prefill heights.
        add_test(NAME strix-hip-grouped-schedule-fp16-test COMMAND strix-hip-grouped-schedule-test --bench-pretile-fp16)
        set_tests_properties(strix-hip-grouped-schedule-fp16-test PROPERTIES LABELS "hip;moe")
        # Resident route, CSR and BF16 expert outputs across batch widths and arrival orders.
        add_executable(strix-hip-grouped-bf16-decode-test tests/moe_core/grouped_bf16_decode_hip.hip)
        target_link_libraries(strix-hip-grouped-bf16-decode-test PRIVATE strix_tiled_core)
        strix_target_warnings(strix-hip-grouped-bf16-decode-test)
        target_compile_options(strix-hip-grouped-bf16-decode-test PRIVATE -O3 -mno-wavefrontsize64
            -ffp-contract=off -fno-fast-math -fdenormal-fp-math=ieee -fhip-fp32-correctly-rounded-divide-sqrt)
        set_target_properties(strix-hip-grouped-bf16-decode-test PROPERTIES
            HIP_STANDARD 20 HIP_STANDARD_REQUIRED ON HIP_ARCHITECTURES "${STRIX_HIP_ARCHS}")
        add_test(NAME strix-hip-grouped-bf16-decode-test COMMAND strix-hip-grouped-bf16-decode-test)
        set_tests_properties(strix-hip-grouped-bf16-decode-test PROPERTIES LABELS "hip;moe")
        # Grouped rotated A4W4 expert class grouped-iu4a4-rot-v1 (moe_core/grouped_iu4a4.hpp): expert images and routed
        # outputs bit for bit against iu4a4_rot (ctest); --bench [tokens] times the pass at Inkling shapes.
        add_executable(strix-hip-grouped-iu4a4-tests tests/hip_grouped_iu4a4_tests.hip)
        target_link_libraries(strix-hip-grouped-iu4a4-tests PRIVATE strix_hip_runtime strix_core)
        target_include_directories(strix-hip-grouped-iu4a4-tests PRIVATE src include)
        set_target_properties(strix-hip-grouped-iu4a4-tests PROPERTIES
            HIP_STANDARD 20 HIP_STANDARD_REQUIRED ON HIP_ARCHITECTURES "${STRIX_HIP_ARCHS}")
        add_test(NAME strix-hip-grouped-iu4a4-tests COMMAND strix-hip-grouped-iu4a4-tests)
        set_tests_properties(strix-hip-grouped-iu4a4-tests PROPERTIES LABELS "hip;moe")
        # No-model check and bench of the R1 decode launch (Inkling shapes): rows-launch rows equal one-row launches,
        # per-case output digests for cross-build identity, --bench ms per launch; not a ctest (needs a GPU).
        add_executable(strix-hip-microscaled-r1-bench tests/moe_core/microscaled_r1_hip.hip)
        target_link_libraries(strix-hip-microscaled-r1-bench PRIVATE strix_core)
        strix_target_warnings(strix-hip-microscaled-r1-bench)
        target_compile_options(strix-hip-microscaled-r1-bench PRIVATE -O3 -mno-wavefrontsize64 -ffp-contract=off
            -fno-fast-math -fdenormal-fp-math=ieee -fhip-fp32-correctly-rounded-divide-sqrt)
        set_target_properties(strix-hip-microscaled-r1-bench PROPERTIES
            HIP_STANDARD 20 HIP_STANDARD_REQUIRED ON HIP_ARCHITECTURES "${STRIX_HIP_ARCHS}")
        # Compile / ISA probe of the Strix pack operand in the streamed expert body (not a ctest, no GPU run).
        add_executable(strix-hip-microscaled-r1-sp-isa tests/moe_core/microscaled_r1_sp_hip.hip)
        target_link_libraries(strix-hip-microscaled-r1-sp-isa PRIVATE strix_core)
        strix_target_warnings(strix-hip-microscaled-r1-sp-isa)
        target_compile_options(strix-hip-microscaled-r1-sp-isa PRIVATE -O3 -mno-wavefrontsize64 -ffp-contract=off
            -fno-fast-math -fdenormal-fp-math=ieee -fhip-fp32-correctly-rounded-divide-sqrt)
        set_target_properties(strix-hip-microscaled-r1-sp-isa PROPERTIES
            HIP_STANDARD 20 HIP_STANDARD_REQUIRED ON HIP_ARCHITECTURES "${STRIX_HIP_ARCHS}")
        # Device bit fixture of the Strix pack expert launches against a plain reference on the host decoder's weights
        # (prints `sp3 expert fixture: rows=8 layers=1 mismatches=N`); not a ctest (needs a GPU).
        add_executable(strix-hip-microscaled-r1-sp-fixture tests/moe_core/microscaled_r1_sp_fixture_hip.hip)
        target_link_libraries(strix-hip-microscaled-r1-sp-fixture PRIVATE strix_core strix-weight)
        strix_target_warnings(strix-hip-microscaled-r1-sp-fixture)
        target_compile_options(strix-hip-microscaled-r1-sp-fixture PRIVATE -O3 -mno-wavefrontsize64 -ffp-contract=off
            -fno-fast-math -fdenormal-fp-math=ieee -fhip-fp32-correctly-rounded-divide-sqrt)
        set_target_properties(strix-hip-microscaled-r1-sp-fixture PROPERTIES
            HIP_STANDARD 20 HIP_STANDARD_REQUIRED ON HIP_ARCHITECTURES "${STRIX_HIP_ARCHS}")
        # No-model bench of the expert-union launches against the served rows launch (R = 4 / 8 / 16): bitwise ID lines
        # and TIME lines; not a ctest (needs a GPU).
        add_executable(strix-hip-microscaled-r1-union-bench tests/moe_core/microscaled_r1_union_hip.hip)
        target_link_libraries(strix-hip-microscaled-r1-union-bench PRIVATE strix_core)
        strix_target_warnings(strix-hip-microscaled-r1-union-bench)
        target_compile_options(strix-hip-microscaled-r1-union-bench PRIVATE -O3 -mno-wavefrontsize64 -ffp-contract=off
            -fno-fast-math -fdenormal-fp-math=ieee -fhip-fp32-correctly-rounded-divide-sqrt
            -Wno-error=pass-failed)
        set_target_properties(strix-hip-microscaled-r1-union-bench PROPERTIES
            HIP_STANDARD 20 HIP_STANDARD_REQUIRED ON HIP_ARCHITECTURES "${STRIX_HIP_ARCHS}")
        foreach(target strix-hip-inkling2-mini-expert-activation-test strix-hip-inkling2-mini-moe-test
                       strix-hip-inkling2-mini-dense-test strix-hip-inkling2-mini-residual-test
                       strix-hip-inkling2-mini-gemv-test
                       strix-hip-inkling2-mini-attention-keysplit-test strix-hip-inkling2-mini-dspark-test
                       strix-hip-inkling2-mini-attention-prepare-test strix-hip-bf16-controller-rows-test
                       strix-hip-controller-image-test
                       strix-hip-projection-image-packed-test
                       strix-hip-controller-rms-test
                       strix-hip-controller-block-test
                       strix-hip-mix-serial-registers-test
                       strix-hip-rms-wave-rows-test
                       strix-hip-inkling2-mini-attention-projected-bias-test
                       strix-hip-inkling2-mini-prepared-round-fold-test strix-hip-inkling2-mini-prepared-glue-test)
            target_compile_options(${target} PRIVATE -fdenormal-fp-math=ieee -fhip-fp32-correctly-rounded-divide-sqrt)
        endforeach()
        target_link_libraries(strix-hip-inkling2-mini-moe-test PRIVATE strix_core)
        add_executable(strix-hip-iu4-convert-tests tests/hip_iu4_convert_tests.hip)
        add_executable(strix-hip-stored-i4-decode-tests tests/hip_stored_i4_decode_tests.hip)
        add_executable(strix-hip-iu4-load-cohort-tests tests/hip_iu4_load_cohort_tests.hip)
        foreach(target strix-hip-iu4-convert-tests strix-hip-stored-i4-decode-tests strix-hip-iu4-load-cohort-tests)
            target_link_libraries(${target} PRIVATE strix_tiled_core)
            target_compile_options(${target} PRIVATE -O3 ${STRIX_HIP_WAVE32_FLAG} -ffp-contract=off -fno-fast-math)
            set_target_properties(${target} PROPERTIES HIP_STANDARD 20 HIP_STANDARD_REQUIRED ON HIP_ARCHITECTURES "${STRIX_HIP_ARCHS}")
            add_test(NAME ${target} COMMAND ${target})
        endforeach()
    endif()

    add_library(strix_device_profile STATIC src/device_profile.cpp)
    target_include_directories(strix_device_profile PUBLIC include)
    target_include_directories(strix_device_profile SYSTEM PRIVATE "${STRIX_HIP_INCLUDE_DIR}")
    target_compile_features(strix_device_profile PUBLIC cxx_std_20)
    target_compile_definitions(strix_device_profile PRIVATE STRIX_DEVICE_PROFILE_HIP=1 __HIP_PLATFORM_AMD__=1)
    target_link_libraries(strix_device_profile PRIVATE "${STRIX_HIP_RUNTIME_LIBRARY}")
    strix_target_warnings(strix_device_profile)
    # The HIP compiler treats the toolkit include directory as implicit and searches /usr/include first, so a
    # distribution HIP development package there (another HIP version) silently wins over the toolkit headers
    # the runtime library belongs to. Put the toolkit headers first for every HIP translation unit.
    add_compile_options("$<$<COMPILE_LANGUAGE:HIP>:SHELL:-isystem ${STRIX_HIP_INCLUDE_DIR}>")

    if(BUILD_TESTING)
        add_executable(strix-moe-mul1-pair-decode-tests tests/moe_mul1_pair_decode_tests.hip)
        target_include_directories(strix-moe-mul1-pair-decode-tests PRIVATE src)
        set_target_properties(strix-moe-mul1-pair-decode-tests PROPERTIES HIP_STANDARD 20 HIP_STANDARD_REQUIRED ON)
        target_compile_options(strix-moe-mul1-pair-decode-tests PRIVATE
            -Wsign-conversion -Wshadow -Werror -Wrange-loop-construct -ffp-contract=off -fno-fast-math)
        add_test(NAME strix-moe-mul1-pair-decode-tests COMMAND strix-moe-mul1-pair-decode-tests)
        set_tests_properties(strix-moe-mul1-pair-decode-tests PROPERTIES LABELS "cpu;moe;exactness")
        # Shared trellis codec (src/core/trellis_codec.hpp): CPU reference/geometry gate and the device gate/bench.
        add_executable(strix-trellis-codec-tests tests/trellis_codec_tests.hip)
        target_include_directories(strix-trellis-codec-tests PRIVATE src)
        set_target_properties(strix-trellis-codec-tests PROPERTIES HIP_STANDARD 20 HIP_STANDARD_REQUIRED ON)
        target_compile_options(strix-trellis-codec-tests PRIVATE
            -Wsign-conversion -Wshadow -Werror -Wrange-loop-construct -ffp-contract=off -fno-fast-math)
        add_test(NAME strix-trellis-codec-tests COMMAND strix-trellis-codec-tests)
        set_tests_properties(strix-trellis-codec-tests PROPERTIES LABELS "cpu;core;exactness")
        add_executable(strix-hip-trellis-codec-tests tests/hip_trellis_codec_tests.hip)
        target_include_directories(strix-hip-trellis-codec-tests PRIVATE src)
        set_target_properties(strix-hip-trellis-codec-tests PROPERTIES HIP_STANDARD 20 HIP_STANDARD_REQUIRED ON)
        target_compile_options(strix-hip-trellis-codec-tests PRIVATE -O3 ${STRIX_HIP_WAVE32_FLAG} -ffp-contract=off -fno-fast-math)
        add_test(NAME strix-hip-trellis-codec-tests COMMAND strix-hip-trellis-codec-tests)
        set_tests_properties(strix-hip-trellis-codec-tests PROPERTIES LABELS "gpu;core;exactness")
        # Some HIP SDKs reject RDNA wave64 at preprocessing time. Test that
        # fallback only when the installed SDK supports building it.
        include(CMakePushCheckState)
        include(CheckSourceCompiles)
        cmake_push_check_state(RESET)
        set(CMAKE_REQUIRED_FLAGS "-mwavefrontsize64")
        check_source_compiles(HIP "#include <hip/hip_runtime.h>
int main() { return 0; }"
            STRIX_HIP_SUPPORTS_WAVE64)
        cmake_pop_check_state()
        set(qwen_dpp_test_waves 32)
        if(STRIX_HIP_SUPPORTS_WAVE64)
            list(APPEND qwen_dpp_test_waves 64)
        endif()
        foreach(wave IN LISTS qwen_dpp_test_waves)
            set(target strix-hip-qwen-dpp-reduce-wave${wave}-tests)
            add_executable(${target} tests/hip_qwen_dpp_reduce_tests.hip)
            target_include_directories(${target} PRIVATE include "${STRIX_HIP_INCLUDE_DIR}")
            target_link_libraries(${target} PRIVATE "${STRIX_HIP_RUNTIME_LIBRARY}")
            set_target_properties(${target} PROPERTIES HIP_STANDARD 20 HIP_STANDARD_REQUIRED ON
                HIP_ARCHITECTURES "${STRIX_HIP_ARCHS}")
            target_compile_options(${target} PRIVATE -fno-fast-math -ffp-contract=off -fdenormal-fp-math=ieee)
            if(wave EQUAL 32)
                target_compile_options(${target} PRIVATE ${STRIX_HIP_WAVE32_FLAG})
            else()
                target_compile_options(${target} PRIVATE -mwavefrontsize64)
            endif()
            strix_target_warnings(${target})
            add_test(NAME ${target} COMMAND ${target})
            set_tests_properties(${target} PROPERTIES SKIP_RETURN_CODE 77 LABELS "gpu;qwen;exactness")
        endforeach()
    endif()

    # The A8 kernels are built into every HIP runtime build; STRIX_ENABLE_EXPERIMENTAL_Q4K_A8_RUNTIME selects them at
    # launch (strix/q4k_a8_runtime.hpp) and the CMake option of the same name is only its default.
    # Only these isolated arithmetic TUs receive the strict experimental flags.
    add_library(strix_q4k_a8_hip_probe STATIC src/hip_moe_q4k_a8_probe.hip src/hip_moe_q4k_a8_known_rows.hip)
    # Build time only: src/hip_moe_q4k_a8_known_rows.hip compiles as seven TUs of this target (parts 0..6 of
    # STRIX_Q4K_KNOWN_ROWS_PART; the head of that file lists them). Same flags, same kernels, one owner part per kernel.
    # A TU without the macro (tests/wfmt/hip_gsq.hip) still gets the whole file.
    include(cmake/StrixTuParts.cmake)
    strix_tu_parts(strix_q4k_a8_hip_probe src/hip_moe_q4k_a8_known_rows.hip STRIX_Q4K_KNOWN_ROWS_PART 6)
    target_link_libraries(strix_q4k_a8_hip_probe PUBLIC strix_q4k_a8_contract "${STRIX_HIP_RUNTIME_LIBRARY}")
    foreach(target strix_q4k_a8_hip_probe)
        target_include_directories(${target} PUBLIC include "${STRIX_HIP_INCLUDE_DIR}" PRIVATE src)
        set_target_properties(${target} PROPERTIES HIP_STANDARD 20 HIP_STANDARD_REQUIRED ON HIP_ARCHITECTURES "${STRIX_HIP_ARCHS}")
        target_compile_options(${target} PRIVATE ${STRIX_HIP_WAVE32_FLAG} -fno-fast-math -ffp-contract=off -fhip-fp32-correctly-rounded-divide-sqrt -fdenormal-fp-math=ieee)
        strix_target_warnings(${target})
    endforeach()
    if(STRIX_BUILD_EXPERIMENTAL_Q4K_A8_PROBE)
        add_library(strix_q4k_a8_dot4_compile_probe OBJECT lab/q4k_a8/dot4_compile_probe.hip)
        target_include_directories(strix_q4k_a8_dot4_compile_probe PRIVATE include "${STRIX_HIP_INCLUDE_DIR}")
        # This object is the native gfx1151 instruction probe.
        set_target_properties(strix_q4k_a8_dot4_compile_probe PROPERTIES HIP_STANDARD 20 HIP_STANDARD_REQUIRED ON HIP_ARCHITECTURES gfx1151)
        target_compile_options(strix_q4k_a8_dot4_compile_probe PRIVATE ${STRIX_HIP_WAVE32_FLAG} -fno-fast-math -ffp-contract=off -fhip-fp32-correctly-rounded-divide-sqrt -fdenormal-fp-math=ieee)
        strix_target_warnings(strix_q4k_a8_dot4_compile_probe)
    endif()
    if(BUILD_TESTING AND STRIX_BUILD_EXPERIMENTAL_Q4K_A8_PROBE)
        add_executable(strix-hip-moe-a8-union-tests tests/hip_moe_a8_union_tests.hip)
        target_link_libraries(strix-hip-moe-a8-union-tests PRIVATE strix_q4k_a8_hip_probe strix_q4k_a8_contract strix_core strix_hip_runtime)
        set_target_properties(strix-hip-moe-a8-union-tests PROPERTIES HIP_STANDARD 20 HIP_STANDARD_REQUIRED ON HIP_ARCHITECTURES "${STRIX_HIP_ARCHS}")
        strix_target_warnings(strix-hip-moe-a8-union-tests)
        add_test(NAME strix-hip-moe-a8-union-tests COMMAND strix-hip-moe-a8-union-tests)
        add_executable(strix-hip-moe-a8-down-tests tests/hip_moe_a8_down_tests.hip)
        target_link_libraries(strix-hip-moe-a8-down-tests PRIVATE strix_q4k_a8_hip_probe strix_q4k_a8_contract strix_core strix_hip_runtime)
        set_target_properties(strix-hip-moe-a8-down-tests PROPERTIES HIP_STANDARD 20 HIP_STANDARD_REQUIRED ON HIP_ARCHITECTURES "${STRIX_HIP_ARCHS}")
        target_compile_options(strix-hip-moe-a8-down-tests PRIVATE ${STRIX_HIP_WAVE32_FLAG} -fno-fast-math -ffp-contract=off -fhip-fp32-correctly-rounded-divide-sqrt -fdenormal-fp-math=ieee)
        strix_target_warnings(strix-hip-moe-a8-down-tests)
        add_test(NAME strix-hip-moe-a8-down-tests COMMAND strix-hip-moe-a8-down-tests)
        add_executable(strix-hip-moe-wmma-prefill-tests tests/hip_moe_wmma_prefill_tests.hip)
        target_link_libraries(strix-hip-moe-wmma-prefill-tests PRIVATE strix_q4k_a8_hip_probe strix_q4k_a8_contract strix_core strix_hip_runtime)
        set_target_properties(strix-hip-moe-wmma-prefill-tests PROPERTIES HIP_STANDARD 20 HIP_STANDARD_REQUIRED ON HIP_ARCHITECTURES "${STRIX_HIP_ARCHS}")
        target_compile_options(strix-hip-moe-wmma-prefill-tests PRIVATE ${STRIX_HIP_WAVE32_FLAG} -fno-fast-math -ffp-contract=off -fhip-fp32-correctly-rounded-divide-sqrt -fdenormal-fp-math=ieee)
        strix_target_warnings(strix-hip-moe-wmma-prefill-tests)
        add_executable(strix-hip-moe-f16x-kquant-prefill-tests tests/hip_moe_f16x_kquant_prefill_tests.hip)  # f16x K-quant envelope (Q4_K/Q6_K down, top-16, clamp)
        target_link_libraries(strix-hip-moe-f16x-kquant-prefill-tests PRIVATE strix_q4k_a8_hip_probe strix_q4k_a8_contract strix_core strix_hip_runtime)
        set_target_properties(strix-hip-moe-f16x-kquant-prefill-tests PROPERTIES HIP_STANDARD 20 HIP_STANDARD_REQUIRED ON HIP_ARCHITECTURES "${STRIX_HIP_ARCHS}")
        target_compile_options(strix-hip-moe-f16x-kquant-prefill-tests PRIVATE ${STRIX_HIP_WAVE32_FLAG} -fno-fast-math -ffp-contract=off -fhip-fp32-correctly-rounded-divide-sqrt -fdenormal-fp-math=ieee)
        strix_target_warnings(strix-hip-moe-f16x-kquant-prefill-tests)
        add_test(NAME strix-hip-moe-f16x-kquant-prefill-tests COMMAND strix-hip-moe-f16x-kquant-prefill-tests)
        add_test(NAME strix-hip-moe-kquant-bf16-code-tests
                 COMMAND strix-hip-moe-f16x-kquant-prefill-tests bf16-code)
        add_executable(strix-hip-route-prune-tests tests/hip_route_prune_tests.hip)  # shared RoutePrune policy + pruned CSR plan
        target_link_libraries(strix-hip-route-prune-tests PRIVATE strix_core)
        set_target_properties(strix-hip-route-prune-tests PROPERTIES HIP_STANDARD 20 HIP_STANDARD_REQUIRED ON HIP_ARCHITECTURES "${STRIX_HIP_ARCHS}")
        target_compile_options(strix-hip-route-prune-tests PRIVATE ${STRIX_HIP_WAVE32_FLAG} -fno-fast-math -ffp-contract=off -fhip-fp32-correctly-rounded-divide-sqrt -fdenormal-fp-math=ieee)
        strix_target_warnings(strix-hip-route-prune-tests)
        add_test(NAME strix-hip-route-prune-tests COMMAND strix-hip-route-prune-tests)
        add_executable(strix-hip-exact-reduce-tests tests/hip_exact_reduce_tests.hip)  # core/ordered_reduce trees + CSR wave scan vs the LDS loops
        target_link_libraries(strix-hip-exact-reduce-tests PRIVATE strix_core)
        set_target_properties(strix-hip-exact-reduce-tests PROPERTIES HIP_STANDARD 20 HIP_STANDARD_REQUIRED ON HIP_ARCHITECTURES "${STRIX_HIP_ARCHS}")
        target_compile_options(strix-hip-exact-reduce-tests PRIVATE ${STRIX_HIP_WAVE32_FLAG} -fno-fast-math -ffp-contract=off -fhip-fp32-correctly-rounded-divide-sqrt -fdenormal-fp-math=ieee)
        strix_target_warnings(strix-hip-exact-reduce-tests)
        add_test(NAME strix-hip-exact-reduce-tests COMMAND strix-hip-exact-reduce-tests)
        # Shared group-indexer device cores (pool, exact decode scan, AlwaysOwn select binding) vs the host oracle.
        add_executable(strix-hip-group-pool-tests tests/hip_group_pool_tests.hip src/attn/group_indexer_ref.cpp)
        set_target_properties(strix-hip-group-pool-tests PROPERTIES HIP_STANDARD 20 HIP_STANDARD_REQUIRED ON HIP_ARCHITECTURES "${STRIX_HIP_ARCHS}")
        target_include_directories(strix-hip-group-pool-tests PRIVATE ${CMAKE_SOURCE_DIR}/include ${CMAKE_SOURCE_DIR}/src)
        target_compile_options(strix-hip-group-pool-tests PRIVATE -fno-fast-math -ffp-contract=off
            "$<$<COMPILE_LANGUAGE:HIP>:${STRIX_HIP_WAVE32_FLAG};-fhip-fp32-correctly-rounded-divide-sqrt;-fdenormal-fp-math=ieee>")
        strix_target_warnings(strix-hip-group-pool-tests)
        add_test(NAME strix-hip-group-pool-tests COMMAND strix-hip-group-pool-tests)
        # Shared Engram row kernel (DS41 decode, Hy4 head_rms_bf16) and MoE route / combine kernels (Hy4 preset / glm5) vs host oracles.
        add_executable(strix-hip-hy4-routed-tests tests/hip_hy4_routed_tests.hip)
        set_target_properties(strix-hip-hy4-routed-tests PROPERTIES HIP_STANDARD 20 HIP_STANDARD_REQUIRED ON HIP_ARCHITECTURES "${STRIX_HIP_ARCHS}")
        target_include_directories(strix-hip-hy4-routed-tests PRIVATE ${CMAKE_SOURCE_DIR}/include ${CMAKE_SOURCE_DIR}/src)
        target_compile_options(strix-hip-hy4-routed-tests PRIVATE -fno-fast-math -ffp-contract=off
            "$<$<COMPILE_LANGUAGE:HIP>:${STRIX_HIP_WAVE32_FLAG};-fhip-fp32-correctly-rounded-divide-sqrt;-fdenormal-fp-math=ieee>")
        strix_target_warnings(strix-hip-hy4-routed-tests)
        add_test(NAME strix-hip-hy4-routed-tests COMMAND strix-hip-hy4-routed-tests)
        add_test(NAME strix-hip-moe-wmma-prefill-tests COMMAND strix-hip-moe-wmma-prefill-tests)
        add_test(NAME strix-hip-moe-route-bf16-tests COMMAND strix-hip-moe-wmma-prefill-tests route-bf16)
        add_test(NAME strix-hip-moe-prefill-pool16k-tests COMMAND strix-hip-moe-wmma-prefill-tests pool16k)
        add_test(NAME strix-hip-moe-prepared-layout-tests COMMAND strix-hip-moe-wmma-prefill-tests prepared-layout)
        add_test(NAME strix-hip-moe-direct-b-tests COMMAND strix-hip-moe-wmma-prefill-tests direct-b)
        add_test(NAME strix-hip-moe-prefill-schedule-tests COMMAND strix-hip-moe-wmma-prefill-tests schedule)
        add_test(NAME strix-hip-moe-prefill-gsq-tests COMMAND strix-hip-moe-wmma-prefill-tests gsq)
        add_test(NAME strix-hip-moe-prefill-h32-tests COMMAND strix-hip-moe-wmma-prefill-tests h32)
        add_test(NAME strix-hip-moe-prefill-tile64-tests COMMAND strix-hip-moe-wmma-prefill-tests tile64)
        add_executable(strix-hip-q4k-a8-probe-tests tests/hip_moe_q4k_a8_probe_tests.hip $<TARGET_OBJECTS:strix_q4k_a8_dot4_compile_probe>)
        target_link_libraries(strix-hip-q4k-a8-probe-tests PRIVATE strix_q4k_a8_hip_probe strix_core)
        set_target_properties(strix-hip-q4k-a8-probe-tests PROPERTIES HIP_STANDARD 20 HIP_STANDARD_REQUIRED ON HIP_ARCHITECTURES "${STRIX_HIP_ARCHS}")
        target_compile_options(strix-hip-q4k-a8-probe-tests PRIVATE ${STRIX_HIP_WAVE32_FLAG} -fno-fast-math -ffp-contract=off -fhip-fp32-correctly-rounded-divide-sqrt -fdenormal-fp-math=ieee)
        strix_target_warnings(strix-hip-q4k-a8-probe-tests)
        add_test(NAME strix-hip-q4k-a8-probe-tests COMMAND strix-hip-q4k-a8-probe-tests)
        add_executable(strix-hip-q5k-a8-probe-tests tests/hip_moe_q5k_a8_probe_tests.hip)
        target_link_libraries(strix-hip-q5k-a8-probe-tests PRIVATE strix_q4k_a8_hip_probe strix_core)
        set_target_properties(strix-hip-q5k-a8-probe-tests PROPERTIES HIP_STANDARD 20 HIP_STANDARD_REQUIRED ON HIP_ARCHITECTURES "${STRIX_HIP_ARCHS}")
        target_compile_options(strix-hip-q5k-a8-probe-tests PRIVATE ${STRIX_HIP_WAVE32_FLAG} -fno-fast-math -ffp-contract=off -fhip-fp32-correctly-rounded-divide-sqrt -fdenormal-fp-math=ieee)
        strix_target_warnings(strix-hip-q5k-a8-probe-tests)
        add_test(NAME strix-hip-q5k-a8-probe-tests COMMAND strix-hip-q5k-a8-probe-tests)
        add_executable(strix-hip-q20-a8-probe-tests tests/hip_moe_q20_a8_probe_tests.hip)
        target_link_libraries(strix-hip-q20-a8-probe-tests PRIVATE strix_q4k_a8_hip_probe strix_q4k_a8_contract strix_core strix_hip_runtime)
        set_target_properties(strix-hip-q20-a8-probe-tests PROPERTIES HIP_STANDARD 20 HIP_STANDARD_REQUIRED ON HIP_ARCHITECTURES "${STRIX_HIP_ARCHS}")
        target_compile_options(strix-hip-q20-a8-probe-tests PRIVATE ${STRIX_HIP_WAVE32_FLAG} -fno-fast-math -ffp-contract=off -fhip-fp32-correctly-rounded-divide-sqrt -fdenormal-fp-math=ieee)
        strix_target_warnings(strix-hip-q20-a8-probe-tests)
        add_test(NAME strix-hip-q20-a8-probe-tests COMMAND strix-hip-q20-a8-probe-tests)
    endif()

    add_library(strix_hip_runtime STATIC
        src/hip_host_upload_backend.cpp
        src/hip_qwen_moe_prepared.cpp
        src/hip_moe_w4a4_images.cpp
        src/hip_moe_h32_images.cpp
        src/hip_q6p_pack.cpp
        src/hip_qwen_router_bf16.cpp
        src/hip_qwen_onfly_i4.cpp
        src/hip_lowbit_iu4_copies.cpp
        src/hip_onfly_q6p.cpp
        src/hip_dense_trellis_pack.cpp
        src/hip_runtime_allocator.cpp
        src/hip_sampled_target_logits_reader.cpp
        src/hip_session_snapshot_transfer.cpp
        src/hip_model_residency.cpp
        src/hip_launcher_catalog.cpp
        src/hip_runtime_launchers.hip
        src/hip_moe_route_launcher.hip
        src/hip_moe_experts_launcher.hip
        src/hip_ple_launcher.hip
        src/spec/mtp/hip/hip_mtp_resources.hip
        src/core/cycle_pack.hip
        src/spec/mtp/hip/hip_mtp_runtime.hip
        src/core/mtp/hip_mtp_draft_head.hip
        src/core/mtp/hip_mtp_fast_draft.hip
        src/spec/mtp/hip/hip_mtp_target_window.hip
        src/spec/mtp/hip/hip_mtp_target_checkpoint.hip
        src/spec/mtp/hip/hip_mtp_window_verifier.hip
        src/spec/mtp/hip/hip_mtp_device_accept.hip
        src/spec/mtp/hip/hip_mtp_history_copy.hip
        src/spec/mtp/hip/hip_mtp_paged_lookup.hip
        src/spec/mtp/hip/hip_mtp_target_hidden.hip
        src/spec/mtp/hip/hip_mtp_greedy_runtime.hip
        src/qwen35/mtp/hip_mtp_asset_loader.hip
        src/core/mtp/hip_mtp_input_fusion.hip
        src/spec/mtp/hip/hip_mtp_forward_replay.hip
        src/hip_embedding_launcher.hip
        src/hip_gdn_launcher.hip
        src/hip_known_prefix_window.hip
        src/hip_known_prompt_backend.cpp
        src/qwen35/hip/lookup/hip_prompt_lookup_runtime.hip
        src/hip_serving_greedy_backend.hip
        src/hip_serving_cohort.hip
        src/hip_serving_prefix_cache.hip
        src/hip_event_queue_trace.hip
        src/hip_hyper_mix_launcher.hip
        src/hip_qwen_rotary_table.hip
        src/hip_rotary_rows.hip
        src/hip_indexed_attention_launcher.hip
        src/hip_qwen_qsa_score_single.hip
        src/hip_qwen_qsa_score_batch.hip
        tools/bench/hip/hip_sparse_key_selection_diagnostic.hip
        src/hip_serial_graph.hip
        src/hip_direct_transport_gpu_export.cpp
        src/hip_direct_gpu_pool_allocator.cpp
        src/hip_direct_gpu_stream_gpu.cpp
        src/hip_integer_projection.hip
        src/hip_integer_projection_runtime.hip
        src/hip_lm_head_launcher.hip
        src/hip_generation_output.hip
        src/device/hip_dispatch_keepalive_owner.hip
        src/hip_moe_overlap_dispatcher.hip
        src/hip_shared_expert_launcher.hip
        src/core/lowprec_hip/dense_trellis.hip
        src/hip_rot_lut_manifest_binding.cpp
    )
    # rot-lut pack binding (--rot-lut-pack, opt-in): the head, routed-expert and q8_rows launchers of this runtime ask
    # the shared registry before their incumbent launch (STRIX_Q8_ROWS_ROT_LUT compiles the q8_rows hook into them).
    target_link_libraries(strix_hip_runtime PUBLIC strix_hip_rot_lut strix_hip_tiered_head)
    target_compile_definitions(strix_hip_runtime PRIVATE STRIX_Q8_ROWS_ROT_LUT=1)
    # HIP backend core, model-agnostic: logprob partials of device rows (strix/logprob_partials.hpp); its own small
    # library so any engine binds it without the whole runtime (DS41 batch forward, the runtime's own users).
    add_library(strix_hip_logprob STATIC src/hip_logprob_partials.hip)
    target_include_directories(strix_hip_logprob PUBLIC include)
    target_include_directories(strix_hip_logprob SYSTEM PUBLIC "${STRIX_HIP_INCLUDE_DIR}")
    set_target_properties(strix_hip_logprob PROPERTIES HIP_STANDARD 20 HIP_STANDARD_REQUIRED ON HIP_ARCHITECTURES "${STRIX_HIP_ARCHS}")
    target_link_libraries(strix_hip_logprob PUBLIC strix_core "${STRIX_HIP_RUNTIME_LIBRARY}")
    target_compile_definitions(strix_hip_logprob PUBLIC $<$<COMPILE_LANGUAGE:CXX>:__HIP_PLATFORM_AMD__=1>)
    add_library(strix_hip_token_sampling STATIC src/hip_token_sampling.hip src/hip_token_sampling_device.hip)
    target_include_directories(strix_hip_token_sampling PUBLIC include)
    target_include_directories(strix_hip_token_sampling SYSTEM PRIVATE "${STRIX_HIP_INCLUDE_DIR}")
    set_target_properties(strix_hip_token_sampling PROPERTIES HIP_STANDARD 20 HIP_STANDARD_REQUIRED ON HIP_ARCHITECTURES "${STRIX_HIP_ARCHS}")
    target_compile_options(strix_hip_token_sampling PRIVATE "SHELL:-include \"${CMAKE_CURRENT_SOURCE_DIR}/include/strix/hip_runtime_telemetry.hpp\"")
    target_link_libraries(strix_hip_token_sampling PUBLIC strix_core "${STRIX_HIP_RUNTIME_LIBRARY}")
    strix_target_warnings(strix_hip_token_sampling)
    target_include_directories(
        strix_hip_runtime
        PUBLIC
        include
    )
    target_include_directories(strix_hip_runtime SYSTEM PUBLIC "${STRIX_HIP_INCLUDE_DIR}")
    target_include_directories(strix_hip_runtime PRIVATE src)
    # Standalone fixtures can still include the launcher and instantiate their own kernels.
    set_property(SOURCE src/hip_indexed_attention_launcher.hip APPEND PROPERTY
        COMPILE_DEFINITIONS STRIX_QSA_SPLIT_SCORE_TUS=1)
    # Build time only: src/hip_hyper_mix_launcher.hip compiles as two TUs. The second one is a build-tree copy
    # with STRIX_HYPER_MIX_PREFILL_TU (the wide prefill rows; see the head of that file), same target and flags.
    set(strix_hyper_mix_prefill_tu "${CMAKE_CURRENT_BINARY_DIR}/tu_parts/hip_hyper_mix_prefill.hip")
    add_custom_command(
        OUTPUT "${strix_hyper_mix_prefill_tu}"
        COMMAND "${CMAKE_COMMAND}" "-DIN=${CMAKE_CURRENT_SOURCE_DIR}/src/hip_hyper_mix_launcher.hip"
                "-DOUT=${strix_hyper_mix_prefill_tu}" -P "${CMAKE_CURRENT_SOURCE_DIR}/cmake/StrixTuPart.cmake"
        DEPENDS src/hip_hyper_mix_launcher.hip cmake/StrixTuPart.cmake
        VERBATIM
    )
    target_sources(strix_hip_runtime PRIVATE "${strix_hyper_mix_prefill_tu}")
    set_source_files_properties("${strix_hyper_mix_prefill_tu}" PROPERTIES COMPILE_DEFINITIONS STRIX_HYPER_MIX_PREFILL_TU=1)
    # Build time only: src/hip_moe_experts_launcher.hip compiles as seven TUs of this target (parts 0..6 of
    # STRIX_MOE_EXPERTS_PART; the head of that file lists them). Same flags, same kernels, one owner part per kernel.
    include(cmake/StrixTuParts.cmake)
    strix_tu_parts(strix_hip_runtime src/hip_moe_experts_launcher.hip STRIX_MOE_EXPERTS_PART 6)
    if(STRIX_ENABLE_EXPERIMENTAL_DENSE_TRELLIS)
        target_compile_definitions(strix_hip_runtime PUBLIC STRIX_HAS_EXPERIMENTAL_DENSE_TRELLIS=1)
    endif()
    target_compile_features(strix_hip_runtime PUBLIC cxx_std_20)
    # strix_spec_dflash: the block drafter checkpoint contract and its GGUF directory reader (the decode bridge checks
    # --block-drafter-file against the model's contract at startup).
    target_link_libraries(strix_hip_runtime PUBLIC strix-weight strix_exec_catalog strix_spec_dflash)
    # Host-side redirects only: SDK declarations are included before macros;
    # kernels are never counted as submits by this observer.
    target_compile_options(strix_hip_runtime PRIVATE
        "SHELL:-include \"${CMAKE_CURRENT_SOURCE_DIR}/include/strix/hip_runtime_telemetry.hpp\"")
    # H32 image encoder: the converter's bytes need uncontracted float arithmetic (strix/moe/h32.hpp encode_block).
    set_source_files_properties(src/hip_moe_h32_images.cpp PROPERTIES COMPILE_OPTIONS "-ffp-contract=off")
    target_compile_definitions(
        strix_hip_runtime
        PUBLIC
        $<$<COMPILE_LANGUAGE:CXX>:__HIP_PLATFORM_AMD__=1>
    )
    set_target_properties(
        strix_hip_runtime
        PROPERTIES
        HIP_STANDARD 20
        HIP_STANDARD_REQUIRED ON
        HIP_ARCHITECTURES "${STRIX_HIP_ARCHS}"
    )
    target_link_libraries(
        strix_hip_runtime
        PUBLIC
        strix_core
        strix_hip_logprob
        strix_hip_token_sampling
        "${STRIX_HIP_RUNTIME_LIBRARY}"
        strix_tiled_core
    )
    target_link_libraries(strix_hip_runtime PUBLIC strix_q4k_a8_hip_probe)
    target_compile_definitions(strix_hip_runtime PUBLIC STRIX_HAS_EXPERIMENTAL_Q4K_A8_RUNTIME=1
        STRIX_Q4K_A8_RUNTIME_DEFAULT=$<BOOL:${STRIX_ENABLE_EXPERIMENTAL_Q4K_A8_RUNTIME}>)
    set_source_files_properties(tools/bench/hip/hip_sparse_key_selection_diagnostic.hip
        PROPERTIES COMPILE_OPTIONS "${STRIX_HIP_WAVE32_FLAG};-fno-fast-math")
    set_source_files_properties(src/core/lowprec_hip/dense_trellis.hip
        PROPERTIES COMPILE_OPTIONS "${STRIX_HIP_WAVE32_FLAG};-fno-fast-math;-ffp-contract=off;-fdenormal-fp-math=ieee")
    # logprob partials: the nonfinite test and the contract's FP32 lane order hold as written
    set_source_files_properties(src/hip_logprob_partials.hip tests/hip_logprob_partials_tests.hip
        PROPERTIES COMPILE_OPTIONS "${STRIX_HIP_WAVE32_FLAG};-fno-fast-math;-ffp-contract=off;-fdenormal-fp-math=ieee")
    set_source_files_properties(src/core/mtp/hip_mtp_input_fusion.hip
        PROPERTIES COMPILE_OPTIONS "${STRIX_HIP_WAVE32_FLAG};-fno-fast-math;-ffp-contract=off;-fhip-fp32-correctly-rounded-divide-sqrt;-fdenormal-fp-math=ieee")
    strix_target_warnings(strix_hip_runtime)
    if(BUILD_TESTING)
        add_executable(strix-hip-mtp-history-copy-tests tests/mtp_history_copy_tests.cpp)
        target_compile_definitions(strix-hip-mtp-history-copy-tests PRIVATE STRIX_HISTORY_COPY_NATIVE_TEST=1)
        target_link_libraries(strix-hip-mtp-history-copy-tests PRIVATE strix_hip_runtime)
        strix_target_warnings(strix-hip-mtp-history-copy-tests)
        add_test(NAME strix-hip-mtp-history-copy-tests COMMAND strix-hip-mtp-history-copy-tests)
        set_tests_properties(strix-hip-mtp-history-copy-tests PROPERTIES LABELS "hip;gpu")
    endif()
    if(BUILD_TESTING)
        target_compile_definitions(strix_hip_runtime PRIVATE STRIX_BUILD_GDN_LM_WAVE8_DIAGNOSTIC=1)
        target_compile_definitions(strix_hip_runtime PRIVATE STRIX_BUILD_GREEDY_OUTPUT_DIAGNOSTIC=1)
        target_compile_definitions(strix_hip_runtime PRIVATE STRIX_BUILD_GDN_RECURRENT_LAYOUT_DIAGNOSTIC=1)
        target_compile_definitions(strix_hip_runtime PRIVATE STRIX_BUILD_KNOWN_WINDOW_DIAGNOSTIC=1)
        target_compile_definitions(strix_hip_runtime PRIVATE STRIX_BUILD_SHARED_EXPERT_ROWS_DIAGNOSTIC=1)
        target_compile_definitions(strix_hip_runtime PRIVATE STRIX_BUILD_QSA_GQA_REUSE_DIAGNOSTIC=1)
        target_compile_definitions(strix_hip_runtime PRIVATE STRIX_BUILD_QWEN_ROTARY_DIAGNOSTIC=1)
        add_executable(strix-hip-qwen-yarn-rotary-tests tests/hip_qwen_yarn_rotary_tests.hip)
        target_link_libraries(strix-hip-qwen-yarn-rotary-tests PRIVATE strix_hip_runtime)
        set_target_properties(strix-hip-qwen-yarn-rotary-tests PROPERTIES
            HIP_STANDARD 20 HIP_STANDARD_REQUIRED ON HIP_ARCHITECTURES "${STRIX_HIP_ARCHS}")
        strix_target_warnings(strix-hip-qwen-yarn-rotary-tests)
        add_test(NAME strix-hip-qwen-yarn-rotary-tests COMMAND strix-hip-qwen-yarn-rotary-tests)
        add_test(NAME strix-qwen-rotary-host-admission-tests COMMAND strix-hip-qwen-yarn-rotary-tests --host-admission-only)
        add_test(NAME strix-qwen-rotary-watchdog-tests COMMAND ${CMAKE_COMMAND}
            -DFIXTURE=$<TARGET_FILE:strix-hip-qwen-yarn-rotary-tests>
            -P ${CMAKE_SOURCE_DIR}/tests/qwen_rotary_watchdog_test.cmake)
        set_tests_properties(strix-hip-qwen-yarn-rotary-tests PROPERTIES LABELS "gpu" SKIP_RETURN_CODE 77)
        target_compile_definitions(strix_hip_runtime PRIVATE STRIX_BUILD_QPERSIST_DIAGNOSTIC=1)
        target_compile_definitions(strix_hip_runtime PRIVATE STRIX_BUILD_MOE_BATCHED_ACTIVATION_DIAGNOSTIC=1)
        foreach(mtp_fixture input-fusion forward-replay target-checkpoint draft-head fast-draft draft-batch continuation)
            string(REPLACE "-" "_" mtp_fixture_file "${mtp_fixture}")
            add_executable(strix-hip-mtp-${mtp_fixture}-tests tests/hip_mtp_${mtp_fixture_file}_tests.hip)
            target_link_libraries(strix-hip-mtp-${mtp_fixture}-tests PRIVATE strix_hip_runtime)
            set_target_properties(strix-hip-mtp-${mtp_fixture}-tests PROPERTIES
                HIP_STANDARD 20 HIP_STANDARD_REQUIRED ON HIP_ARCHITECTURES "${STRIX_HIP_ARCHS}")
            target_compile_options(strix-hip-mtp-${mtp_fixture}-tests PRIVATE
                ${STRIX_HIP_WAVE32_FLAG} -fno-fast-math -ffp-contract=off)
            strix_target_warnings(strix-hip-mtp-${mtp_fixture}-tests)
            add_test(NAME strix-hip-mtp-${mtp_fixture}-tests COMMAND strix-hip-mtp-${mtp_fixture}-tests)
            set_tests_properties(strix-hip-mtp-${mtp_fixture}-tests PROPERTIES SKIP_RETURN_CODE 77)
        endforeach()
        # Prompt priming with one output row per wave (STRIX_MTP_PRIME_PROJ_ROWS=1) against the same one-token reference.
        add_test(NAME strix-hip-mtp-draft-batch-one-row-prime-tests COMMAND strix-hip-mtp-draft-batch-tests)
        set_tests_properties(strix-hip-mtp-draft-batch-one-row-prime-tests PROPERTIES SKIP_RETURN_CODE 77
            ENVIRONMENT "STRIX_MTP_PRIME_PROJ_ROWS=1")
        # Callable fixture requires actual independently supplied component goldens.
        # Building this source library does not execute or qualify the components.
        add_library(strix_mtp_projection_component_fixtures STATIC tests/hip_mtp_projection_components.hip tests/hip_mtp_shared_expert_components.hip tests/hip_mtp_target_window_components.hip tests/hip_mtp_greedy_cycle_components.hip)
        target_sources(strix_mtp_projection_component_fixtures PRIVATE
            tests/hip_mtp_lm_head_components.hip
            tests/hip_mtp_target_checkpoint_components.hip
            tests/hip_mtp_qualification_reference.hip)
        target_link_libraries(strix_mtp_projection_component_fixtures PRIVATE strix_hip_runtime)
        set_target_properties(strix_mtp_projection_component_fixtures PROPERTIES
            HIP_STANDARD 20 HIP_STANDARD_REQUIRED ON HIP_ARCHITECTURES "${STRIX_HIP_ARCHS}")
        strix_target_warnings(strix_mtp_projection_component_fixtures)
        add_library(strix_sparse_key_selection_diagnostic INTERFACE)
        target_link_libraries(strix_sparse_key_selection_diagnostic INTERFACE strix_hip_runtime)
        add_executable(strix-hip-sparse-key-selection-diagnostic-tests tests/hip_sparse_key_selection_diagnostic_tests.hip)
        target_link_libraries(strix-hip-sparse-key-selection-diagnostic-tests PRIVATE strix_sparse_key_selection_diagnostic)
        set_target_properties(strix-hip-sparse-key-selection-diagnostic-tests PROPERTIES HIP_STANDARD 20 HIP_STANDARD_REQUIRED ON HIP_ARCHITECTURES "${STRIX_HIP_ARCHS}")
        strix_target_warnings(strix-hip-sparse-key-selection-diagnostic-tests)
        add_test(NAME strix-hip-sparse-key-selection-diagnostic-tests COMMAND strix-hip-sparse-key-selection-diagnostic-tests)
    endif()
    set_source_files_properties(src/hip_integer_projection.hip src/hip_integer_projection_runtime.hip
        PROPERTIES COMPILE_OPTIONS "${STRIX_HIP_WAVE32_FLAG};-ffp-contract=off")

    add_executable(
        strix-hip-runtime-allocator
        apps/hip_runtime_allocator_main.cpp
    )

    add_executable(
        strix-hip-model-residency
        apps/hip_model_residency_main.cpp
    )

    add_executable(
        strix-hip-decode-token
        apps/hip_decode_token_entry.cpp
    )
    # This embeds DECLARED configuration only. Heterogeneous per-source HIP
    # argv is not represented completely, so live flags SHA stays unknown.
    file(SHA256 "${CMAKE_CURRENT_SOURCE_DIR}/CMakeLists.txt" STRIX_DECLARED_CMAKE_SOURCE_SHA)
    string(HEX "cmake=${STRIX_DECLARED_CMAKE_SOURCE_SHA};cxx=${CMAKE_CXX_COMPILER_ID}/${CMAKE_CXX_COMPILER_VERSION}/${CMAKE_CXX_COMPILER};hip=${CMAKE_HIP_COMPILER_ID}/${CMAKE_HIP_COMPILER_VERSION}/${CMAKE_HIP_COMPILER};build=${CMAKE_BUILD_TYPE};cxxflags=${CMAKE_CXX_FLAGS};hipflags=${CMAKE_HIP_FLAGS};debug=${CMAKE_HIP_FLAGS_DEBUG};release=${CMAKE_HIP_FLAGS_RELEASE};reldeb=${CMAKE_HIP_FLAGS_RELWITHDEBINFO};minsize=${CMAKE_HIP_FLAGS_MINSIZEREL};per-source=unresolved" STRIX_DECLARED_BUILD_CONTEXT_HEX)
    file(MAKE_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/generated")
    configure_file(apps/offline_tuning_build_context.hpp.in
        "${CMAKE_CURRENT_BINARY_DIR}/generated/offline_tuning_build_context.hpp" @ONLY)
    strix_target_warnings(
        strix-hip-decode-token
    )
    if(STRIX_CHECK_KERNEL_SCRATCH)
        strix_check_kernel_scratch(strix-hip-decode-token)
    endif()
    # Shared Channel instantiation of the TP slot gathers (src/xport/tp_gather*.hpp): the pair gather link's channel route,
    # bound by every family's exact TP decode (qwen35 dense, hy4).
    add_library(strix_tp_xport STATIC src/xport/tp_gather.hip src/xport/hip_tp_serve_gather.hip)
    set_target_properties(strix_tp_xport PROPERTIES HIP_STANDARD 20 HIP_STANDARD_REQUIRED ON HIP_ARCHITECTURES "${STRIX_HIP_ARCHS}")
    target_link_libraries(strix_tp_xport PUBLIC strix_dist)
    target_include_directories(strix_tp_xport PUBLIC include "${STRIX_HIP_INCLUDE_DIR}")
    if(STRIX_FAMILY_QWEN35_HIP)
        # HipEngine (window engine: forward_rows + commit(k)) over the shared HIP cores; both apps bind it.
        add_library(strix_qwen35_hip_engine STATIC
            src/qwen35/hip/engine.hip src/qwen35/hip/engine_decode.hip
            src/qwen35/hip/engine_prefill.hip src/qwen35/hip/engine_verify.hip
            src/qwen35/config.cpp src/qwen35/family.cpp)
        set_target_properties(strix_qwen35_hip_engine PROPERTIES HIP_STANDARD 20 HIP_STANDARD_REQUIRED ON HIP_ARCHITECTURES "${STRIX_HIP_ARCHS}")
        # Floating-point options of the EXACT HIP translation units (no contraction). The engine and the frozen v0 of the
        # decode attention tests use this one variable, so a test compares against the bits the engine build computes.
        set(STRIX_HIP_EXACT_FP_OPTIONS "-ffp-contract=off")
        set_source_files_properties(src/qwen35/hip/engine.hip PROPERTIES COMPILE_OPTIONS "${STRIX_HIP_EXACT_FP_OPTIONS}")
        set_source_files_properties(
            src/qwen35/hip/engine_decode.hip src/qwen35/hip/engine_prefill.hip src/qwen35/hip/engine_verify.hip
            PROPERTIES COMPILE_OPTIONS "${STRIX_HIP_EXACT_FP_OPTIONS}")
        target_link_libraries(strix_qwen35_hip_engine PUBLIC strix_hip_runtime strix_core PRIVATE strix_hip_token_sampling strix_weight_archive)
        target_include_directories(strix_qwen35_hip_engine PRIVATE src)  # attn_core headers include "attn_core/..."
        add_executable(strix-hip-qwen35-decode apps/hip_qwen35_decode_main.hip)
        set_target_properties(strix-hip-qwen35-decode PROPERTIES HIP_STANDARD 20 HIP_STANDARD_REQUIRED ON HIP_ARCHITECTURES "${STRIX_HIP_ARCHS}")
        target_link_libraries(strix-hip-qwen35-decode PRIVATE strix_qwen35_hip_engine strix_spec strix_dist strix_device strix_tp_xport strix_deploy)  # --deploy: shared admission; --tp-rank: pair link, topology rates
        target_link_libraries(strix-hip-qwen35-decode PRIVATE strix_model_preset strix_weight_archive)  # --loop: [loop] spec, adapter sidecar
        target_link_libraries(strix-hip-qwen35-decode PRIVATE strix_serve)  # the model's vocabulary: --stop-on-eos markers, thinking ids
        # Manual GPU check of the loop adapter device bodies against the host reference (prints max error; no ctest).
        add_executable(strix-loop-adapter-device-check tests/loop_adapter_device_check.hip)
        set_target_properties(strix-loop-adapter-device-check PROPERTIES HIP_STANDARD 20 HIP_STANDARD_REQUIRED ON HIP_ARCHITECTURES "${STRIX_HIP_ARCHS}")
        target_include_directories(strix-loop-adapter-device-check PRIVATE include src)
        target_link_libraries(strix-loop-adapter-device-check PRIVATE strix_hip_runtime)
        # N-rank layer split over the topology declaration + shared planner + shared layer pipeline (one rank = the
        # decode app's path); --self-cut runs the one-process cut test of the engine's range hooks.
        add_executable(strix-hip-qwen35-pair apps/hip_qwen35_pair_main.hip)
        set_target_properties(strix-hip-qwen35-pair PROPERTIES HIP_STANDARD 20 HIP_STANDARD_REQUIRED ON HIP_ARCHITECTURES "${STRIX_HIP_ARCHS}")
        target_link_libraries(strix-hip-qwen35-pair PRIVATE strix_qwen35_hip_engine strix_device strix_deploy)
        target_include_directories(strix-hip-qwen35-pair PRIVATE src)
        add_executable(strix-hip-qwen35-spec apps/hip_qwen35_spec_main.hip)
        set_target_properties(strix-hip-qwen35-spec PROPERTIES HIP_STANDARD 20 HIP_STANDARD_REQUIRED ON HIP_ARCHITECTURES "${STRIX_HIP_ARCHS}")
        target_link_libraries(strix-hip-qwen35-spec PRIVATE strix_qwen35_hip_engine strix_spec strix_device)  # device product identity of the prefill regime
        # Measurement probe: IU4 decode projection split by output columns (run_cols) - bits vs the full launch, us per share.
        add_executable(strix-hip-dense-iu4-cols-probe tools/hip_dense_iu4_cols_probe.hip)
        set_target_properties(strix-hip-dense-iu4-cols-probe PROPERTIES HIP_STANDARD 20 HIP_STANDARD_REQUIRED ON HIP_ARCHITECTURES "${STRIX_HIP_ARCHS}")
        target_include_directories(strix-hip-dense-iu4-cols-probe PRIVATE src include)
        target_link_libraries(strix-hip-dense-iu4-cols-probe PRIVATE strix_hip_runtime strix_core)
        if(BUILD_TESTING)
            # Shared FAST policy dense-iu4a16-f16-v1 (IU4 wide prefill windows): decode bits + GEMM error
            add_executable(strix-hip-f16-dense-iu4-tests tests/hip_f16_dense_iu4_tests.hip)
            set_target_properties(strix-hip-f16-dense-iu4-tests PROPERTIES HIP_STANDARD 20 HIP_STANDARD_REQUIRED ON HIP_ARCHITECTURES "${STRIX_HIP_ARCHS}")
            target_link_libraries(strix-hip-f16-dense-iu4-tests PRIVATE strix_hip_runtime strix_core)
            target_include_directories(strix-hip-f16-dense-iu4-tests PRIVATE src)
            add_test(NAME strix-hip-f16-dense-iu4-tests COMMAND strix-hip-f16-dense-iu4-tests)
            add_executable(strix-hip-iu4a4-dense-tests tests/hip_iu4a4_dense_tests.hip)
            set_target_properties(strix-hip-iu4a4-dense-tests PROPERTIES HIP_STANDARD 20 HIP_STANDARD_REQUIRED ON HIP_ARCHITECTURES "${STRIX_HIP_ARCHS}")
            target_link_libraries(strix-hip-iu4a4-dense-tests PRIVATE strix_hip_runtime strix_core)
            target_include_directories(strix-hip-iu4a4-dense-tests PRIVATE src)
            add_test(NAME strix-hip-iu4a4-dense-tests COMMAND strix-hip-iu4a4-dense-tests)
            # A4W4 projection-call trait (one image per call, split outputs, BF16 rounding, fused gate) vs the class
            add_executable(strix-hip-iu4a4-projections-tests tests/hip_iu4a4_projections_tests.hip)
            set_target_properties(strix-hip-iu4a4-projections-tests PROPERTIES HIP_STANDARD 20 HIP_STANDARD_REQUIRED ON HIP_ARCHITECTURES "${STRIX_HIP_ARCHS}")
            target_link_libraries(strix-hip-iu4a4-projections-tests PRIVATE strix_hip_runtime strix_core)
            target_include_directories(strix-hip-iu4a4-projections-tests PRIVATE src include)
            add_test(NAME strix-hip-iu4a4-projections-tests COMMAND strix-hip-iu4a4-projections-tests)
            # Shared FAST wide-window attention (flash over the dense_decode BF16 cache) vs the decode form
            add_executable(strix-hip-dense-decode-flash-tests tests/hip_dense_decode_flash_tests.hip)
            set_target_properties(strix-hip-dense-decode-flash-tests PROPERTIES HIP_STANDARD 20 HIP_STANDARD_REQUIRED ON HIP_ARCHITECTURES "${STRIX_HIP_ARCHS}")
            target_include_directories(strix-hip-dense-decode-flash-tests PRIVATE src include)
            target_compile_options(strix-hip-dense-decode-flash-tests PRIVATE ${STRIX_HIP_EXACT_FP_OPTIONS})
            add_test(NAME strix-hip-dense-decode-flash-tests COMMAND strix-hip-dense-decode-flash-tests)
            # Shared FAST split-K decode attention (BF16 cache or its Int8G16 shadow) vs an FP64 host attention; BF16-master
            # shadow writer == the shared host reference byte for byte; rows of a window == one-row windows bit for bit
            add_executable(strix-hip-split-decode-tests tests/hip_split_decode_tests.hip)
            set_target_properties(strix-hip-split-decode-tests PROPERTIES HIP_STANDARD 20 HIP_STANDARD_REQUIRED ON HIP_ARCHITECTURES "${STRIX_HIP_ARCHS}")
            target_include_directories(strix-hip-split-decode-tests PRIVATE src include)
            add_test(NAME strix-hip-split-decode-tests COMMAND strix-hip-split-decode-tests)
            # Shared exact decode attention: every attend form == main's kernel as the engine builds it, bit for bit. The
            # frozen v0 TU always takes the engine's options; the forms are built with them and with the HIP default.
            set_source_files_properties(tests/hip_dense_decode_rows_v0.hip PROPERTIES COMPILE_OPTIONS "${STRIX_HIP_EXACT_FP_OPTIONS}")
            foreach(rows_test strix-hip-dense-decode-rows-tests strix-hip-dense-decode-rows-default-tests)
                add_executable(${rows_test} tests/hip_dense_decode_rows_tests.hip tests/hip_dense_decode_rows_v0.hip)
                set_target_properties(${rows_test} PROPERTIES HIP_STANDARD 20 HIP_STANDARD_REQUIRED ON HIP_ARCHITECTURES "${STRIX_HIP_ARCHS}")
                target_include_directories(${rows_test} PRIVATE src include)
                add_test(NAME ${rows_test} COMMAND ${rows_test})
            endforeach()
            target_compile_options(strix-hip-dense-decode-rows-tests PRIVATE ${STRIX_HIP_EXACT_FP_OPTIONS})
            # Shared exact sink attend on the row-share plan (packed rows, key lists): every form == the main schedule
            # bit for bit; --bench times the forms for a device table (no model).
            add_executable(strix-hip-dense-decode-sink-share-tests tests/hip_dense_decode_sink_share_tests.hip)
            set_target_properties(strix-hip-dense-decode-sink-share-tests PROPERTIES HIP_STANDARD 20 HIP_STANDARD_REQUIRED ON HIP_ARCHITECTURES "${STRIX_HIP_ARCHS}")
            target_include_directories(strix-hip-dense-decode-sink-share-tests PRIVATE src include)
            target_compile_options(strix-hip-dense-decode-sink-share-tests PRIVATE ${STRIX_HIP_EXACT_FP_OPTIONS})
            add_test(NAME strix-hip-dense-decode-sink-share-tests COMMAND strix-hip-dense-decode-sink-share-tests)
            # One-pass DFlash drafter top-k (one launch) == the staged chunks + merge + tail path bit for bit (ids, value
            # bits, ties, failure word) for k 1..kMaxTopK; --bench VOCAB ROWS K times both (no model).
            add_executable(strix-hip-dflash-topk-onepass-tests tests/hip_dflash_topk_onepass_tests.hip)
            set_target_properties(strix-hip-dflash-topk-onepass-tests PROPERTIES HIP_STANDARD 20 HIP_STANDARD_REQUIRED ON HIP_ARCHITECTURES "${STRIX_HIP_ARCHS}")
            target_include_directories(strix-hip-dflash-topk-onepass-tests PRIVATE src include)
            add_test(NAME strix-hip-dflash-topk-onepass-tests COMMAND strix-hip-dflash-topk-onepass-tests)
            # Shortlist head on the device (hot-row gather, fused score + top-k, segment merge) == the same functors
            # on the host bit for bit; --bench VOCAB HIDDEN ROWS K times the scalar reference form (no model).
            add_executable(strix-hip-dflash-shortlist-head-tests tests/hip_dflash_shortlist_head_tests.hip)
            set_target_properties(strix-hip-dflash-shortlist-head-tests PROPERTIES HIP_STANDARD 20 HIP_STANDARD_REQUIRED ON HIP_ARCHITECTURES "${STRIX_HIP_ARCHS}")
            target_include_directories(strix-hip-dflash-shortlist-head-tests PRIVATE src include)
            target_compile_options(strix-hip-dflash-shortlist-head-tests PRIVATE ${STRIX_HIP_EXACT_FP_OPTIONS})
            add_test(NAME strix-hip-dflash-shortlist-head-tests COMMAND strix-hip-dflash-shortlist-head-tests)
        endif()
        if(STRIX_CHECK_KERNEL_SCRATCH)
            strix_check_kernel_scratch(strix-hip-qwen35-decode)
            strix_check_kernel_scratch(strix-hip-qwen35-spec)
        endif()
    endif()
    if(BUILD_TESTING)
        # Same actual model/PLE/asset/replay setup as the decoder. External
        # references and the serial-oracle prefix diagnostic have separate
        # admission; neither establishes model fidelity or performance alone.
        add_executable(strix-hip-mtp-model-qualification
            apps/hip_decode_token_main.cpp tests/hip_mtp_model_qualification_main.cpp)
        target_compile_definitions(strix-hip-mtp-model-qualification PRIVATE
            STRIX_DECODE_ENTRY=strix_hip_decode_token_entry STRIX_MTP_MODEL_QUALIFICATION_RUNNER=1)
        target_include_directories(strix-hip-mtp-model-qualification PRIVATE "${CMAKE_CURRENT_BINARY_DIR}/generated")
        # Same link closure as strix-hip-decode-token: the runner compiles the same main.
        target_link_libraries(strix-hip-mtp-model-qualification PRIVATE
            strix_hip_runtime strix_lockstep strix_mtp_projection_component_fixtures strix_serve strix_serve_json strix_assets
            strix_qwen_model_description strix_device_profile strix_native_batch_owner
            strix_spec_dflash_post_mix_hip strix_hip_rot_lut)
        # Large state snapshots are diagnostic-only. Prefer the system SHA-256
        # provider when available; the portable digest remains the fallback.
        find_package(OpenSSL QUIET COMPONENTS Crypto)
        if(TARGET OpenSSL::Crypto)
            target_link_libraries(strix-hip-mtp-model-qualification PRIVATE OpenSSL::Crypto)
            target_compile_definitions(strix-hip-mtp-model-qualification PRIVATE STRIX_PREFIX_GATE_OPENSSL_SHA256=1)
        endif()
        target_compile_options(strix-hip-mtp-model-qualification PRIVATE
            "SHELL:-include \"${CMAKE_CURRENT_SOURCE_DIR}/include/strix/hip_runtime_telemetry.hpp\"")
        strix_target_warnings(strix-hip-mtp-model-qualification)
        add_executable(strix-hip-mtp-qualification-reference-tests tests/hip_mtp_qualification_reference_tests.hip)
        target_link_libraries(strix-hip-mtp-qualification-reference-tests PRIVATE
            strix_hip_runtime strix_mtp_projection_component_fixtures strix_serve strix_assets)
        set_target_properties(strix-hip-mtp-qualification-reference-tests PROPERTIES
            HIP_STANDARD 20 HIP_STANDARD_REQUIRED ON HIP_ARCHITECTURES "${STRIX_HIP_ARCHS}")
        strix_target_warnings(strix-hip-mtp-qualification-reference-tests)
        add_test(NAME strix-hip-mtp-qualification-reference-tests COMMAND strix-hip-mtp-qualification-reference-tests)
    endif()
    if(BUILD_TESTING)
        add_test(NAME strix-virtual-q8-gdn-output-cli-tests
            COMMAND ${CMAKE_COMMAND} -DBINARY=$<TARGET_FILE:strix-hip-decode-token>
            -P ${CMAKE_CURRENT_SOURCE_DIR}/tests/check_virtual_q8_gdn_output_cli.cmake)
        add_test(NAME strix-virtual-q8-cli-duplicate-tests
            COMMAND ${CMAKE_COMMAND} -DBINARY=$<TARGET_FILE:strix-hip-decode-token>
            -P ${CMAKE_CURRENT_SOURCE_DIR}/tests/check_virtual_q8_cli.cmake)
    endif()
    target_link_libraries(
        strix-hip-model-residency
        PRIVATE strix_hip_runtime
    )
    strix_target_warnings(
        strix-hip-model-residency
    )
    target_link_libraries(
        strix-hip-runtime-allocator
        PRIVATE strix_hip_runtime
    )
    strix_target_warnings(strix-hip-runtime-allocator)

    if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
        add_executable(strix-direct-gpu-commission
            lab/direct_gpu_stream/commission_main.hip
            lab/direct_gpu_stream/bounded_tcp_control.cpp)
        set_target_properties(strix-direct-gpu-commission PROPERTIES
            HIP_STANDARD 20 HIP_STANDARD_REQUIRED ON HIP_ARCHITECTURES "${STRIX_HIP_ARCHS}")
        target_link_libraries(strix-direct-gpu-commission PRIVATE strix_hip_runtime)
        strix_target_warnings(strix-direct-gpu-commission)
    endif()

    if(BUILD_TESTING)
        add_executable(
            strix-hip-runtime-launchers-tests
            tests/hip_runtime_launchers_tests.hip
        )
        set_target_properties(
            strix-hip-runtime-launchers-tests
            PROPERTIES
            HIP_STANDARD 20
            HIP_STANDARD_REQUIRED ON
            HIP_ARCHITECTURES "${STRIX_HIP_ARCHS}"
        )
        target_link_libraries(
            strix-hip-runtime-launchers-tests
            PRIVATE strix_hip_runtime
        )
        strix_target_warnings(
            strix-hip-runtime-launchers-tests
        )
        add_test(
            NAME strix-hip-runtime-launchers-tests
            COMMAND strix-hip-runtime-launchers-tests
        )

        add_executable(
            strix-hip-moe-route-launcher-tests
            tests/hip_moe_route_launcher_tests.hip
        )
        set_target_properties(
            strix-hip-moe-route-launcher-tests
            PROPERTIES
            HIP_STANDARD 20
            HIP_STANDARD_REQUIRED ON
            HIP_ARCHITECTURES "${STRIX_HIP_ARCHS}"
        )
        target_link_libraries(
            strix-hip-moe-route-launcher-tests
            PRIVATE strix_hip_runtime
        )
        strix_target_warnings(
            strix-hip-moe-route-launcher-tests
        )
        add_test(
            NAME strix-hip-moe-route-launcher-tests
            COMMAND strix-hip-moe-route-launcher-tests
        )

        add_executable(
            strix-hip-embedding-launcher-tests
            tests/hip_embedding_launcher_tests.hip
        )
        add_executable(strix-hip-graph-inputs-tests tests/hip_graph_inputs_tests.hip)
        add_executable(strix-hip-integer-projection-runtime-tests tests/hip_integer_projection_runtime_tests.hip)
        # Raw embedding row gather (host ids / device id, FP32 / BF16 out) vs the shared host dequantizer.
        add_executable(strix-hip-embedding-rows-tests tests/hip_embedding_rows_tests.hip)
        set_target_properties(strix-hip-embedding-rows-tests PROPERTIES
            HIP_STANDARD 20 HIP_STANDARD_REQUIRED ON HIP_ARCHITECTURES "${STRIX_HIP_ARCHS}")
        target_link_libraries(strix-hip-embedding-rows-tests PRIVATE strix_hip_runtime strix_weight_archive)
        strix_target_warnings(strix-hip-embedding-rows-tests)
        add_test(NAME strix-hip-embedding-rows-tests COMMAND strix-hip-embedding-rows-tests)
        set_tests_properties(strix-hip-embedding-rows-tests PROPERTIES SKIP_RETURN_CODE 77)
        # Dense rows (head family F32 / BF16 weights), shared RoPE and gated elementwise ops vs their host references.
        add_executable(strix-hip-ops-dense-rows-tests tests/hip_ops_dense_rows_tests.hip)
        set_target_properties(strix-hip-ops-dense-rows-tests PROPERTIES
            HIP_STANDARD 20 HIP_STANDARD_REQUIRED ON HIP_ARCHITECTURES "${STRIX_HIP_ARCHS}")
        target_include_directories(strix-hip-ops-dense-rows-tests PRIVATE include src)
        target_compile_options(strix-hip-ops-dense-rows-tests PRIVATE -fno-fast-math -ffp-contract=off)
        target_link_libraries(strix-hip-ops-dense-rows-tests PRIVATE strix_hip_runtime)
        strix_target_warnings(strix-hip-ops-dense-rows-tests)
        add_test(NAME strix-hip-ops-dense-rows-tests COMMAND strix-hip-ops-dense-rows-tests)
        set_tests_properties(strix-hip-ops-dense-rows-tests PROPERTIES SKIP_RETURN_CODE 77)
        # Wave form of launch_hip_dense_rows rows 1 == block form, batched rmsnorm_row == loop form (bitwise); timing printed.
        add_executable(strix-hip-dense-rows-wave-tests tests/hip_dense_rows_wave_tests.hip)
        set_target_properties(strix-hip-dense-rows-wave-tests PROPERTIES
            HIP_STANDARD 20 HIP_STANDARD_REQUIRED ON HIP_ARCHITECTURES "${STRIX_HIP_ARCHS}")
        target_include_directories(strix-hip-dense-rows-wave-tests PRIVATE include src)
        target_link_libraries(strix-hip-dense-rows-wave-tests PRIVATE strix_hip_runtime)
        strix_target_warnings(strix-hip-dense-rows-wave-tests)
        add_test(NAME strix-hip-dense-rows-wave-tests COMMAND strix-hip-dense-rows-wave-tests)
        set_tests_properties(strix-hip-dense-rows-wave-tests PROPERTIES SKIP_RETURN_CODE 77)
        # Rows tile and grouped rows of launch_hip_dense_rows == one single-row launch per row / group (bitwise); timing printed.
        add_executable(strix-hip-dense-rows-tile-tests tests/hip_dense_rows_tile_tests.hip)
        set_target_properties(strix-hip-dense-rows-tile-tests PROPERTIES
            HIP_STANDARD 20 HIP_STANDARD_REQUIRED ON HIP_ARCHITECTURES "${STRIX_HIP_ARCHS}")
        target_include_directories(strix-hip-dense-rows-tile-tests PRIVATE include src)
        target_link_libraries(strix-hip-dense-rows-tile-tests PRIVATE strix_hip_runtime)
        strix_target_warnings(strix-hip-dense-rows-tile-tests)
        add_test(NAME strix-hip-dense-rows-tile-tests COMMAND strix-hip-dense-rows-tile-tests)
        set_tests_properties(strix-hip-dense-rows-tile-tests PROPERTIES SKIP_RETURN_CODE 77)
        # Shared cache-row writer (attn_core/cache_rows.hpp) vs the host reference, test geometries.
        add_executable(strix-hip-cache-rows-tests tests/hip_cache_rows_tests.hip)
        set_target_properties(strix-hip-cache-rows-tests PROPERTIES HIP_STANDARD 20 HIP_STANDARD_REQUIRED ON HIP_ARCHITECTURES "${STRIX_HIP_ARCHS}")
        target_include_directories(strix-hip-cache-rows-tests PRIVATE ${CMAKE_SOURCE_DIR}/include ${CMAKE_SOURCE_DIR}/src)
        target_compile_options(strix-hip-cache-rows-tests PRIVATE ${STRIX_HIP_WAVE32_FLAG} -fno-fast-math -ffp-contract=off)
        strix_target_warnings(strix-hip-cache-rows-tests)
        add_test(NAME strix-hip-cache-rows-tests COMMAND strix-hip-cache-rows-tests)
        # Decode lanes of the prepared BF16 flash == one append per lane, bitwise (outputs, caches, failure word).
        add_executable(strix-hip-prepared-bf16-lanes-tests tests/hip_prepared_bf16_lanes_tests.hip)
        set_target_properties(strix-hip-prepared-bf16-lanes-tests PROPERTIES HIP_STANDARD 20 HIP_STANDARD_REQUIRED ON HIP_ARCHITECTURES "${STRIX_HIP_ARCHS}")
        target_include_directories(strix-hip-prepared-bf16-lanes-tests PRIVATE ${CMAKE_SOURCE_DIR}/include ${CMAKE_SOURCE_DIR}/src)
        target_compile_options(strix-hip-prepared-bf16-lanes-tests PRIVATE ${STRIX_HIP_WAVE32_FLAG} -fno-fast-math -ffp-contract=off)
        strix_target_warnings(strix-hip-prepared-bf16-lanes-tests)
        add_test(NAME strix-hip-prepared-bf16-lanes-tests COMMAND strix-hip-prepared-bf16-lanes-tests)
        set_tests_properties(strix-hip-prepared-bf16-lanes-tests PROPERTIES SKIP_RETURN_CODE 77)
        # TURBO prefill attention port vs the incumbent prefill flash (bounded difference, same KV, failure 0).
        add_executable(strix-hip-bf16-relative-bias-prefill-tests tests/hip_bf16_relative_bias_prefill_tests.hip)
        set_target_properties(strix-hip-bf16-relative-bias-prefill-tests PROPERTIES HIP_STANDARD 20 HIP_STANDARD_REQUIRED ON HIP_ARCHITECTURES "${STRIX_HIP_ARCHS}")
        target_include_directories(strix-hip-bf16-relative-bias-prefill-tests PRIVATE ${CMAKE_SOURCE_DIR}/include ${CMAKE_SOURCE_DIR}/src)
        target_compile_options(strix-hip-bf16-relative-bias-prefill-tests PRIVATE ${STRIX_HIP_WAVE32_FLAG} -fno-fast-math -ffp-contract=off)
        strix_target_warnings(strix-hip-bf16-relative-bias-prefill-tests)
        add_test(NAME strix-hip-bf16-relative-bias-prefill-tests COMMAND strix-hip-bf16-relative-bias-prefill-tests)
        set_tests_properties(strix-hip-bf16-relative-bias-prefill-tests PROPERTIES SKIP_RETURN_CODE 77)
        add_executable(strix-hip-serial-graph-tests tests/hip_serial_graph_tests.hip)
        set_target_properties(strix-hip-serial-graph-tests PROPERTIES
            HIP_STANDARD 20 HIP_STANDARD_REQUIRED ON HIP_ARCHITECTURES "${STRIX_HIP_ARCHS}")
        target_link_libraries(strix-hip-serial-graph-tests PRIVATE strix_hip_runtime)
        strix_target_warnings(strix-hip-serial-graph-tests)
        add_test(NAME strix-hip-serial-graph-tests COMMAND strix-hip-serial-graph-tests)
        set_tests_properties(strix-hip-serial-graph-tests PROPERTIES SKIP_RETURN_CODE 77)
        set_target_properties(strix-hip-integer-projection-runtime-tests PROPERTIES
            HIP_STANDARD 20 HIP_STANDARD_REQUIRED ON HIP_ARCHITECTURES "${STRIX_HIP_ARCHS}")
        target_link_libraries(strix-hip-integer-projection-runtime-tests PRIVATE strix_hip_runtime)
        target_compile_options(strix-hip-integer-projection-runtime-tests PRIVATE -ffp-contract=off)
        strix_target_warnings(strix-hip-integer-projection-runtime-tests)
        add_test(NAME strix-hip-integer-projection-runtime-tests COMMAND strix-hip-integer-projection-runtime-tests)
        set_tests_properties(strix-hip-integer-projection-runtime-tests PROPERTIES SKIP_RETURN_CODE 77)
        add_executable(strix-hip-direct-transport-gpu-export-tests tests/hip_direct_transport_gpu_export_tests.cpp)
        add_executable(strix-hip-direct-gpu-pool-allocator-tests tests/hip_direct_gpu_pool_allocator_tests.cpp)
        add_executable(strix-hip-direct-gpu-stream-gpu-tests tests/hip_direct_gpu_stream_gpu_tests.cpp)
        target_link_libraries(strix-hip-direct-gpu-stream-gpu-tests PRIVATE strix_hip_runtime)
        strix_target_warnings(strix-hip-direct-gpu-stream-gpu-tests)
        add_test(NAME strix-hip-direct-gpu-stream-gpu-tests COMMAND strix-hip-direct-gpu-stream-gpu-tests)
        target_link_libraries(strix-hip-direct-gpu-pool-allocator-tests PRIVATE strix_hip_runtime)
        strix_target_warnings(strix-hip-direct-gpu-pool-allocator-tests)
        add_test(NAME strix-hip-direct-gpu-pool-allocator-tests COMMAND strix-hip-direct-gpu-pool-allocator-tests)
        add_executable(strix-hip-launch-context-tests tests/hip_launch_context_tests.cpp)
        target_link_libraries(strix-hip-launch-context-tests PRIVATE strix_hip_runtime)
        strix_target_warnings(strix-hip-launch-context-tests)
        add_test(NAME strix-hip-launch-context-tests COMMAND strix-hip-launch-context-tests)
        target_link_libraries(strix-hip-direct-transport-gpu-export-tests PRIVATE strix_hip_runtime)
        strix_target_warnings(strix-hip-direct-transport-gpu-export-tests)
        add_test(NAME strix-hip-direct-transport-gpu-export-tests COMMAND strix-hip-direct-transport-gpu-export-tests)
        add_executable(strix-hip-graph-attention-state-tests tests/hip_graph_attention_state_tests.hip)
        set_target_properties(strix-hip-graph-attention-state-tests PROPERTIES
            HIP_STANDARD 20 HIP_STANDARD_REQUIRED ON HIP_ARCHITECTURES "${STRIX_HIP_ARCHS}")
        target_link_libraries(strix-hip-graph-attention-state-tests PRIVATE strix_hip_runtime)
        strix_target_warnings(strix-hip-graph-attention-state-tests)
        add_test(NAME strix-hip-graph-attention-state-tests COMMAND strix-hip-graph-attention-state-tests)
        set_target_properties(strix-hip-graph-inputs-tests PROPERTIES
            HIP_STANDARD 20 HIP_STANDARD_REQUIRED ON HIP_ARCHITECTURES "${STRIX_HIP_ARCHS}")
        target_link_libraries(strix-hip-graph-inputs-tests PRIVATE strix_hip_runtime)
        strix_target_warnings(strix-hip-graph-inputs-tests)
        add_test(NAME strix-hip-graph-inputs-tests COMMAND strix-hip-graph-inputs-tests)
        set_target_properties(
            strix-hip-embedding-launcher-tests
            PROPERTIES
            HIP_STANDARD 20
            HIP_STANDARD_REQUIRED ON
            HIP_ARCHITECTURES "${STRIX_HIP_ARCHS}"
        )
        target_link_libraries(
            strix-hip-embedding-launcher-tests
            PRIVATE strix_hip_runtime
        )
        strix_target_warnings(
            strix-hip-embedding-launcher-tests
        )
        add_test(
            NAME strix-hip-embedding-launcher-tests
            COMMAND strix-hip-embedding-launcher-tests
        )

        add_test(NAME strix-lane-chain-cli-tests COMMAND ${CMAKE_COMMAND} -DAPP=$<TARGET_FILE:strix-hip-decode-token> -P ${CMAKE_CURRENT_SOURCE_DIR}/tests/check_lane_chain_cli.cmake)
        add_test(NAME strix-hip-lane-chain-hyper-integration-tests COMMAND strix-hip-hyper-mix-launcher-tests lane-chain)
        add_test(NAME strix-hip-hc-next-tile-integration-tests COMMAND strix-hip-hyper-mix-launcher-tests next-tile)
        add_executable(strix-hip-hc-projection-next-tile-tests tests/hip_hc_projection_next_tile_tests.hip)
        set_target_properties(strix-hip-hc-projection-next-tile-tests PROPERTIES HIP_STANDARD 20 HIP_STANDARD_REQUIRED ON HIP_ARCHITECTURES "${STRIX_HIP_ARCHS}")
        target_link_libraries(strix-hip-hc-projection-next-tile-tests PRIVATE strix_hip_runtime)
        strix_target_warnings(strix-hip-hc-projection-next-tile-tests)
        add_test(NAME strix-hip-hc-projection-next-tile-tests COMMAND strix-hip-hc-projection-next-tile-tests)
        add_executable(strix-hip-lane-chain-hyper-output-tests tests/hip_lane_chain_hyper_output_tests.hip)
        set_target_properties(strix-hip-lane-chain-hyper-output-tests PROPERTIES HIP_STANDARD 20 HIP_STANDARD_REQUIRED ON HIP_ARCHITECTURES "${STRIX_HIP_ARCHS}")
        target_link_libraries(strix-hip-lane-chain-hyper-output-tests PRIVATE strix_hip_runtime)
        strix_target_warnings(strix-hip-lane-chain-hyper-output-tests)
        add_test(NAME strix-hip-lane-chain-hyper-output-tests COMMAND strix-hip-lane-chain-hyper-output-tests)
        add_executable(strix-hip-hc-wide-rows-tests tests/hip_hc_wide_rows_tests.hip)
        set_target_properties(strix-hip-hc-wide-rows-tests PROPERTIES HIP_STANDARD 20 HIP_STANDARD_REQUIRED ON HIP_ARCHITECTURES "${STRIX_HIP_ARCHS}")
        target_link_libraries(strix-hip-hc-wide-rows-tests PRIVATE strix_hip_runtime)
        target_include_directories(strix-hip-hc-wide-rows-tests PRIVATE src)
        strix_target_warnings(strix-hip-hc-wide-rows-tests)
        add_test(NAME strix-hip-hc-wide-rows-tests COMMAND strix-hip-hc-wide-rows-tests)
        add_test(NAME strix-hip-hc-down-i8-tests COMMAND strix-hip-hc-wide-rows-tests --down-i8)
        add_test(NAME strix-hip-hc-recompute-norm-tests COMMAND strix-hip-hc-wide-rows-tests --recompute-norm)
        set_tests_properties(strix-hip-hc-recompute-norm-tests PROPERTIES
            ENVIRONMENT "STRIX_QPF2K_HC_CHECK=0;STRIX_QPF2K_HC_UPCOPY=0;STRIX_HC_WIDE2_OUTPUT_ROWS=32")
        add_test(NAME strix-hip-hc-recompute-mirror-tests COMMAND strix-hip-hc-wide-rows-tests --recompute-norm)
        set_tests_properties(strix-hip-hc-recompute-mirror-tests PROPERTIES
            ENVIRONMENT "STRIX_QPF2K_HC_CHECK=0;STRIX_QPF2K_HC_UPCOPY=0;STRIX_HC_WIDE2_OUTPUT_ROWS=32;STRIX_HC_RECOMPUTE_STREAM_STRIDE=20480")
        add_test(NAME strix-hip-hc-prompt-recompute-tests COMMAND strix-hip-hc-wide-rows-tests --prompt-recompute)
        set_tests_properties(strix-hip-hc-prompt-recompute-tests PROPERTIES
            ENVIRONMENT "STRIX_QPF2K_HC_CHECK=0;STRIX_QPF2K_HC_UPCOPY=0;STRIX_QPF2K_HC_PROJ_TILE=64")
        add_test(NAME strix-hip-hc-out16-tests COMMAND strix-hip-hc-wide-rows-tests)
        set_tests_properties(strix-hip-hc-out16-tests PROPERTIES ENVIRONMENT "STRIX_PREFILL_EXACT_FP16=0;STRIX_PREFILL_HC_OUTPUT_WMMA=1;STRIX_HCW_OUTPUT=1;STRIX_HC_OUT16_FIXTURES_ONLY=1;STRIX_QPF2K_HC=1;STRIX_QPF2K_HC_LOWBAND=3")
        add_executable(strix-hip-parallel-hyper-projection-tests tests/hip_parallel_hyper_projection_tests.hip)
        set_target_properties(strix-hip-parallel-hyper-projection-tests PROPERTIES HIP_STANDARD 20 HIP_STANDARD_REQUIRED ON HIP_ARCHITECTURES "${STRIX_HIP_ARCHS}")
        target_link_libraries(strix-hip-parallel-hyper-projection-tests PRIVATE strix_hip_runtime)
        strix_target_warnings(strix-hip-parallel-hyper-projection-tests)
        add_test(NAME strix-hip-parallel-hyper-projection-tests COMMAND strix-hip-parallel-hyper-projection-tests)
        add_executable(strix-hip-splitk-hyper-integration-tests tests/hip_splitk_hyper_integration_tests.cpp)
        target_link_libraries(strix-hip-splitk-hyper-integration-tests PRIVATE strix_hip_runtime)
        strix_target_warnings(strix-hip-splitk-hyper-integration-tests)
        add_test(NAME strix-hip-splitk-hyper-integration-tests COMMAND strix-hip-splitk-hyper-integration-tests)
        add_executable(strix-hip-hc-deferred-norm-tests tests/hip_hc_deferred_norm_tests.hip)
        target_link_libraries(strix-hip-hc-deferred-norm-tests PRIVATE strix_hip_runtime strix_q4k_a8_contract)
        set_target_properties(strix-hip-hc-deferred-norm-tests PROPERTIES HIP_STANDARD 20 HIP_STANDARD_REQUIRED ON HIP_ARCHITECTURES "${STRIX_HIP_ARCHS}")
        target_compile_options(strix-hip-hc-deferred-norm-tests PRIVATE ${STRIX_HIP_WAVE32_FLAG} -fno-fast-math -ffp-contract=off -fhip-fp32-correctly-rounded-divide-sqrt -fdenormal-fp-math=ieee)
        strix_target_warnings(strix-hip-hc-deferred-norm-tests)
        add_test(NAME strix-hip-hc-deferred-norm-tests COMMAND strix-hip-hc-deferred-norm-tests)

        add_executable(strix-hip-moe-wave-rows-probe-tests tests/hip_moe_wave_rows_probe_tests.hip)
        set_target_properties(strix-hip-moe-wave-rows-probe-tests PROPERTIES HIP_STANDARD 20 HIP_STANDARD_REQUIRED ON HIP_ARCHITECTURES "${STRIX_HIP_ARCHS}")
        target_link_libraries(strix-hip-moe-wave-rows-probe-tests PRIVATE strix_hip_runtime)
        strix_target_warnings(strix-hip-moe-wave-rows-probe-tests)
        add_test(NAME strix-hip-moe-wave-rows-probe-tests COMMAND strix-hip-moe-wave-rows-probe-tests)
        # Grouped rot-lut rows (moe_core/hip_moe_rot_lut_rows.inc): a window or cohort step against the plain step of
        # every row, byte for byte, on random banks (device test).
        add_executable(strix-hip-moe-rot-lut-rows-probe-tests tests/hip_moe_rot_lut_rows_probe_tests.hip)
        set_target_properties(strix-hip-moe-rot-lut-rows-probe-tests PROPERTIES HIP_STANDARD 20 HIP_STANDARD_REQUIRED ON HIP_ARCHITECTURES "${STRIX_HIP_ARCHS}")
        target_link_libraries(strix-hip-moe-rot-lut-rows-probe-tests PRIVATE strix_hip_runtime)
        strix_target_warnings(strix-hip-moe-rot-lut-rows-probe-tests)
        add_test(NAME strix-hip-moe-rot-lut-rows-probe-tests COMMAND strix-hip-moe-rot-lut-rows-probe-tests)
        add_executable(strix-hip-lane-chain-hyper-projection-tests tests/hip_lane_chain_hyper_projection_tests.hip)
        set_target_properties(strix-hip-lane-chain-hyper-projection-tests PROPERTIES HIP_STANDARD 20 HIP_STANDARD_REQUIRED ON HIP_ARCHITECTURES "${STRIX_HIP_ARCHS}")
        target_link_libraries(strix-hip-lane-chain-hyper-projection-tests PRIVATE strix_hip_runtime)
        strix_target_warnings(strix-hip-lane-chain-hyper-projection-tests)
        add_test(NAME strix-hip-lane-chain-hyper-projection-tests COMMAND strix-hip-lane-chain-hyper-projection-tests)
        add_library(strix_hc_repacked_diagnostic STATIC tools/bench/hip/hip_hc_repacked_diagnostic.hip)
        target_include_directories(strix_hc_repacked_diagnostic PUBLIC include)
        set_target_properties(strix_hc_repacked_diagnostic PROPERTIES HIP_STANDARD 20 HIP_STANDARD_REQUIRED ON HIP_ARCHITECTURES "${STRIX_HIP_ARCHS}")
        target_link_libraries(strix_hc_repacked_diagnostic PUBLIC strix_core "${STRIX_HIP_RUNTIME_LIBRARY}")
        strix_target_warnings(strix_hc_repacked_diagnostic)
        add_executable(strix-hip-repacked-hyper-projection-tests tests/hip_repacked_hyper_projection_tests.hip)
        set_target_properties(strix-hip-repacked-hyper-projection-tests PROPERTIES HIP_STANDARD 20 HIP_STANDARD_REQUIRED ON HIP_ARCHITECTURES "${STRIX_HIP_ARCHS}")
        target_link_libraries(strix-hip-repacked-hyper-projection-tests PRIVATE strix_hip_runtime strix_hc_repacked_down_pack strix_hc_repacked_diagnostic)
        strix_target_warnings(strix-hip-repacked-hyper-projection-tests)
        # Always build the diagnostic binary; only an externally admitted subset
        # registers its research test. CTest receives the cache value explicitly,
        # independent of the parent environment stripped by native workers.
        if(NOT "${STRIX_HC_REPACKED_ADMITTED_SCHEDULES}" STREQUAL "")
            add_test(NAME strix-hip-repacked-hyper-projection-tests COMMAND strix-hip-repacked-hyper-projection-tests)
            set_tests_properties(strix-hip-repacked-hyper-projection-tests PROPERTIES
                ENVIRONMENT "STRIX_HC_REPACKED_ADMITTED_SCHEDULES=${STRIX_HC_REPACKED_ADMITTED_SCHEDULES}"
                LABELS "research;externally-admitted-hc")
            message(STATUS "HC repacked research CTest registered for externally admitted schedules: ${STRIX_HC_REPACKED_ADMITTED_SCHEDULES}")
        else()
            message(STATUS "HC repacked research CTest NOT registered: no schedules externally admitted; binary and portable pack contracts remain built")
        endif()
        add_executable(
            strix-hip-hyper-mix-launcher-tests
            tests/hip_hyper_mix_launcher_tests.hip
        )
        set_target_properties(
            strix-hip-hyper-mix-launcher-tests
            PROPERTIES
            HIP_STANDARD 20
            HIP_STANDARD_REQUIRED ON
            HIP_ARCHITECTURES "${STRIX_HIP_ARCHS}"
        )
        target_link_libraries(
            strix-hip-hyper-mix-launcher-tests
            PRIVATE strix_hip_runtime
        )
        strix_target_warnings(
            strix-hip-hyper-mix-launcher-tests
        )
        add_test(
            NAME strix-hip-hyper-mix-launcher-tests
            COMMAND strix-hip-hyper-mix-launcher-tests
        )
        add_test(NAME strix-hip-hyper-row-prefetch-tests
                 COMMAND strix-hip-hyper-mix-launcher-tests prefetch)
        add_test(NAME strix-hip-hyper-output-prefetch-tests
                 COMMAND strix-hip-hyper-mix-launcher-tests output-prefetch)

        if(STRIX_ENABLE_EXPERIMENTAL_Q4K_A8_RUNTIME)
            if(UNIX)
                add_executable(strix-http-batch-session-tests tests/hip_http_batch_session_tests.cpp)
                target_compile_definitions(strix-http-batch-session-tests PRIVATE STRIX_HAS_EXPERIMENTAL_Q4K_A8_RUNTIME=1)
                target_link_libraries(strix-http-batch-session-tests PRIVATE strix_hip_runtime strix_serve)
                strix_target_warnings(strix-http-batch-session-tests)
                add_test(NAME strix-http-batch-session-tests COMMAND strix-http-batch-session-tests)
                add_test(NAME strix-http-moe-expansion-tests COMMAND strix-http-batch-session-tests --moe-expansion)
                set_tests_properties(strix-http-moe-expansion-tests PROPERTIES LABELS "cpu" TIMEOUT 30)
                set_tests_properties(strix-http-batch-session-tests PROPERTIES LABELS "cpu" RUN_SERIAL TRUE TIMEOUT 30)
            endif()
            add_executable(strix-qwen-yarn-host-compile-tests tests/qwen_yarn_host_compile_tests.cpp)
            target_compile_definitions(strix-qwen-yarn-host-compile-tests PRIVATE STRIX_HAS_EXPERIMENTAL_Q4K_A8_RUNTIME=1)
            target_link_libraries(strix-qwen-yarn-host-compile-tests PRIVATE strix_hip_runtime strix_serve)
            strix_target_warnings(strix-qwen-yarn-host-compile-tests)
            add_test(NAME strix-qwen-yarn-host-compile-tests COMMAND strix-qwen-yarn-host-compile-tests)
            set_tests_properties(strix-qwen-yarn-host-compile-tests PROPERTIES LABELS "cpu" RUN_SERIAL TRUE TIMEOUT 180)
        endif()

        add_executable(
            strix-hip-launcher-catalog-tests
            tests/hip_launcher_catalog_tests.cpp
        )
        target_link_libraries(
            strix-hip-launcher-catalog-tests
            PRIVATE strix_hip_runtime
        )
        strix_target_warnings(
            strix-hip-launcher-catalog-tests
        )
        add_test(
            NAME strix-hip-launcher-catalog-tests
            COMMAND strix-hip-launcher-catalog-tests
        )

        add_executable(
            strix-hip-lm-head-launcher-tests
            tests/hip_lm_head_launcher_tests.hip
        )
        set_target_properties(
            strix-hip-lm-head-launcher-tests
            PROPERTIES
            HIP_STANDARD 20
            HIP_STANDARD_REQUIRED ON
            HIP_ARCHITECTURES "${STRIX_HIP_ARCHS}"
        )
        target_link_libraries(
            strix-hip-lm-head-launcher-tests
            PRIVATE strix_hip_runtime
        )
        strix_target_warnings(
            strix-hip-lm-head-launcher-tests
        )
        add_test(
            NAME strix-hip-lm-head-launcher-tests
            COMMAND strix-hip-lm-head-launcher-tests
        )

        add_executable(
            strix-hip-shared-expert-launcher-tests
            tests/hip_shared_expert_launcher_tests.hip
        )
        set_target_properties(
            strix-hip-shared-expert-launcher-tests
            PROPERTIES
            HIP_STANDARD 20
            HIP_STANDARD_REQUIRED ON
            HIP_ARCHITECTURES "${STRIX_HIP_ARCHS}"
        )
        target_link_libraries(
            strix-hip-shared-expert-launcher-tests
            PRIVATE strix_hip_runtime
        )
        strix_target_warnings(
            strix-hip-shared-expert-launcher-tests
        )
        add_test(
            NAME strix-hip-shared-expert-launcher-tests
            COMMAND strix-hip-shared-expert-launcher-tests
        )

        add_executable(strix-hip-shared-fused-gateup-probe tests/hip_shared_fused_gateup_probe.hip)
        set_target_properties(strix-hip-shared-fused-gateup-probe PROPERTIES HIP_STANDARD 20 HIP_STANDARD_REQUIRED ON
            HIP_ARCHITECTURES "${STRIX_HIP_ARCHS}")
        target_link_libraries(strix-hip-shared-fused-gateup-probe PRIVATE strix_hip_runtime)
        strix_target_warnings(strix-hip-shared-fused-gateup-probe)

        add_executable(strix-hip-shared-known-window-rows-tests tests/hip_shared_known_window_rows_tests.hip)
        set_target_properties(strix-hip-shared-known-window-rows-tests PROPERTIES
            HIP_STANDARD 20 HIP_STANDARD_REQUIRED ON HIP_ARCHITECTURES "${STRIX_HIP_ARCHS}")
        target_link_libraries(strix-hip-shared-known-window-rows-tests PRIVATE strix_hip_runtime)
        target_compile_options(strix-hip-shared-known-window-rows-tests PRIVATE
            ${STRIX_HIP_WAVE32_FLAG} -fno-fast-math -ffp-contract=off -fdenormal-fp-math=ieee)
        strix_target_warnings(strix-hip-shared-known-window-rows-tests)
        foreach(rows 4 8)
            foreach(prefetch 0 1)
                add_test(NAME strix-hip-shared-known-window-rows-${rows}-prefetch-${prefetch}
                    COMMAND strix-hip-shared-known-window-rows-tests ${rows} ${prefetch})
            endforeach()
        endforeach()

        # The shared pre byte matrix as subsets with their own TIMEOUT (names / rows / timeouts:
        # tests/shared_pre_case_select.hpp, checked by strix-shared-pre-case-select-tests); one progress line per case.
        foreach(subset_timeout short:150 mid:150 wide:150 r8192:300)
            string(REPLACE ":" ";" subset_pair "${subset_timeout}")
            list(GET subset_pair 0 subset)
            list(GET subset_pair 1 timeout)
            add_test(NAME strix-hip-shared-pre-fixtures-${subset} COMMAND strix-hip-shared-known-window-rows-tests ${subset})
            set_tests_properties(strix-hip-shared-pre-fixtures-${subset} PROPERTIES
                ENVIRONMENT "STRIX_SHARED_PRE_FIXTURES_ONLY=1" TIMEOUT ${timeout})
        endforeach()

        add_executable(strix-hip-gdn-retained-window-tests tests/hip_gdn_retained_window_tests.hip)
        set_target_properties(strix-hip-gdn-retained-window-tests PROPERTIES
            HIP_STANDARD 20 HIP_STANDARD_REQUIRED ON HIP_ARCHITECTURES "${STRIX_HIP_ARCHS}")
        target_link_libraries(strix-hip-gdn-retained-window-tests PRIVATE strix_hip_runtime)
        target_compile_definitions(strix-hip-gdn-retained-window-tests PRIVATE STRIX_BUILD_KNOWN_WINDOW_DIAGNOSTIC=1)
        target_compile_options(strix-hip-gdn-retained-window-tests PRIVATE
            ${STRIX_HIP_WAVE32_FLAG} -fno-fast-math -ffp-contract=off -fdenormal-fp-math=ieee)
        strix_target_warnings(strix-hip-gdn-retained-window-tests)
        add_test(NAME strix-hip-gdn-retained-window-tests COMMAND strix-hip-gdn-retained-window-tests)

        # Rollback replay of the qwen35 HIP engine: in-place replay of k rows (chunked cols core + rows tail) == the
        # out-of-place verify window of k rows (rows_kernel), state / outputs / conv history bitwise, k = 1..16.
        add_executable(strix-hip-gdn-dims-replay-tests tests/hip_gdn_dims_replay_tests.hip)
        set_target_properties(strix-hip-gdn-dims-replay-tests PROPERTIES
            HIP_STANDARD 20 HIP_STANDARD_REQUIRED ON HIP_ARCHITECTURES "${STRIX_HIP_ARCHS}")
        target_link_libraries(strix-hip-gdn-dims-replay-tests PRIVATE strix_hip_runtime)
        target_compile_options(strix-hip-gdn-dims-replay-tests PRIVATE
            ${STRIX_HIP_WAVE32_FLAG} -fno-fast-math -ffp-contract=off -fdenormal-fp-math=ieee)
        strix_target_warnings(strix-hip-gdn-dims-replay-tests)
        add_test(NAME strix-hip-gdn-dims-replay-tests COMMAND strix-hip-gdn-dims-replay-tests)

        add_executable(strix-hip-gdn-deferred-window-tests tests/hip_gdn_deferred_window_tests.hip)
        set_target_properties(strix-hip-gdn-deferred-window-tests PROPERTIES
            HIP_STANDARD 20 HIP_STANDARD_REQUIRED ON HIP_ARCHITECTURES "${STRIX_HIP_ARCHS}")
        target_link_libraries(strix-hip-gdn-deferred-window-tests PRIVATE strix_hip_runtime)
        target_include_directories(strix-hip-gdn-deferred-window-tests PRIVATE src)
        target_compile_definitions(strix-hip-gdn-deferred-window-tests PRIVATE STRIX_BUILD_KNOWN_WINDOW_DIAGNOSTIC=1)
        target_compile_options(strix-hip-gdn-deferred-window-tests PRIVATE
            ${STRIX_HIP_WAVE32_FLAG} -fno-fast-math -ffp-contract=off -fdenormal-fp-math=ieee)
        strix_target_warnings(strix-hip-gdn-deferred-window-tests)
        add_test(NAME strix-hip-gdn-deferred-window-tests COMMAND strix-hip-gdn-deferred-window-tests)

        add_executable(strix-hip-gdn-wide-projection-tests tests/hip_gdn_wide_projection_tests.hip)
        set_target_properties(strix-hip-gdn-wide-projection-tests PROPERTIES
            HIP_STANDARD 20 HIP_STANDARD_REQUIRED ON HIP_ARCHITECTURES "${STRIX_HIP_ARCHS}")
        target_link_libraries(strix-hip-gdn-wide-projection-tests PRIVATE strix_hip_runtime)
        target_compile_definitions(strix-hip-gdn-wide-projection-tests PRIVATE STRIX_BUILD_KNOWN_WINDOW_DIAGNOSTIC=1)
        target_compile_options(strix-hip-gdn-wide-projection-tests PRIVATE
            ${STRIX_HIP_WAVE32_FLAG} -fno-fast-math -ffp-contract=off -fdenormal-fp-math=ieee)
        strix_target_warnings(strix-hip-gdn-wide-projection-tests)
        add_test(NAME strix-hip-gdn-wide-projection-tests COMMAND strix-hip-gdn-wide-projection-tests)

        add_executable(strix-hip-gdn-fp16-chunk-tests tests/hip_gdn_fp16_chunk_tests.hip)
        set_target_properties(strix-hip-gdn-fp16-chunk-tests PROPERTIES
            HIP_STANDARD 20 HIP_STANDARD_REQUIRED ON HIP_ARCHITECTURES "${STRIX_HIP_ARCHS}")
        target_compile_options(strix-hip-gdn-fp16-chunk-tests PRIVATE
            ${STRIX_HIP_WAVE32_FLAG} -fno-fast-math -ffp-contract=off -fdenormal-fp-math=ieee)
        target_include_directories(strix-hip-gdn-fp16-chunk-tests PRIVATE src)
        strix_target_warnings(strix-hip-gdn-fp16-chunk-tests)
        add_test(NAME strix-hip-gdn-fp16-chunk-tests COMMAND strix-hip-gdn-fp16-chunk-tests)
        set_tests_properties(strix-hip-gdn-fp16-chunk-tests PROPERTIES SKIP_RETURN_CODE 77)
        add_test(NAME strix-hip-gdn-fp16-chunk-c64-tests COMMAND strix-hip-gdn-fp16-chunk-tests --c64)
        set_tests_properties(strix-hip-gdn-fp16-chunk-c64-tests PROPERTIES
            ENVIRONMENT "STRIX_QPF2K_GDN_FP16_CHUNK=4" SKIP_RETURN_CODE 77)

        add_executable(strix-hip-q8-rows-projection-tests tests/hip_q8_rows_projection_tests.hip)
        set_target_properties(strix-hip-q8-rows-projection-tests PROPERTIES
            HIP_STANDARD 20 HIP_STANDARD_REQUIRED ON HIP_ARCHITECTURES "${STRIX_HIP_ARCHS}")
        target_link_libraries(strix-hip-q8-rows-projection-tests PRIVATE strix_hip_runtime)
        target_include_directories(strix-hip-q8-rows-projection-tests PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src")
        target_compile_definitions(strix-hip-q8-rows-projection-tests PRIVATE STRIX_BUILD_KNOWN_WINDOW_DIAGNOSTIC=1)
        target_compile_options(strix-hip-q8-rows-projection-tests PRIVATE
            ${STRIX_HIP_WAVE32_FLAG} -fno-fast-math -ffp-contract=off -fdenormal-fp-math=ieee)
        strix_target_warnings(strix-hip-q8-rows-projection-tests)
        add_test(NAME strix-hip-q8-rows-projection-tests COMMAND strix-hip-q8-rows-projection-tests)
        foreach(short_k IN ITEMS 0 1)
            add_test(NAME strix-hip-shared-down-short-k-${short_k} COMMAND strix-hip-q8-rows-projection-tests)
            set_tests_properties(strix-hip-shared-down-short-k-${short_k} PROPERTIES LABELS "gpu"
                ENVIRONMENT "STRIX_SHARED_DOWN_SHORT_K_FIXTURE=1;STRIX_Q8_ROWS_SHORT_K=${short_k};STRIX_Q8_ROWS_BENCH=0")
        endforeach()
        # The same byte gate with the stepped LDS windows forced for every window they can hold.
        add_test(NAME strix-hip-q8-rows-projection-stepped-tests COMMAND strix-hip-q8-rows-projection-tests)
        set_tests_properties(strix-hip-q8-rows-projection-stepped-tests PROPERTIES ENVIRONMENT "STRIX_Q8_ROWS_STEPPED=1")

        # Stock Q8_0 sites: LinearRowsF32<2..8> against LinearF32 per row, default kernels and project_rows_kernel only.
        add_executable(strix-hip-q8-rows-stock-tests tests/hip_q8_rows_stock_tests.hip)
        set_target_properties(strix-hip-q8-rows-stock-tests PROPERTIES
            HIP_STANDARD 20 HIP_STANDARD_REQUIRED ON HIP_ARCHITECTURES "${STRIX_HIP_ARCHS}")
        target_link_libraries(strix-hip-q8-rows-stock-tests PRIVATE strix_hip_runtime)
        target_include_directories(strix-hip-q8-rows-stock-tests PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src")
        target_compile_options(strix-hip-q8-rows-stock-tests PRIVATE
            ${STRIX_HIP_WAVE32_FLAG} -fno-fast-math -ffp-contract=off -fdenormal-fp-math=ieee)
        strix_target_warnings(strix-hip-q8-rows-stock-tests)
        add_test(NAME strix-hip-q8-rows-stock-tests COMMAND strix-hip-q8-rows-stock-tests)
        add_test(NAME strix-hip-q8-rows-stock-direct-tests COMMAND strix-hip-q8-rows-stock-tests)
        set_tests_properties(strix-hip-q8-rows-stock-direct-tests PROPERTIES ENVIRONMENT "STRIX_Q8_ROWS_VOPD=0")

        # External fixtures pin compressed bits and identify the materialized
        # reference separately. Never register a GPU invocation with CTest.
        add_executable(strix-hip-dense-trellis-tests tests/hip_dense_trellis_tests.hip)
        set_target_properties(strix-hip-dense-trellis-tests PROPERTIES
            HIP_STANDARD 20 HIP_STANDARD_REQUIRED ON HIP_ARCHITECTURES "${STRIX_HIP_ARCHS}")
        target_link_libraries(strix-hip-dense-trellis-tests PRIVATE strix_hip_runtime)
        target_compile_definitions(strix-hip-dense-trellis-tests PRIVATE STRIX_BUILD_KNOWN_WINDOW_DIAGNOSTIC=1)
        target_compile_options(strix-hip-dense-trellis-tests PRIVATE
            ${STRIX_HIP_WAVE32_FLAG} -fno-fast-math -ffp-contract=off -fdenormal-fp-math=ieee)
        strix_target_warnings(strix-hip-dense-trellis-tests)

        include(cmake/StrixDenseA8WmmaTest.cmake)
        # q8_rows head rows: one launch_heads == H per-head launches (bitwise), MLA absorb geometries; --bench times them.
        add_executable(strix-hip-q8-rows-heads-tests tests/hip_q8_rows_heads_tests.hip)
        set_target_properties(strix-hip-q8-rows-heads-tests PROPERTIES
            HIP_STANDARD 20 HIP_STANDARD_REQUIRED ON HIP_ARCHITECTURES "${STRIX_HIP_ARCHS}")
        target_compile_options(strix-hip-q8-rows-heads-tests PRIVATE
            ${STRIX_HIP_WAVE32_FLAG} -fno-fast-math -ffp-contract=off -fdenormal-fp-math=ieee)
        target_include_directories(strix-hip-q8-rows-heads-tests PRIVATE ${CMAKE_SOURCE_DIR}/include ${CMAKE_SOURCE_DIR}/src)
        target_link_libraries(strix-hip-q8-rows-heads-tests PRIVATE strix_hip_runtime strix_core)
        strix_target_warnings(strix-hip-q8-rows-heads-tests)
        add_test(NAME strix-hip-q8-rows-heads-tests COMMAND strix-hip-q8-rows-heads-tests)
        # Decode FFN fusions: GLU projection group (q8_rows paired store) and combine with rounded expert outputs ==
        # the separate launches, bitwise, at the Hy4 shapes; --bench times them.
        add_executable(strix-hip-glu-pair-combine-tests tests/hip_glu_pair_combine_tests.hip)
        set_target_properties(strix-hip-glu-pair-combine-tests PROPERTIES
            HIP_STANDARD 20 HIP_STANDARD_REQUIRED ON HIP_ARCHITECTURES "${STRIX_HIP_ARCHS}")
        target_include_directories(strix-hip-glu-pair-combine-tests PRIVATE ${CMAKE_SOURCE_DIR}/include ${CMAKE_SOURCE_DIR}/src)
        target_compile_options(strix-hip-glu-pair-combine-tests PRIVATE ${STRIX_HIP_WAVE32_FLAG} -fno-fast-math -ffp-contract=off
            -fhip-fp32-correctly-rounded-divide-sqrt -fdenormal-fp-math=ieee)
        target_link_libraries(strix-hip-glu-pair-combine-tests PRIVATE strix_hip_runtime strix_core)
        strix_target_warnings(strix-hip-glu-pair-combine-tests)
        add_test(NAME strix-hip-glu-pair-combine-tests COMMAND strix-hip-glu-pair-combine-tests)
        add_executable(strix-hip-gsq-dense-a8-tests tests/hip_gsq_dense_a8_tests.hip)
        set_target_properties(strix-hip-gsq-dense-a8-tests PROPERTIES
            HIP_STANDARD 20 HIP_STANDARD_REQUIRED ON HIP_ARCHITECTURES "${STRIX_HIP_ARCHS}")
        target_compile_options(strix-hip-gsq-dense-a8-tests PRIVATE
            ${STRIX_HIP_WAVE32_FLAG} -fno-fast-math -ffp-contract=off -fdenormal-fp-math=ieee)
        target_link_libraries(strix-hip-gsq-dense-a8-tests PRIVATE strix_hip_runtime strix_core)
        strix_target_warnings(strix-hip-gsq-dense-a8-tests)
        add_test(NAME strix-hip-gsq-dense-a8-tests COMMAND strix-hip-gsq-dense-a8-tests)
        # The engine's own GSQ typed site kernels (compiled in strix_hip_runtime with its flags) through the launchers'
        # diagnostic probes: every row alone == batched T = 1..8 == the host contract.
        add_executable(strix-hip-gsq-typed-sites-tests tests/hip_gsq_typed_sites_tests.hip)
        set_target_properties(strix-hip-gsq-typed-sites-tests PROPERTIES
            HIP_STANDARD 20 HIP_STANDARD_REQUIRED ON HIP_ARCHITECTURES "${STRIX_HIP_ARCHS}")
        target_compile_definitions(strix-hip-gsq-typed-sites-tests PRIVATE STRIX_BUILD_KNOWN_WINDOW_DIAGNOSTIC=1)
        target_compile_options(strix-hip-gsq-typed-sites-tests PRIVATE
            ${STRIX_HIP_WAVE32_FLAG} -fno-fast-math -ffp-contract=off -fdenormal-fp-math=ieee)
        target_link_libraries(strix-hip-gsq-typed-sites-tests PRIVATE strix_hip_runtime strix_core)
        strix_target_warnings(strix-hip-gsq-typed-sites-tests)
        add_test(NAME strix-hip-gsq-typed-sites-tests COMMAND strix-hip-gsq-typed-sites-tests)
        add_test(NAME strix-hip-prefill-dense-schedule-tests COMMAND ${CMAKE_COMMAND} -E env
            STRIX_INTPREFILL_GATES=1 $<TARGET_FILE:strix-hip-dense-a8-wmma-tests>)
        # Whole-T register-blocked dense FP16 projections (STRIX_QPF2K_DENSE=1) == launch_dense_f16, bitwise.
        add_executable(strix-hip-dense-f16-tiled-tests tests/hip_dense_f16_tiled_tests.hip)
        set_target_properties(strix-hip-dense-f16-tiled-tests PROPERTIES
            HIP_STANDARD 20 HIP_STANDARD_REQUIRED ON HIP_ARCHITECTURES "${STRIX_HIP_ARCHS}")
        target_compile_options(strix-hip-dense-f16-tiled-tests PRIVATE
            ${STRIX_HIP_WAVE32_FLAG} -fno-fast-math -ffp-contract=off -fdenormal-fp-math=ieee)
        target_link_libraries(strix-hip-dense-f16-tiled-tests PRIVATE strix_hip_runtime)
        strix_target_warnings(strix-hip-dense-f16-tiled-tests)
        add_test(NAME strix-hip-dense-f16-tiled-tests COMMAND strix-hip-dense-f16-tiled-tests)
        # Shared Q8 FP16 prompt projection through try_q8_f16: FP32 and BF16+bias publication vs an FP64 reference, tails.
        add_executable(strix-hip-prompt-projection-tests tests/hip_prompt_projection_tests.hip)
        set_target_properties(strix-hip-prompt-projection-tests PROPERTIES
            HIP_STANDARD 20 HIP_STANDARD_REQUIRED ON HIP_ARCHITECTURES "${STRIX_HIP_ARCHS}")
        target_compile_options(strix-hip-prompt-projection-tests PRIVATE
            ${STRIX_HIP_WAVE32_FLAG} -fno-fast-math -ffp-contract=off -fdenormal-fp-math=ieee)
        target_link_libraries(strix-hip-prompt-projection-tests PRIVATE strix_tiled_core strix_hip_runtime)
        strix_target_warnings(strix-hip-prompt-projection-tests)
        add_test(NAME strix-hip-prompt-projection-tests COMMAND strix-hip-prompt-projection-tests)
        # Decoded row images (e4m3_b128 / mxfp4_b32) on the f16 projection tile (FAST) vs FP64 reference + row sweep.
        add_executable(strix-hip-decoded-f16-staging-tests tests/hip_decoded_f16_staging_tests.hip)
        set_target_properties(strix-hip-decoded-f16-staging-tests PROPERTIES
            HIP_STANDARD 20 HIP_STANDARD_REQUIRED ON HIP_ARCHITECTURES "${STRIX_HIP_ARCHS}")
        target_compile_options(strix-hip-decoded-f16-staging-tests PRIVATE
            ${STRIX_HIP_WAVE32_FLAG} -fno-fast-math -ffp-contract=off -fdenormal-fp-math=ieee)
        target_include_directories(strix-hip-decoded-f16-staging-tests PRIVATE src include)
        target_link_libraries(strix-hip-decoded-f16-staging-tests PRIVATE strix_hip_runtime strix-weight)
        strix_target_warnings(strix-hip-decoded-f16-staging-tests)
        add_test(NAME strix-hip-decoded-f16-staging-tests COMMAND strix-hip-decoded-f16-staging-tests)

        if(STRIX_ENABLE_EXPERIMENTAL_Q4K_A8_RUNTIME)
            add_executable(strix-hip-moe-q4k-a8-known-rows-tests tests/hip_moe_q4k_a8_known_rows_tests.hip)
            set_target_properties(strix-hip-moe-q4k-a8-known-rows-tests PROPERTIES
                HIP_STANDARD 20 HIP_STANDARD_REQUIRED ON HIP_ARCHITECTURES "${STRIX_HIP_ARCHS}")
            target_link_libraries(strix-hip-moe-q4k-a8-known-rows-tests PRIVATE strix_hip_runtime)
            target_compile_options(strix-hip-moe-q4k-a8-known-rows-tests PRIVATE
                ${STRIX_HIP_WAVE32_FLAG} -fno-fast-math -ffp-contract=off -fhip-fp32-correctly-rounded-divide-sqrt -fdenormal-fp-math=ieee)
            strix_target_warnings(strix-hip-moe-q4k-a8-known-rows-tests)
            foreach(rows 2 4 8)
                add_test(NAME strix-hip-moe-q4k-a8-known-rows-${rows}
                    COMMAND strix-hip-moe-q4k-a8-known-rows-tests ${rows})
            endforeach()
            add_executable(strix-hip-moe-known-rows-tests tests/hip_moe_known_rows_tests.hip)
            set_target_properties(strix-hip-moe-known-rows-tests PROPERTIES
                HIP_STANDARD 20 HIP_STANDARD_REQUIRED ON HIP_ARCHITECTURES "${STRIX_HIP_ARCHS}")
            target_link_libraries(strix-hip-moe-known-rows-tests PRIVATE strix_hip_runtime)
            target_compile_options(strix-hip-moe-known-rows-tests PRIVATE
                ${STRIX_HIP_WAVE32_FLAG} -fno-fast-math -ffp-contract=off -fdenormal-fp-math=ieee)
            strix_target_warnings(strix-hip-moe-known-rows-tests)
            add_test(NAME strix-hip-moe-known-rows-partition COMMAND strix-hip-moe-known-rows-tests partition)
            foreach(rows 2 4 8)
                foreach(batched 0 1)
                    add_test(NAME strix-hip-moe-known-rows-${rows}-batched-${batched}
                        COMMAND strix-hip-moe-known-rows-tests ${rows} ${batched})
                endforeach()
                # A8 profile at canonical geometry: Q5_1, Q8_0 (layer 4), Q5_K+Q8_0 (layer 2).
                foreach(profile a8q51 a8q80 a8q5k)
                    add_test(NAME strix-hip-moe-known-rows-${rows}-${profile}
                        COMMAND strix-hip-moe-known-rows-tests ${rows} 1 ${profile})
                endforeach()
            endforeach()
            # Cross-slot A8 unions, including a 4+2 fragmented round.
            foreach(rows 6 12 16 24 32)
                foreach(profile a8q51 a8q80 a8q5k)
                    add_test(NAME strix-hip-moe-known-rows-${rows}-${profile}
                        COMMAND strix-hip-moe-known-rows-tests ${rows} 1 ${profile})
                endforeach()
            endforeach()
        endif()

        add_executable(strix-hip-event-queue-trace-tests tests/hip_event_queue_trace_tests.hip)
        set_target_properties(strix-hip-event-queue-trace-tests PROPERTIES
            HIP_STANDARD 20 HIP_STANDARD_REQUIRED ON HIP_ARCHITECTURES "${STRIX_HIP_ARCHS}")
        target_link_libraries(strix-hip-event-queue-trace-tests PRIVATE strix_hip_runtime)
        target_compile_options(strix-hip-event-queue-trace-tests PRIVATE ${STRIX_HIP_WAVE32_FLAG})
        strix_target_warnings(strix-hip-event-queue-trace-tests)
        add_test(NAME hip-event-queue-trace COMMAND strix-hip-event-queue-trace-tests)
        add_executable(strix-hip-known-window-tests tests/hip_known_window_tests.hip)
        set_target_properties(strix-hip-known-window-tests PROPERTIES
            HIP_STANDARD 20 HIP_STANDARD_REQUIRED ON HIP_ARCHITECTURES "${STRIX_HIP_ARCHS}")
        target_link_libraries(strix-hip-known-window-tests PRIVATE strix_hip_runtime)
        target_compile_definitions(strix-hip-known-window-tests PRIVATE STRIX_BUILD_KNOWN_WINDOW_DIAGNOSTIC=1)
        target_compile_options(strix-hip-known-window-tests PRIVATE
            ${STRIX_HIP_WAVE32_FLAG} -fno-fast-math -ffp-contract=off -fdenormal-fp-math=ieee)
        strix_target_warnings(strix-hip-known-window-tests)
        add_test(NAME strix-hip-known-window-tests COMMAND strix-hip-known-window-tests)
        set_tests_properties(strix-hip-known-window-tests PROPERTIES ENVIRONMENT "STRIX_HIP_SHARED_GATE_SERIAL_ORDER=1")
        add_test(NAME strix-hip-q8-decode-layout-tests
            COMMAND strix-hip-known-window-tests --q8-decode-layout compare)
        set_tests_properties(strix-hip-q8-decode-layout-tests PROPERTIES LABELS "gpu" RUN_SERIAL TRUE TIMEOUT 120)
        add_test(NAME strix-hip-qwen-router-bf16-tests COMMAND strix-hip-known-window-tests --router-bf16)
        add_test(NAME strix-hip-qwen-router-expanded-tests COMMAND strix-hip-known-window-tests --router-expanded)
        add_test(NAME strix-hip-qwen-moe-expanded-grouped-tests
            COMMAND strix-hip-known-window-tests --exact-moe-grouped 17 7 -1 12)
        set_tests_properties(strix-hip-qwen-router-expanded-tests strix-hip-qwen-moe-expanded-grouped-tests
            PROPERTIES LABELS "gpu;moe" RUN_SERIAL TRUE)
        set_tests_properties(strix-hip-qwen-router-bf16-tests PROPERTIES LABELS "gpu" RUN_SERIAL TRUE
            ENVIRONMENT "STRIX_Q6P=1;STRIX_QWEN_ROUTER_BF16=1")
        add_executable(strix-hip-token-sampling-device-tests tests/hip_token_sampling_device_tests.hip)
        target_include_directories(strix-hip-token-sampling-device-tests PRIVATE src)
        set_target_properties(strix-hip-token-sampling-device-tests PROPERTIES
            HIP_STANDARD 20 HIP_STANDARD_REQUIRED ON HIP_ARCHITECTURES "${STRIX_HIP_ARCHS}")
        target_link_libraries(strix-hip-token-sampling-device-tests PRIVATE strix_hip_runtime)
        target_compile_options(strix-hip-token-sampling-device-tests PRIVATE ${STRIX_HIP_WAVE32_FLAG})
        strix_target_warnings(strix-hip-token-sampling-device-tests)
        add_test(NAME strix-hip-token-sampling-device-tests COMMAND strix-hip-token-sampling-device-tests)
        add_test(NAME strix-hip-known-window-hc-grid-replay COMMAND strix-hip-known-window-tests --hc-grids)
        set_tests_properties(strix-hip-known-window-hc-grid-replay PROPERTIES ENVIRONMENT "STRIX_HC_PERSISTENT=1")
        add_test(NAME strix-hip-known-window-hc-persistent-tests COMMAND strix-hip-known-window-tests --hc-rows)
        set_tests_properties(strix-hip-known-window-hc-persistent-tests PROPERTIES ENVIRONMENT "STRIX_HC_PERSISTENT=1;STRIX_HC_PERSISTENT_INJECT=1")
        add_test(NAME strix-hip-known-window-fold-tests COMMAND strix-hip-known-window-tests --window-folds)
        # STRIX_DISPATCH_FUSE=1 alone: persistent HC at 2 and 4 rows, the inject + norm fold at 8 rows.
        add_test(NAME strix-hip-known-window-hc-fuse-tests COMMAND strix-hip-known-window-tests --hc-rows)
        set_tests_properties(strix-hip-known-window-hc-fuse-tests PROPERTIES ENVIRONMENT "STRIX_DISPATCH_FUSE=1")
        add_test(NAME strix-hip-known-window-fold-fuse-tests COMMAND strix-hip-known-window-tests --window-folds)
        set_tests_properties(strix-hip-known-window-fold-fuse-tests PROPERTIES ENVIRONMENT "STRIX_DISPATCH_FUSE=1")
        # FP32 streams: the folds and the persistent HC against the separate launches.
        add_test(NAME strix-hip-known-window-fp32-fold-tests COMMAND strix-hip-known-window-tests --folds-fp32)
        set_tests_properties(strix-hip-known-window-fp32-fold-tests PROPERTIES ENVIRONMENT "STRIX_HC_PERSISTENT=1;STRIX_HC_PERSISTENT_INJECT=1")
        add_executable(strix-hip-qsa-committed-pool-tests tests/hip_qsa_committed_pool_tests.hip)
        set_target_properties(strix-hip-qsa-committed-pool-tests PROPERTIES
            HIP_STANDARD 20 HIP_STANDARD_REQUIRED ON HIP_ARCHITECTURES "${STRIX_HIP_ARCHS}")
        target_link_libraries(strix-hip-qsa-committed-pool-tests PRIVATE strix_hip_runtime)
        target_compile_definitions(strix-hip-qsa-committed-pool-tests PRIVATE STRIX_BUILD_KNOWN_WINDOW_DIAGNOSTIC=1)
        target_compile_options(strix-hip-qsa-committed-pool-tests PRIVATE ${STRIX_HIP_WAVE32_FLAG} -fno-fast-math -ffp-contract=off)
        strix_target_warnings(strix-hip-qsa-committed-pool-tests)
        add_test(NAME strix-hip-qsa-committed-pool-tests COMMAND strix-hip-qsa-committed-pool-tests)
        foreach(yarn_factor 2 4)
            add_test(NAME strix-hip-qsa-committed-pool-yarn${yarn_factor}-tests
                COMMAND strix-hip-qsa-committed-pool-tests --yarn-factor ${yarn_factor})
            set_tests_properties(strix-hip-qsa-committed-pool-yarn${yarn_factor}-tests
                PROPERTIES SKIP_RETURN_CODE 77 LABELS "gpu")
        endforeach()
        set_tests_properties(strix-hip-qsa-committed-pool-tests PROPERTIES SKIP_RETURN_CODE 77)
        add_executable(strix-hip-compact-stage-images-tests tests/hip_compact_stage_images_tests.hip)
        set_target_properties(strix-hip-compact-stage-images-tests PROPERTIES
            HIP_STANDARD 20 HIP_STANDARD_REQUIRED ON HIP_ARCHITECTURES "${STRIX_HIP_ARCHS}")
        target_link_libraries(strix-hip-compact-stage-images-tests PRIVATE strix_hip_runtime)
        target_compile_options(strix-hip-compact-stage-images-tests PRIVATE
            ${STRIX_HIP_WAVE32_FLAG} -fno-fast-math -ffp-contract=off -fdenormal-fp-math=ieee)
        strix_target_warnings(strix-hip-compact-stage-images-tests)
        add_test(NAME strix-hip-compact-stage-images-tests COMMAND strix-hip-compact-stage-images-tests)
        set_tests_properties(strix-hip-compact-stage-images-tests PROPERTIES SKIP_RETURN_CODE 77)
        add_executable(strix-hip-qsa-decode-pool-bf16-tests tests/qsa_decode_pool_bf16.hip)
        set_target_properties(strix-hip-qsa-decode-pool-bf16-tests PROPERTIES
            HIP_STANDARD 20 HIP_STANDARD_REQUIRED ON HIP_ARCHITECTURES "${STRIX_HIP_ARCHS}")
        target_link_libraries(strix-hip-qsa-decode-pool-bf16-tests PRIVATE "${STRIX_HIP_RUNTIME_LIBRARY}")
        target_compile_options(strix-hip-qsa-decode-pool-bf16-tests PRIVATE
            ${STRIX_HIP_WAVE32_FLAG} -fno-fast-math -ffp-contract=off -fdenormal-fp-math=ieee)
        strix_target_warnings(strix-hip-qsa-decode-pool-bf16-tests)
        add_test(NAME strix-hip-qsa-decode-pool-bf16-tests COMMAND strix-hip-qsa-decode-pool-bf16-tests)
        set_tests_properties(strix-hip-qsa-decode-pool-bf16-tests PROPERTIES SKIP_RETURN_CODE 77)
        add_executable(strix-hip-qsa-block-select-tests tests/hip_qsa_block_select_tests.hip)
        set_target_properties(strix-hip-qsa-block-select-tests PROPERTIES
            HIP_STANDARD 20 HIP_STANDARD_REQUIRED ON HIP_ARCHITECTURES "${STRIX_HIP_ARCHS}")
        target_link_libraries(strix-hip-qsa-block-select-tests PRIVATE strix_hip_runtime)
        target_compile_definitions(strix-hip-qsa-block-select-tests PRIVATE STRIX_BUILD_KNOWN_WINDOW_DIAGNOSTIC=1)
        target_compile_options(strix-hip-qsa-block-select-tests PRIVATE ${STRIX_HIP_WAVE32_FLAG})
        strix_target_warnings(strix-hip-qsa-block-select-tests)
        add_test(NAME strix-hip-qsa-block-select-tests COMMAND strix-hip-qsa-block-select-tests)
        set_tests_properties(strix-hip-qsa-block-select-tests PROPERTIES SKIP_RETURN_CODE 77)
        add_executable(strix-hip-attention-kv-int8-tests tests/hip_attention_kv_int8_tests.hip)
        set_target_properties(strix-hip-attention-kv-int8-tests PROPERTIES
            HIP_STANDARD 20 HIP_STANDARD_REQUIRED ON HIP_ARCHITECTURES "${STRIX_HIP_ARCHS}")
        target_link_libraries(strix-hip-attention-kv-int8-tests PRIVATE strix_hip_runtime)
        target_compile_definitions(strix-hip-attention-kv-int8-tests PRIVATE STRIX_BUILD_KNOWN_WINDOW_DIAGNOSTIC=1)
        target_compile_options(strix-hip-attention-kv-int8-tests PRIVATE ${STRIX_HIP_WAVE32_FLAG} -fno-fast-math)
        strix_target_warnings(strix-hip-attention-kv-int8-tests)
        add_test(NAME strix-hip-attention-kv-int8-tests COMMAND strix-hip-attention-kv-int8-tests)
        set_tests_properties(strix-hip-attention-kv-int8-tests PROPERTIES SKIP_RETURN_CODE 77)

        # Full-model qualification is explicit and requires a model and teacher;
        # it is intentionally absent from the automatic device regression.
        add_executable(strix-hip-known-window-model-qualification tests/hip_known_window_model_qualification.hip)
        set_target_properties(strix-hip-known-window-model-qualification PROPERTIES
            HIP_STANDARD 20 HIP_STANDARD_REQUIRED ON HIP_ARCHITECTURES "${STRIX_HIP_ARCHS}")
        target_link_libraries(strix-hip-known-window-model-qualification PRIVATE strix_hip_runtime)
        strix_target_warnings(strix-hip-known-window-model-qualification)

        # Explicit known-prompt/cache/continuation qualification; requires the
        # real model and ROOT-sealed inputs, so it is not an automatic CTest.
        # Explicit model-dependent serving qualification; never automatic CTest.
        add_executable(strix-hip-serving-greedy-model-qualification tests/hip_serving_greedy_backend_tests.hip)
        set_target_properties(strix-hip-serving-greedy-model-qualification PROPERTIES
            HIP_ARCHITECTURES "${STRIX_HIP_ARCHS}" HIP_STANDARD 20 HIP_STANDARD_REQUIRED YES)
        target_compile_definitions(strix-hip-serving-greedy-model-qualification PRIVATE STRIX_BUILD_GREEDY_OUTPUT_DIAGNOSTIC=1)
        target_compile_options(strix-hip-serving-greedy-model-qualification PRIVATE -fno-fast-math -ffp-contract=off)
        target_link_libraries(strix-hip-serving-greedy-model-qualification PRIVATE strix_hip_runtime Threads::Threads)
        strix_target_warnings(strix-hip-serving-greedy-model-qualification)

        add_executable(strix-hip-known-prompt-model-qualification tests/hip_known_prompt_model_qualification.hip)
        set_target_properties(strix-hip-known-prompt-model-qualification PROPERTIES
            HIP_ARCHITECTURES "${STRIX_HIP_ARCHS}" HIP_STANDARD 20 HIP_STANDARD_REQUIRED YES)
        target_link_libraries(strix-hip-known-prompt-model-qualification PRIVATE strix_hip_runtime)
        strix_target_warnings(strix-hip-known-prompt-model-qualification)

        add_executable(
            strix-hip-moe-experts-launcher-tests
            tests/hip_moe_experts_launcher_tests.hip
        )
        set_target_properties(
            strix-hip-moe-experts-launcher-tests
            PROPERTIES
            HIP_STANDARD 20
            HIP_STANDARD_REQUIRED ON
            HIP_ARCHITECTURES "${STRIX_HIP_ARCHS}"
        )
        target_link_libraries(
            strix-hip-moe-experts-launcher-tests
            PRIVATE strix_hip_runtime
        )
        strix_target_warnings(
            strix-hip-moe-experts-launcher-tests
        )
        add_test(
            NAME strix-hip-moe-experts-launcher-tests
            COMMAND strix-hip-moe-experts-launcher-tests
        )

        if(STRIX_ENABLE_EXPERIMENTAL_Q4K_A8_RUNTIME)
            add_executable(strix-hip-q51-grouped-down-probe-tests tests/hip_q51_grouped_down_probe_tests.hip)
            add_test(NAME strix-hip-moe-a8-down-runtime-admission-tests
                COMMAND strix-hip-moe-kquant-tests 4 a8-down-runtime-admission)
            add_test(NAME strix-hip-moe-r1-glue-tail-tests COMMAND strix-hip-moe-kquant-tests 0 r1-glue-tail)
            add_test(NAME strix-hip-moe-r1-slot-merge-tail-tests COMMAND strix-hip-moe-kquant-tests 0 r1-slot-merge-tail)
            set_target_properties(strix-hip-q51-grouped-down-probe-tests PROPERTIES HIP_STANDARD 20 HIP_STANDARD_REQUIRED ON HIP_ARCHITECTURES "${STRIX_HIP_ARCHS}")
            target_link_libraries(strix-hip-q51-grouped-down-probe-tests PRIVATE strix_hip_runtime)
            strix_target_warnings(strix-hip-q51-grouped-down-probe-tests)
            add_test(NAME strix-hip-q51-grouped-down-probe-tests COMMAND strix-hip-q51-grouped-down-probe-tests)
            add_executable(strix-hip-q51-slot-parallel-probe-tests tests/hip_q51_slot_parallel_probe_tests.hip)
            set_target_properties(strix-hip-q51-slot-parallel-probe-tests PROPERTIES HIP_STANDARD 20 HIP_STANDARD_REQUIRED ON HIP_ARCHITECTURES "${STRIX_HIP_ARCHS}")
            target_link_libraries(strix-hip-q51-slot-parallel-probe-tests PRIVATE strix_hip_runtime)
            target_compile_options(strix-hip-q51-slot-parallel-probe-tests PRIVATE -fno-fast-math -ffp-contract=off -fdenormal-fp-math=ieee)
            strix_target_warnings(strix-hip-q51-slot-parallel-probe-tests)
            add_test(NAME strix-hip-q51-slot-parallel-probe-tests COMMAND strix-hip-q51-slot-parallel-probe-tests)
            foreach(mode 0 1 4 5)
                add_test(NAME strix-hip-moe-q51-slot-parallel-native-${mode}-tests
                    COMMAND strix-hip-moe-kquant-tests ${mode} q4k-a8-q51-slot-parallel)
            endforeach()
            foreach(mode 0 4)
                add_test(NAME strix-hip-moe-q51-slot-parallel-native-duplicate-${mode}-tests
                    COMMAND strix-hip-moe-kquant-tests ${mode} q4k-a8-q51-slot-parallel-duplicate)
            endforeach()
            foreach(mode 0 1 4 5)
                add_test(NAME strix-hip-moe-q51-grouped-native-${mode}-tests
                    COMMAND strix-hip-moe-kquant-tests ${mode} q4k-a8-q51-grouped)
            endforeach()
            foreach(mode 0 4)
                add_test(NAME strix-hip-moe-q51-grouped-native-duplicate-${mode}-tests
                    COMMAND strix-hip-moe-kquant-tests ${mode} q4k-a8-q51-grouped-duplicate)
            endforeach()
            foreach(mode 0 4)
                add_test(NAME strix-hip-moe-q4k-a8-native-duplicate-${mode}-tests
                    COMMAND strix-hip-moe-kquant-tests ${mode} q4k-a8-duplicate)
            endforeach()
            foreach(mode 0 1 4 5)
                add_test(NAME strix-hip-moe-q4k-a8-native-${mode}-tests
                    COMMAND strix-hip-moe-kquant-tests ${mode} q4k-a8)
            endforeach()
        endif()
        add_test(NAME strix-q4k-a8-native-cli-tests
            COMMAND "${CMAKE_COMMAND}" "-DBINARY=$<TARGET_FILE:strix-hip-decode-token>"
            "-DCAPABILITY=${STRIX_ENABLE_EXPERIMENTAL_Q4K_A8_RUNTIME}"
            -P "${CMAKE_CURRENT_SOURCE_DIR}/tests/check_q4k_a8_runtime_cli.cmake")
        add_executable(strix-hip-moe-kquant-tests tests/hip_moe_kquant_tests.hip)
        set_target_properties(strix-hip-moe-kquant-tests PROPERTIES
            HIP_STANDARD 20 HIP_STANDARD_REQUIRED ON HIP_ARCHITECTURES "${STRIX_HIP_ARCHS}")
        target_link_libraries(strix-hip-moe-kquant-tests PRIVATE strix_hip_runtime)
        strix_target_warnings(strix-hip-moe-kquant-tests)
        foreach(mode RANGE 0 7)
            add_test(NAME strix-hip-moe-kquant-${mode}-tests
                     COMMAND strix-hip-moe-kquant-tests ${mode})
        endforeach()

        add_executable(strix-hip-ggml-weight-formats-tests tests/hip_ggml_weight_formats_tests.hip)
        set_target_properties(strix-hip-ggml-weight-formats-tests PROPERTIES
            HIP_STANDARD 20 HIP_STANDARD_REQUIRED ON HIP_ARCHITECTURES "${STRIX_HIP_ARCHS}")
        target_link_libraries(strix-hip-ggml-weight-formats-tests PRIVATE strix_hip_runtime)
        strix_target_warnings(strix-hip-ggml-weight-formats-tests)
        add_test(NAME strix-hip-ggml-weight-formats-tests COMMAND strix-hip-ggml-weight-formats-tests)

        add_executable(strix-hip-gdn-output-projection-tests tests/hip_gdn_output_projection_tests.hip)
        target_link_libraries(strix-hip-gdn-output-projection-tests PRIVATE strix_hip_runtime)
        set_target_properties(strix-hip-gdn-output-projection-tests PROPERTIES HIP_STANDARD 20 HIP_STANDARD_REQUIRED ON HIP_ARCHITECTURES "${STRIX_HIP_ARCHS}")
        strix_target_warnings(strix-hip-gdn-output-projection-tests)
        add_test(NAME strix-hip-gdn-output-projection-tests COMMAND strix-hip-gdn-output-projection-tests)

        add_executable(strix-hip-qsa-index-batch-tests tests/hip_qsa_index_batch_tests.hip)
        target_link_libraries(strix-hip-qsa-index-batch-tests PRIVATE strix_hip_runtime)
        target_include_directories(strix-hip-qsa-index-batch-tests PRIVATE src)
        set_target_properties(strix-hip-qsa-index-batch-tests PROPERTIES HIP_STANDARD 20 HIP_STANDARD_REQUIRED ON HIP_ARCHITECTURES "${STRIX_HIP_ARCHS}")
        strix_target_warnings(strix-hip-qsa-index-batch-tests)
        add_test(NAME strix-hip-qsa-index-batch-tests COMMAND strix-hip-qsa-index-batch-tests 7)
        set_tests_properties(strix-hip-qsa-index-batch-tests PROPERTIES ENVIRONMENT "STRIX_QSA_INDEX_ROWS=1;STRIX_QPF2K_INDEX_BATCH=1;STRIX_PREFILL_INDEX_PROJ_WMMA=1;STRIX_PREFILL_EXACT_FP16=0")
        add_executable(strix-hip-qsa-index-score-wmma-tests tests/qsa_index_score_wmma.hip)
        target_include_directories(strix-hip-qsa-index-score-wmma-tests PRIVATE include src)
        set_target_properties(strix-hip-qsa-index-score-wmma-tests PROPERTIES HIP_STANDARD 20 HIP_STANDARD_REQUIRED ON HIP_ARCHITECTURES "${STRIX_HIP_ARCHS}")
        target_compile_options(strix-hip-qsa-index-score-wmma-tests PRIVATE ${STRIX_HIP_WAVE32_FLAG} -fno-fast-math -ffp-contract=off -fhip-fp32-correctly-rounded-divide-sqrt -fdenormal-fp-math=ieee)
        strix_target_warnings(strix-hip-qsa-index-score-wmma-tests)
        add_test(NAME strix-hip-qsa-index-score-wmma-tests COMMAND strix-hip-qsa-index-score-wmma-tests)
        set_tests_properties(strix-hip-qsa-index-score-wmma-tests PROPERTIES ENVIRONMENT "STRIX_QPF2K_SCORE_ROWS=auto")

        add_executable(strix-hip-qsa-index-band-tests tests/qsa_index_band.hip)
        target_include_directories(strix-hip-qsa-index-band-tests PRIVATE include src)
        set_target_properties(strix-hip-qsa-index-band-tests PROPERTIES HIP_STANDARD 20 HIP_STANDARD_REQUIRED ON HIP_ARCHITECTURES "${STRIX_HIP_ARCHS}")
        target_compile_options(strix-hip-qsa-index-band-tests PRIVATE ${STRIX_HIP_WAVE32_FLAG} -fno-fast-math -ffp-contract=off -fhip-fp32-correctly-rounded-divide-sqrt -fdenormal-fp-math=ieee)
        strix_target_warnings(strix-hip-qsa-index-band-tests)
        add_test(NAME strix-hip-qsa-index-band-tests COMMAND strix-hip-qsa-index-band-tests)
        set_tests_properties(strix-hip-qsa-index-band-tests PROPERTIES SKIP_RETURN_CODE 77 ENVIRONMENT "STRIX_QSA_INDEX_BAND=1")

        add_executable(strix-hip-qsa-output-projection-tests tests/hip_qsa_output_projection_tests.hip)
        target_compile_definitions(strix-hip-qsa-output-projection-tests PRIVATE STRIX_BUILD_QSA_OUTPUT_PROJECTION_DIAGNOSTIC=1)
        target_link_libraries(strix-hip-qsa-output-projection-tests PRIVATE strix_hip_runtime)
        target_include_directories(strix-hip-qsa-output-projection-tests PRIVATE src)
        set_target_properties(strix-hip-qsa-output-projection-tests PROPERTIES HIP_STANDARD 20 HIP_STANDARD_REQUIRED ON HIP_ARCHITECTURES "${STRIX_HIP_ARCHS}")
        strix_target_warnings(strix-hip-qsa-output-projection-tests)
        add_test(NAME strix-hip-qsa-output-projection-tests COMMAND strix-hip-qsa-output-projection-tests)

        add_executable(
            strix-hip-gdn-launcher-tests
            tests/hip_gdn_launcher_tests.hip
        )
        set_target_properties(
            strix-hip-gdn-launcher-tests
            PROPERTIES
            HIP_STANDARD 20
            HIP_STANDARD_REQUIRED ON
            HIP_ARCHITECTURES "${STRIX_HIP_ARCHS}"
        )
        target_link_libraries(
            strix-hip-gdn-launcher-tests
            PRIVATE strix_hip_runtime
        )
        strix_target_warnings(
            strix-hip-gdn-launcher-tests
        )
        add_test(
            NAME strix-hip-gdn-launcher-tests
            COMMAND strix-hip-gdn-launcher-tests
        )

        add_executable(strix-hip-gdn-decode-fuse-tests tests/hip_gdn_decode_fuse_tests.hip)
        target_link_libraries(strix-hip-gdn-decode-fuse-tests PRIVATE strix_hip_runtime)
        set_target_properties(strix-hip-gdn-decode-fuse-tests PROPERTIES
            HIP_STANDARD 20 HIP_STANDARD_REQUIRED ON HIP_ARCHITECTURES "${STRIX_HIP_ARCHS}")
        strix_target_warnings(strix-hip-gdn-decode-fuse-tests)
        add_test(NAME strix-hip-gdn-decode-fuse-tests COMMAND strix-hip-gdn-decode-fuse-tests)
        set_tests_properties(strix-hip-gdn-decode-fuse-tests PROPERTIES LABELS "gpu;exactness")

        add_test(NAME strix-hip-gdn-virtual-q8-f32-fallback-tests
            COMMAND strix-hip-gdn-launcher-tests 128 fallback)
        add_test(NAME strix-hip-gdn-prefetch-q8-f32-fallback-tests
            COMMAND strix-hip-gdn-launcher-tests 128 prefetch-fallback)
        foreach(prefetch_width 128 288 480 640 2560)
            add_test(NAME strix-hip-gdn-prefetch-q8-${prefetch_width}-tests
                COMMAND strix-hip-gdn-launcher-tests ${prefetch_width} prefetch)
        endforeach()
        foreach(q8_width 128 288 640 2560)
            add_test(NAME strix-hip-gdn-virtual-q8-${q8_width}-tests
                COMMAND strix-hip-gdn-launcher-tests ${q8_width})
        endforeach()

        add_executable(
            strix-hip-ple-launcher-tests
            tests/hip_ple_launcher_tests.hip
        )
        set_target_properties(
            strix-hip-ple-launcher-tests
            PROPERTIES
            HIP_STANDARD 20
            HIP_STANDARD_REQUIRED ON
            HIP_ARCHITECTURES "${STRIX_HIP_ARCHS}"
        )
        target_link_libraries(
            strix-hip-ple-launcher-tests
            PRIVATE strix_hip_runtime
        )
        strix_target_warnings(
            strix-hip-ple-launcher-tests
        )
        add_test(
            NAME strix-hip-ple-launcher-tests
            COMMAND strix-hip-ple-launcher-tests
        )
        # STRIX_PLE_WINDOW_WARM: verify-window PLE rows with and without decode cache warming, bitwise.
        add_executable(strix-hip-ple-window-warm-tests tests/hip_ple_window_warm_tests.hip)
        set_target_properties(strix-hip-ple-window-warm-tests PROPERTIES HIP_STANDARD 20 HIP_STANDARD_REQUIRED ON HIP_ARCHITECTURES "${STRIX_HIP_ARCHS}")
        target_link_libraries(strix-hip-ple-window-warm-tests PRIVATE strix_hip_runtime)
        strix_target_warnings(strix-hip-ple-window-warm-tests)
        add_test(NAME strix-hip-ple-window-warm-tests COMMAND strix-hip-ple-window-warm-tests)

        add_executable(strix-hip-qsa-input-prefetch-tests tests/hip_qsa_input_prefetch_tests.hip)
        set_target_properties(strix-hip-qsa-input-prefetch-tests PROPERTIES HIP_STANDARD 20 HIP_STANDARD_REQUIRED ON HIP_ARCHITECTURES "${STRIX_HIP_ARCHS}")
        target_link_libraries(strix-hip-qsa-input-prefetch-tests PRIVATE strix_hip_runtime)
        strix_target_warnings(strix-hip-qsa-input-prefetch-tests)
        add_test(NAME strix-hip-qsa-input-prefetch-tests COMMAND strix-hip-qsa-input-prefetch-tests)
        add_executable(strix-hip-shared-expert-prefetch-tests tests/hip_shared_expert_prefetch_tests.hip)
        set_target_properties(strix-hip-shared-expert-prefetch-tests PROPERTIES HIP_STANDARD 20 HIP_STANDARD_REQUIRED ON HIP_ARCHITECTURES "${STRIX_HIP_ARCHS}")
        target_link_libraries(strix-hip-shared-expert-prefetch-tests PRIVATE strix_hip_runtime)
        strix_target_warnings(strix-hip-shared-expert-prefetch-tests)
        add_test(NAME strix-hip-shared-expert-prefetch-tests COMMAND strix-hip-shared-expert-prefetch-tests)

        add_executable(strix-hip-q8-weight-projection-organization-tests tests/hip_q8_weight_projection_organization_tests.hip)
        set_target_properties(strix-hip-q8-weight-projection-organization-tests PROPERTIES HIP_STANDARD 20 HIP_STANDARD_REQUIRED ON HIP_ARCHITECTURES "${STRIX_HIP_ARCHS}")
        target_link_libraries(strix-hip-q8-weight-projection-organization-tests PRIVATE strix_hip_runtime)
        strix_target_warnings(strix-hip-q8-weight-projection-organization-tests)
        add_test(NAME strix-hip-q8-weight-projection-organization-tests COMMAND strix-hip-q8-weight-projection-organization-tests)
        foreach(wave8_width IN ITEMS 128 288 480 640 2560)
            add_test(NAME strix-hip-gdn-wave8-q8-${wave8_width}-tests
                COMMAND strix-hip-gdn-launcher-tests ${wave8_width} wave8)
        endforeach()
        foreach(tail_heads IN ITEMS 4 12)
            add_test(NAME strix-hip-gdn-wave8-q8-tail-${tail_heads}-tests
                COMMAND strix-hip-gdn-launcher-tests 2560 wave8 ${tail_heads})
        endforeach()
        foreach(wave8_output_width IN ITEMS 128 288 480 640 2560)
            add_test(NAME strix-hip-gdn-wave8-q8-output-${wave8_output_width}-tests
                COMMAND strix-hip-gdn-launcher-tests ${wave8_output_width} wave8-output)
        endforeach()
        foreach(output_heads IN ITEMS 4 12)
            add_test(NAME strix-hip-gdn-wave8-q8-output-heads-${output_heads}-tests
                COMMAND strix-hip-gdn-launcher-tests 640 wave8-output ${output_heads})
        endforeach()
        add_executable(strix-hip-gdn-lm-wave8-diagnostic-tests tests/hip_gdn_lm_wave8_diagnostic_tests.hip)
        add_executable(strix-hip-shared-expert-rows-diagnostic-tests tests/hip_shared_expert_rows_diagnostic_tests.hip)
        set_target_properties(strix-hip-shared-expert-rows-diagnostic-tests PROPERTIES HIP_STANDARD 20 HIP_STANDARD_REQUIRED ON HIP_ARCHITECTURES "${STRIX_HIP_ARCHS}")
        target_link_libraries(strix-hip-shared-expert-rows-diagnostic-tests PRIVATE strix_hip_runtime)
        strix_target_warnings(strix-hip-shared-expert-rows-diagnostic-tests)
        add_test(NAME strix-hip-shared-expert-rows-diagnostic-tests COMMAND strix-hip-shared-expert-rows-diagnostic-tests)
        add_executable(strix-hip-qpersist-attention-tests tests/hip_qpersist_attention_tests.hip)
        set_target_properties(strix-hip-qpersist-attention-tests PROPERTIES HIP_STANDARD 20 HIP_STANDARD_REQUIRED ON HIP_ARCHITECTURES "${STRIX_HIP_ARCHS}")
        target_link_libraries(strix-hip-qpersist-attention-tests PRIVATE strix_hip_runtime)
        strix_target_warnings(strix-hip-qpersist-attention-tests)
        add_test(NAME strix-hip-qpersist-attention-tests COMMAND strix-hip-qpersist-attention-tests)
        add_executable(strix-hip-shared-router-gate-tests tests/hip_shared_router_gate_tests.hip)
        set_target_properties(strix-hip-shared-router-gate-tests PROPERTIES HIP_STANDARD 20 HIP_STANDARD_REQUIRED ON
            HIP_ARCHITECTURES "${STRIX_HIP_ARCHS}")
        target_include_directories(strix-hip-shared-router-gate-tests PRIVATE src)
        target_link_libraries(strix-hip-shared-router-gate-tests PRIVATE strix_hip_runtime)
        strix_target_warnings(strix-hip-shared-router-gate-tests)
        add_test(NAME strix-hip-shared-router-gate-tests COMMAND strix-hip-shared-router-gate-tests)
        set_tests_properties(strix-hip-shared-router-gate-tests PROPERTIES LABELS "gpu" RUN_SERIAL TRUE TIMEOUT 60)
        add_executable(strix-hip-router-select-tests tests/hip_router_select_tests.hip)
        set_target_properties(strix-hip-router-select-tests PROPERTIES HIP_STANDARD 20 HIP_STANDARD_REQUIRED ON HIP_ARCHITECTURES "${STRIX_HIP_ARCHS}")
        target_link_libraries(strix-hip-router-select-tests PRIVATE strix_hip_runtime)
        strix_target_warnings(strix-hip-router-select-tests)
        add_test(NAME strix-hip-router-select-tests COMMAND strix-hip-router-select-tests 5)
        add_executable(strix-hip-draft-attention-exact-tests tests/hip_draft_attention_exact_tests.hip)
        set_target_properties(strix-hip-draft-attention-exact-tests PROPERTIES HIP_STANDARD 20 HIP_STANDARD_REQUIRED ON HIP_ARCHITECTURES "${STRIX_HIP_ARCHS}")
        target_link_libraries(strix-hip-draft-attention-exact-tests PRIVATE strix_hip_runtime)
        strix_target_warnings(strix-hip-draft-attention-exact-tests)
        add_test(NAME strix-hip-draft-attention-exact-tests COMMAND strix-hip-draft-attention-exact-tests)
        add_executable(strix-hip-qsa-window-attn-v2-tests tests/hip_qsa_window_attn_v2_tests.hip)
        set_target_properties(strix-hip-qsa-window-attn-v2-tests PROPERTIES HIP_STANDARD 20 HIP_STANDARD_REQUIRED ON HIP_ARCHITECTURES "${STRIX_HIP_ARCHS}")
        target_link_libraries(strix-hip-qsa-window-attn-v2-tests PRIVATE strix_hip_runtime)
        strix_target_warnings(strix-hip-qsa-window-attn-v2-tests)
        add_test(NAME strix-hip-qsa-window-attn-v2-tests COMMAND strix-hip-qsa-window-attn-v2-tests)
        add_test(NAME strix-hip-qsa-decode-split-k-tests COMMAND strix-hip-qsa-window-attn-v2-tests split-k)
        add_test(NAME strix-hip-qsa-grouped-split-k-tests COMMAND strix-hip-qsa-window-attn-v2-tests grouped-split-k)
        add_executable(strix-hip-gemv-tree-multi-rows-tests tests/hip_gemv_tree_multi_rows_tests.hip)
        set_target_properties(strix-hip-gemv-tree-multi-rows-tests PROPERTIES HIP_STANDARD 20 HIP_STANDARD_REQUIRED ON HIP_ARCHITECTURES "${STRIX_HIP_ARCHS}")
        target_include_directories(strix-hip-gemv-tree-multi-rows-tests PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
        strix_target_warnings(strix-hip-gemv-tree-multi-rows-tests)
        add_test(NAME strix-hip-gemv-tree-multi-rows-tests COMMAND strix-hip-gemv-tree-multi-rows-tests)
        add_executable(strix-hip-qsa-gqa-reuse-diagnostic-tests tests/hip_qsa_gqa_reuse_diagnostic_tests.hip)
        set_target_properties(strix-hip-qsa-gqa-reuse-diagnostic-tests PROPERTIES HIP_STANDARD 20 HIP_STANDARD_REQUIRED ON HIP_ARCHITECTURES "${STRIX_HIP_ARCHS}")
        target_link_libraries(strix-hip-qsa-gqa-reuse-diagnostic-tests PRIVATE strix_hip_runtime)
        strix_target_warnings(strix-hip-qsa-gqa-reuse-diagnostic-tests)
        add_test(NAME strix-hip-qsa-gqa-reuse-diagnostic-tests COMMAND strix-hip-qsa-gqa-reuse-diagnostic-tests)
        add_executable(strix-hip-moe-batched-activation-diagnostic-tests tests/hip_moe_batched_activation_diagnostic_tests.hip)
        set_target_properties(strix-hip-moe-batched-activation-diagnostic-tests PROPERTIES HIP_STANDARD 20 HIP_STANDARD_REQUIRED ON HIP_ARCHITECTURES "${STRIX_HIP_ARCHS}")
        target_link_libraries(strix-hip-moe-batched-activation-diagnostic-tests PRIVATE strix_hip_runtime)
        strix_target_warnings(strix-hip-moe-batched-activation-diagnostic-tests)
        add_test(NAME strix-hip-moe-batched-activation-diagnostic-tests COMMAND strix-hip-moe-batched-activation-diagnostic-tests)
        add_executable(strix-hip-moe-overlap-dispatcher-tests tests/hip_moe_overlap_dispatcher_tests.hip)
        set_target_properties(strix-hip-moe-overlap-dispatcher-tests PROPERTIES HIP_STANDARD 20 HIP_STANDARD_REQUIRED ON HIP_ARCHITECTURES "${STRIX_HIP_ARCHS}")
        target_link_libraries(strix-hip-moe-overlap-dispatcher-tests PRIVATE strix_hip_runtime)
        strix_target_warnings(strix-hip-moe-overlap-dispatcher-tests)
        add_test(NAME strix-hip-moe-overlap-dispatcher-tests COMMAND strix-hip-moe-overlap-dispatcher-tests)
        add_executable(strix-hip-generation-output-tests tests/hip_generation_output_tests.hip)
        add_executable(strix-hip-gdn-recurrent-layout-diagnostic-tests tests/hip_gdn_recurrent_layout_diagnostic_tests.hip)
        set_target_properties(strix-hip-gdn-recurrent-layout-diagnostic-tests PROPERTIES HIP_STANDARD 20 HIP_STANDARD_REQUIRED ON HIP_ARCHITECTURES "${STRIX_HIP_ARCHS}")
        target_link_libraries(strix-hip-gdn-recurrent-layout-diagnostic-tests PRIVATE strix_hip_runtime)
        strix_target_warnings(strix-hip-gdn-recurrent-layout-diagnostic-tests)
        add_test(NAME strix-hip-gdn-recurrent-layout-diagnostic-tests COMMAND strix-hip-gdn-recurrent-layout-diagnostic-tests)
        set_target_properties(strix-hip-generation-output-tests PROPERTIES HIP_STANDARD 20 HIP_STANDARD_REQUIRED ON HIP_ARCHITECTURES "${STRIX_HIP_ARCHS}")
        target_link_libraries(strix-hip-generation-output-tests PRIVATE strix_hip_runtime)
        strix_target_warnings(strix-hip-generation-output-tests)
        add_test(NAME strix-hip-generation-output-tests COMMAND strix-hip-generation-output-tests)
        add_executable(strix-hip-logprob-partials-tests tests/hip_logprob_partials_tests.hip)
        set_target_properties(strix-hip-logprob-partials-tests PROPERTIES HIP_STANDARD 20 HIP_STANDARD_REQUIRED ON HIP_ARCHITECTURES "${STRIX_HIP_ARCHS}")
        target_link_libraries(strix-hip-logprob-partials-tests PRIVATE strix_hip_runtime strix_core)
        strix_target_warnings(strix-hip-logprob-partials-tests)
        add_test(NAME strix-hip-logprob-partials-tests COMMAND strix-hip-logprob-partials-tests)
        set_target_properties(strix-hip-gdn-lm-wave8-diagnostic-tests PROPERTIES HIP_STANDARD 20 HIP_STANDARD_REQUIRED ON HIP_ARCHITECTURES "${STRIX_HIP_ARCHS}")
        target_link_libraries(strix-hip-gdn-lm-wave8-diagnostic-tests PRIVATE strix_hip_runtime)
        strix_target_warnings(strix-hip-gdn-lm-wave8-diagnostic-tests)
        add_test(NAME strix-hip-gdn-lm-wave8-diagnostic-tests COMMAND strix-hip-gdn-lm-wave8-diagnostic-tests)

        add_executable(
            strix-hip-indexed-attention-launcher-tests
            tests/hip_indexed_attention_launcher_tests.hip
        )
        set_target_properties(
            strix-hip-indexed-attention-launcher-tests
            PROPERTIES
            HIP_STANDARD 20
            HIP_STANDARD_REQUIRED ON
            HIP_ARCHITECTURES "${STRIX_HIP_ARCHS}"
        )
        target_link_libraries(
            strix-hip-indexed-attention-launcher-tests
            PRIVATE strix_hip_runtime
        )
        strix_target_warnings(
            strix-hip-indexed-attention-launcher-tests
        )
        add_test(
            NAME strix-hip-indexed-attention-launcher-tests
            COMMAND strix-hip-indexed-attention-launcher-tests
        )

        add_executable(
            strix-hip-model-residency-tests
            tests/hip_model_residency_tests.cpp
            src/hip_model_residency.cpp
        )
        target_compile_definitions(strix-hip-model-residency-tests PRIVATE STRIX_BUILD_MODEL_RESIDENCY_DIAGNOSTIC=1)
        target_link_libraries(
            strix-hip-model-residency-tests
            PRIVATE strix_hip_runtime
        )
        strix_target_warnings(
            strix-hip-model-residency-tests
        )
        add_test(
            NAME strix-hip-model-residency-tests
            COMMAND strix-hip-model-residency-tests
        )

        add_executable(
            strix-hip-session-snapshot-transfer-tests
            tests/hip_session_snapshot_transfer_tests.cpp
        )
        target_link_libraries(
            strix-hip-session-snapshot-transfer-tests
            PRIVATE strix_hip_runtime
        )
        strix_target_warnings(
            strix-hip-session-snapshot-transfer-tests
        )
        add_test(
            NAME strix-hip-session-snapshot-transfer-tests
            COMMAND strix-hip-session-snapshot-transfer-tests
        )

        add_executable(
            strix-hip-runtime-memory-init-tests
            tests/hip_runtime_memory_init_tests.cpp
        )
        target_link_libraries(
            strix-hip-runtime-memory-init-tests
            PRIVATE strix_hip_runtime
        )
        strix_target_warnings(
            strix-hip-runtime-memory-init-tests
        )
        add_test(
            NAME strix-hip-runtime-memory-init-tests
            COMMAND strix-hip-runtime-memory-init-tests
        )
    endif()
endif()

if(STRIX_ENABLE_HIP_RUNTIME)
    # Two-rank distributed runtime: transports and the device-buffer communicator.
    add_library(strix_dist STATIC ${STRIX_DIST_SOURCES})
    target_include_directories(strix_dist PUBLIC include)
    target_include_directories(strix_dist PRIVATE src)
    target_include_directories(strix_dist SYSTEM PUBLIC "${STRIX_HIP_INCLUDE_DIR}")
    target_compile_features(strix_dist PUBLIC cxx_std_20)
    target_compile_definitions(strix_dist PUBLIC $<$<COMPILE_LANGUAGE:CXX>:__HIP_PLATFORM_AMD__=1>)
    find_package(Threads REQUIRED)
    target_link_libraries(strix_dist PUBLIC "${STRIX_HIP_RUNTIME_LIBRARY}" Threads::Threads PRIVATE strix_serve strix_dist_stream)
    if(STRIX_HAVE_RDMA)
        target_include_directories(strix_dist SYSTEM PRIVATE "${STRIX_INFINIBAND_INCLUDE_DIR}")
        target_link_libraries(strix_dist PRIVATE "${STRIX_IBVERBS_LIBRARY}")
        target_compile_definitions(strix_dist PRIVATE STRIX_HAVE_RDMA=1)
    else()
        target_compile_definitions(strix_dist PRIVATE STRIX_HAVE_RDMA=0)
    endif()
    strix_target_warnings(strix_dist)
    target_link_libraries(strix_hip_runtime PUBLIC strix_dist)
    add_executable(strix-dist-tcp-probe apps/dist_tcp_probe_main.cpp)
    target_link_libraries(strix-dist-tcp-probe PRIVATE strix_dist)
    strix_target_warnings(strix-dist-tcp-probe)
    add_executable(strix-dist-host-exchange-bench apps/dist_host_exchange_bench_main.cpp)
    target_link_libraries(strix-dist-host-exchange-bench PRIVATE strix_dist strix_device_hip)
    strix_target_warnings(strix-dist-host-exchange-bench)
    # The pair transport alone (no model): tagged soak, damage classification, integrity counters per GB.
    add_executable(strix-dist-transport-soak apps/dist_transport_soak_main.cpp)
    target_link_libraries(strix-dist-transport-soak PRIVATE strix_dist strix_device_hip)
    strix_target_warnings(strix-dist-transport-soak)
    add_executable(strix-dist-gpu-probe apps/dist_gpu_probe_main.cpp)
    target_link_libraries(strix-dist-gpu-probe PRIVATE strix_dist strix_xport strix_device_hip)
    strix_target_warnings(strix-dist-gpu-probe)
    if(BUILD_TESTING)
        add_executable(strix-dist-transport-tests tests/dist_transport_tests.cpp)
        add_executable(strix-dist-crc32c-tests tests/dist_crc32c_tests.cpp)
        target_compile_features(strix-dist-crc32c-tests PRIVATE cxx_std_20)
        strix_target_warnings(strix-dist-crc32c-tests)
        add_test(NAME strix-dist-crc32c-tests COMMAND strix-dist-crc32c-tests)
        # Split-producer chunk frames (xport::Channel::split_head): selftest (memory pair, bytewise) + usb4 pair bench
        add_executable(strix-hip-xport-split-frame-bench tests/hip_xport_split_frame_bench.hip)
        target_link_libraries(strix-hip-xport-split-frame-bench PRIVATE strix_dist strix_xport)
        target_include_directories(strix-hip-xport-split-frame-bench PRIVATE src include)
        # Bounded device wait of the channel consumer (wait_view budget + sticky abort word): one GPU, no transport
        add_executable(strix-hip-xport-bounded-wait-tests tests/hip_xport_bounded_wait_tests.hip)
        target_link_libraries(strix-hip-xport-bounded-wait-tests PRIVATE strix_dist strix_xport)
        target_include_directories(strix-hip-xport-bounded-wait-tests PRIVATE src include)
        # Host control messages on the shared channel (exchange_host): one GPU, memory pair, interleaved with device messages
        add_executable(strix-hip-xport-host-exchange-tests tests/hip_xport_host_exchange_tests.hip)
        target_link_libraries(strix-hip-xport-host-exchange-tests PRIVATE strix_dist strix_xport)
        target_include_directories(strix-hip-xport-host-exchange-tests PRIVATE src include)
        # Exchange pack / join kernels (exchange_join_hip.hpp) against the host reference: one GPU, no transport
        add_executable(strix-hip-xport-exchange-join-tests tests/hip_xport_exchange_join_tests.hip)
        target_link_libraries(strix-hip-xport-exchange-join-tests PRIVATE strix_dist strix_xport)
        target_include_directories(strix-hip-xport-exchange-join-tests PRIVATE src include)
        add_executable(strix-hip-dist-hostpath-tests tests/hip_dist_hostpath_tests.cpp)
        target_link_libraries(strix-hip-dist-hostpath-tests PRIVATE strix_dist)
        strix_target_warnings(strix-hip-dist-hostpath-tests)
        target_link_libraries(strix-dist-transport-tests PRIVATE strix_dist)
        strix_target_warnings(strix-dist-transport-tests)
        add_test(NAME strix-dist-transport-tests COMMAND strix-dist-transport-tests)
        add_executable(strix-hip-dist-gpu-direct-tests tests/hip_dist_gpu_direct_tests.cpp)
        add_executable(strix-hip-dist-host-copy-tests tests/hip_dist_host_copy_tests.cpp)
        add_executable(strix-hip-staged-ready-tests tests/hip_staged_ready_tests.cpp)
        target_link_libraries(strix-hip-staged-ready-tests PRIVATE strix_dist)
        strix_target_warnings(strix-hip-staged-ready-tests)
        add_executable(strix-hip-dist-crc-defer-tests tests/hip_dist_crc_defer_tests.cpp)
        target_link_libraries(strix-hip-dist-crc-defer-tests PRIVATE strix_dist)
        strix_target_warnings(strix-hip-dist-crc-defer-tests)
        target_link_libraries(strix-hip-dist-host-copy-tests PRIVATE strix_dist)
        strix_target_warnings(strix-hip-dist-host-copy-tests)
        target_link_libraries(strix-hip-dist-gpu-direct-tests PRIVATE strix_dist)
        strix_target_warnings(strix-hip-dist-gpu-direct-tests)
    endif()
endif()
endif()  # NOT STRIX_CUDA_DS41_ONLY

# Embed the model declaration so deployed binaries need no source tree.
set(_tier_model "${CMAKE_CURRENT_SOURCE_DIR}/models/deepseek-v4.1-flash.toml")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${_tier_model}")
file(READ "${_tier_model}" _tier_text)
file(CONFIGURE OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/ds41_tier.inc" CONTENT "R\"tier(${_tier_text})tier\"")
add_library(strix_runtime_tier STATIC src/core/runtime_tier_plan.cpp src/ds41_tier_order.cpp)
target_include_directories(strix_runtime_tier PUBLIC include PRIVATE "${CMAKE_CURRENT_BINARY_DIR}")
target_compile_features(strix_runtime_tier PUBLIC cxx_std_20)
target_link_libraries(strix_runtime_tier PUBLIC strix_model_description)
strix_target_warnings(strix_runtime_tier)
if(BUILD_TESTING)
    add_executable(strix-runtime-tier-plan-tests tests/runtime_tier_plan_tests.cpp)
    target_link_libraries(strix-runtime-tier-plan-tests PRIVATE strix_runtime_tier)
    strix_target_warnings(strix-runtime-tier-plan-tests)
    add_test(NAME strix-runtime-tier-plan-tests COMMAND strix-runtime-tier-plan-tests
        "${CMAKE_CURRENT_SOURCE_DIR}/models/nemochonk_flash_422b.toml")
endif()

# ---- qwen35 model family module (optional; host contract only, backends consume include/strix/qwen35/config.hpp) ----
if(STRIX_FAMILY_QWEN35)
add_library(strix_family_qwen35 STATIC src/qwen35/config.cpp src/qwen35/family.cpp)
target_link_libraries(strix_family_qwen35 PUBLIC strix_core)
strix_target_warnings(strix_family_qwen35)
if(BUILD_TESTING)
    add_executable(strix-qwen35-config-tests tests/qwen35_config_tests.cpp)
    target_link_libraries(strix-qwen35-config-tests PRIVATE strix_family_qwen35)
    strix_target_warnings(strix-qwen35-config-tests)
    add_test(NAME strix-qwen35-config-tests COMMAND strix-qwen35-config-tests)
    set_tests_properties(strix-qwen35-config-tests PROPERTIES LABELS "cpu;model" TIMEOUT 30)
    # Looped depth of the decode CLI and the server (strix/qwen35/hip_loop_cli.hpp): the one arithmetic resolver
    # of both entry points and the server's route admission, on the host.
    if(TARGET strix_model_preset)
        add_executable(strix-qwen35-hip-loop-cli-tests tests/qwen35_hip_loop_cli_tests.cpp)
        target_link_libraries(strix-qwen35-hip-loop-cli-tests PRIVATE strix_family_qwen35 strix_model_preset strix_serve_json strix_weight_archive)
        strix_target_warnings(strix-qwen35-hip-loop-cli-tests)
        add_test(NAME strix-qwen35-hip-loop-cli-tests COMMAND strix-qwen35-hip-loop-cli-tests "${CMAKE_CURRENT_SOURCE_DIR}")
        set_tests_properties(strix-qwen35-hip-loop-cli-tests PROPERTIES LABELS "cpu;profile" TIMEOUT 30)
    endif()
    add_subdirectory(tests/qwen35_host_guards)
endif()
endif()

# The model generator and profile catalogue need host resolver metadata even in builds
# without the DeepSeek inference family.
add_library(strix_ds41_rtx_profile STATIC src/ds41_rtx_profile.cpp)
target_include_directories(strix_ds41_rtx_profile PUBLIC include)
target_compile_features(strix_ds41_rtx_profile PUBLIC cxx_std_20)
strix_target_warnings(strix_ds41_rtx_profile)

# Shared by the transport probe and the host lane tests.
if(STRIX_FAMILY_DEEPSEEK41 OR BUILD_TESTING)
    add_library(strix_handoff_transport OBJECT src/handoff.cpp src/bp_codec.cpp)
    target_include_directories(strix_handoff_transport PUBLIC include)
    target_compile_features(strix_handoff_transport PUBLIC cxx_std_20)
    target_link_libraries(strix_handoff_transport PUBLIC Threads::Threads)
    if(WIN32)
        target_link_libraries(strix_handoff_transport PUBLIC ws2_32)
    endif()
    strix_target_warnings(strix_handoff_transport)
endif()

# ---- deepseek41 model family module (optional) ----
if(STRIX_FAMILY_DEEPSEEK41)
add_library(strix_family_deepseek41 STATIC src/deepseek41_model.cpp src/deepseek41_plan.cpp src/deepseek41_family.cpp)
target_link_libraries(strix_family_deepseek41 PUBLIC strix_core)
strix_target_warnings(strix_family_deepseek41)
add_executable(strix-deepseek41-inspect apps/deepseek41_inspect_main.cpp)
target_link_libraries(strix-deepseek41-inspect PRIVATE strix_family_deepseek41)
strix_target_warnings(strix-deepseek41-inspect)
# Host contract/graph inspection only; execution never consumes description data.
add_library(strix_deepseek41_model_description STATIC src/deepseek41_model_description.cpp src/model_graph/deepseek41_adapter.cpp)
target_link_libraries(strix_deepseek41_model_description PUBLIC strix_family_deepseek41 strix_model_description strix_model_graph)
strix_target_warnings(strix_deepseek41_model_description)
add_executable(strix-deepseek41-model-describe apps/model_describe_main.cpp)
target_link_libraries(strix-deepseek41-model-describe PRIVATE strix_deepseek41_model_description)
strix_target_warnings(strix-deepseek41-model-describe)
if(BUILD_TESTING)
    add_executable(strix-deepseek41-model-description-tests tests/deepseek41_model_description_tests.cpp)
    target_link_libraries(strix-deepseek41-model-description-tests PRIVATE strix_deepseek41_model_description)
    strix_target_warnings(strix-deepseek41-model-description-tests)
    add_test(NAME strix-deepseek41-model-description-tests COMMAND strix-deepseek41-model-description-tests
        "${CMAKE_CURRENT_SOURCE_DIR}/models/deepseek-v4.1-flash.toml")
    set_tests_properties(strix-deepseek41-model-description-tests PROPERTIES LABELS "cpu;model-description")
    add_executable(strix-deepseek41-plan-tests tests/deepseek41_plan_tests.cpp)
    add_executable(strix-deepseek41-model-graph-tests tests/deepseek41_model_graph_tests.cpp)
    target_link_libraries(strix-deepseek41-model-graph-tests PRIVATE strix_deepseek41_model_description)
    strix_target_warnings(strix-deepseek41-model-graph-tests)
    add_test(NAME strix-deepseek41-model-graph-tests COMMAND strix-deepseek41-model-graph-tests)
    set_tests_properties(strix-deepseek41-model-graph-tests PROPERTIES LABELS "cpu;model-graph;plan")
    target_link_libraries(strix-deepseek41-plan-tests PRIVATE strix_family_deepseek41)
    strix_target_warnings(strix-deepseek41-plan-tests)
    add_test(NAME strix-deepseek41-plan-tests COMMAND strix-deepseek41-plan-tests)
    add_executable(strix-deepseek41-model-tests tests/deepseek41_model_tests.cpp)
    target_link_libraries(strix-deepseek41-model-tests PRIVATE strix_family_deepseek41)
    strix_target_warnings(strix-deepseek41-model-tests)
    add_test(NAME strix-deepseek41-model-tests COMMAND strix-deepseek41-model-tests)
endif()
# deepseek41 weight/cache formats: isolated host and device TUs with strict arithmetic flags.
add_library(strix_ds41_formats STATIC src/ds41_formats.cpp src/ds41_moe.cpp src/ds41_packed.cpp src/ds41_expert_tp.cpp)
target_include_directories(strix_ds41_formats PUBLIC include)
target_compile_features(strix_ds41_formats PUBLIC cxx_std_20)
strix_target_warnings(strix_ds41_formats)
if(MSVC)
    target_compile_definitions(strix_ds41_formats PRIVATE _CRT_SECURE_NO_WARNINGS)
endif()
if(NOT MSVC)
    target_compile_options(strix_ds41_formats PRIVATE -ffp-contract=off)
endif()
if(BUILD_TESTING)
    add_executable(strix-ds41-formats-tests tests/ds41_formats_tests.cpp)
    target_link_libraries(strix-ds41-formats-tests PRIVATE strix_ds41_formats)
    strix_target_warnings(strix-ds41-formats-tests)
    if(NOT MSVC)
        target_compile_options(strix-ds41-formats-tests PRIVATE -ffp-contract=off)
    endif()
    add_test(NAME strix-ds41-formats-tests COMMAND strix-ds41-formats-tests)
    add_executable(strix-ds41-expert-tp-tests tests/ds41_expert_tp_tests.cpp)
    target_link_libraries(strix-ds41-expert-tp-tests PRIVATE strix_ds41_formats)
    strix_target_warnings(strix-ds41-expert-tp-tests)
    if(NOT MSVC)
        target_compile_options(strix-ds41-expert-tp-tests PRIVATE -ffp-contract=off)
    endif()
    add_test(NAME strix-ds41-expert-tp-tests COMMAND strix-ds41-expert-tp-tests)
    add_executable(strix-ds41-packed-tests tests/ds41_packed_tests.cpp)
    target_link_libraries(strix-ds41-packed-tests PRIVATE strix_ds41_formats)
    strix_target_warnings(strix-ds41-packed-tests)
    add_test(NAME strix-ds41-packed-tests COMMAND strix-ds41-packed-tests)
endif()
# deepseek41 native FP8 dense weights of the original checkpoint: safetensors reader and the exact product reference.
add_library(strix_ds41_native_fp8 STATIC src/ds41_native_fp8.cpp)
target_link_libraries(strix_ds41_native_fp8 PUBLIC strix_ds41_formats strix_serve_json)
strix_target_warnings(strix_ds41_native_fp8)
if(NOT MSVC)
    target_compile_options(strix_ds41_native_fp8 PRIVATE -ffp-contract=off)
endif()
if(BUILD_TESTING AND NOT STRIX_CUDA_DS41_ONLY)  # strix_serve is not configured there
    add_executable(strix-ds41-native-fp8-tests tests/ds41_native_fp8_tests.cpp)
    target_link_libraries(strix-ds41-native-fp8-tests PRIVATE strix_ds41_native_fp8)
    strix_target_warnings(strix-ds41-native-fp8-tests)
    if(NOT MSVC)
        target_compile_options(strix-ds41-native-fp8-tests PRIVATE -ffp-contract=off)
    endif()
    add_test(NAME strix-ds41-native-fp8-tests COMMAND strix-ds41-native-fp8-tests)
endif()
# deepseek41 trellis dense sites (ds41_trellis.hpp, identity ds41-trellis-k5-v1): the pack reader and slicer (host).
add_library(strix_ds41_trellis STATIC src/ds41_trellis.cpp src/ds41_k2_experts.cpp)
target_link_libraries(strix_ds41_trellis PUBLIC strix_ds41_native_fp8)
target_include_directories(strix_ds41_trellis PRIVATE src)  # moe_core/exl3_lane_window.hpp (host split policy)
strix_target_warnings(strix_ds41_trellis)
if(BUILD_TESTING AND NOT STRIX_CUDA_DS41_ONLY)
    # K2 routed-expert pack loader (ds41_k2_experts.hpp) + shared EXL3 lane-window / split-policy traits (host only)
    add_executable(strix-ds41-k2-experts-tests tests/ds41_k2_experts_tests.cpp)
    target_link_libraries(strix-ds41-k2-experts-tests PRIVATE strix_ds41_trellis)
    target_include_directories(strix-ds41-k2-experts-tests PRIVATE src)
    strix_target_warnings(strix-ds41-k2-experts-tests)
    add_test(NAME strix-ds41-k2-experts-tests COMMAND strix-ds41-k2-experts-tests)
    # K2 / K1 allocator under a byte budget and the mixed pack builder (tools/ds41_k2k1_plan.py; CPU)
    strix_find_python_interpreter(QUIET)
    if(Python3_Interpreter_FOUND)
        add_test(NAME strix-ds41-k2k1-plan-tests COMMAND ${Python3_EXECUTABLE} -B ${CMAKE_CURRENT_SOURCE_DIR}/tests/ds41_k2k1_plan_tests.py)
        set_tests_properties(strix-ds41-k2k1-plan-tests PROPERTIES LABELS "cpu" TIMEOUT 120)
    endif()
endif()
if(BUILD_TESTING AND NOT STRIX_CUDA_DS41_ONLY)  # strix_serve is not configured there
    # site bytes, step / configuration identities under single packs and mixes, the weights namespace (host only)
    add_executable(strix-ds41-trellis-identity-tests tests/ds41_trellis_identity_tests.cpp)
    target_link_libraries(strix-ds41-trellis-identity-tests PRIVATE strix_ds41_trellis)
    strix_target_warnings(strix-ds41-trellis-identity-tests)
    add_test(NAME strix-ds41-trellis-identity-tests COMMAND strix-ds41-trellis-identity-tests)
endif()
# deepseek41 hot-expert placement: reader of the versioned placement file and the local/remote split of a layer's
# routed rows under the canonical combine (host only).
add_library(strix_ds41_hot_placement STATIC src/ds41_hot_placement.cpp)
target_include_directories(strix_ds41_hot_placement PUBLIC include)
target_compile_features(strix_ds41_hot_placement PUBLIC cxx_std_20)
target_link_libraries(strix_ds41_hot_placement PUBLIC strix_serve_json)
strix_target_warnings(strix_ds41_hot_placement)
if(BUILD_TESTING)
    add_executable(strix-ds41-hot-placement-tests tests/ds41_hot_placement_tests.cpp)
    target_link_libraries(strix-ds41-hot-placement-tests PRIVATE strix_ds41_hot_placement)
    strix_target_warnings(strix-ds41-hot-placement-tests)
    if(NOT MSVC)
        target_compile_options(strix-ds41-hot-placement-tests PRIVATE -ffp-contract=off)
    endif()
    add_test(NAME strix-ds41-hot-placement-tests COMMAND strix-ds41-hot-placement-tests)
endif()
# Shared Engram component (hashed n-gram memory, any family): Spec, hash, row reader, row decode. Host, vendor-free.
find_package(Threads REQUIRED)
add_library(strix_engram STATIC src/engram/spec.cpp src/engram/hasher.cpp src/engram/row_reader.cpp src/engram/read_ahead.cpp)
target_include_directories(strix_engram PUBLIC include PRIVATE src)
target_compile_features(strix_engram PUBLIC cxx_std_20)
target_link_libraries(strix_engram PUBLIC Threads::Threads)
strix_target_warnings(strix_engram)
# Hy4-flash Engram adapter: the shared Spec from the pack metadata (no hashing code).
add_library(strix_hy4_engram STATIC src/hy4/hy4_engram_spec.cpp)
target_link_libraries(strix_hy4_engram PUBLIC strix_engram)
strix_target_warnings(strix_hy4_engram)
# deepseek41 layer sites (mHC, norms, RoPE, projection sites, embedding/head, Engram): host reference
# and the DS41 Engram adapter of strix_engram, with the same strict arithmetic flags as the formats.
add_library(strix_ds41_layer STATIC src/ds41_layer.cpp src/ds41_engram.cpp)
target_include_directories(strix_ds41_layer PUBLIC include)
target_compile_features(strix_ds41_layer PUBLIC cxx_std_20)
target_link_libraries(strix_ds41_layer PUBLIC strix_engram strix_ds41_formats strix_family_deepseek41 Threads::Threads)
strix_target_warnings(strix_ds41_layer)
if(NOT MSVC)
    target_compile_options(strix_ds41_layer PRIVATE -ffp-contract=off)
endif()
if(BUILD_TESTING)
    add_executable(strix-ds41-layer-tests tests/ds41_layer_tests.cpp)
    target_link_libraries(strix-ds41-layer-tests PRIVATE strix_ds41_layer)
    strix_target_warnings(strix-ds41-layer-tests)
    if(NOT MSVC)
        target_compile_options(strix-ds41-layer-tests PRIVATE -ffp-contract=off)
    endif()
    add_test(NAME strix-ds41-layer-tests COMMAND strix-ds41-layer-tests)
    add_executable(strix-engram-core-tests tests/engram_core_tests.cpp)
    target_link_libraries(strix-engram-core-tests PRIVATE strix_ds41_layer)
    if(TARGET strix_hy4_engram)  # the Hy4 Spec adapter (model package) adds its fixture when present
        target_link_libraries(strix-engram-core-tests PRIVATE strix_hy4_engram)
        target_compile_definitions(strix-engram-core-tests PRIVATE STRIX_ENGRAM_HY4=1)
    endif()
    strix_target_warnings(strix-engram-core-tests)
    add_test(NAME strix-engram-core-tests COMMAND strix-engram-core-tests)
    add_executable(strix-engram-inject-tests tests/engram_inject_tests.cpp)
    target_link_libraries(strix-engram-inject-tests PRIVATE strix_ds41_layer)
    strix_target_warnings(strix-engram-inject-tests)
    # Bitwise declared-order checks: the transcribed reference and the header-inline shared reference compile in this
    # TU, the re-bound ds41::engram_inject in strix_ds41_layer (-ffp-contract=off). Without the same flag a toolchain
    # whose target has FMA fuses multiply-adds in this TU only and the arms differ.
    if(NOT MSVC)
        target_compile_options(strix-engram-inject-tests PRIVATE -ffp-contract=off)
    endif()
    add_test(NAME strix-engram-inject-tests COMMAND strix-engram-inject-tests)
    add_executable(strix-engram-row-prep-tests tests/engram_row_prep_tests.cpp)
    target_link_libraries(strix-engram-row-prep-tests PRIVATE strix_ds41_layer)
    strix_target_warnings(strix-engram-row-prep-tests)
    add_test(NAME strix-engram-row-prep-tests COMMAND strix-engram-row-prep-tests)
    add_executable(strix-ds41-engram-reader-bench tests/ds41_engram_reader_bench.cpp)
    target_link_libraries(strix-ds41-engram-reader-bench PRIVATE strix_ds41_layer)
    strix_target_warnings(strix-ds41-engram-reader-bench)
    if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
        add_executable(strix-ds41-engram-cache-tests tests/ds41_engram_cache_tests.cpp)
        target_link_libraries(strix-ds41-engram-cache-tests PRIVATE strix_ds41_layer)
        strix_target_warnings(strix-ds41-engram-cache-tests)
        add_test(NAME strix-ds41-engram-cache-tests COMMAND strix-ds41-engram-cache-tests)
        add_executable(strix-ds41-engram-trace-bench tests/ds41_engram_trace_bench.cpp)
        target_link_libraries(strix-ds41-engram-trace-bench PRIVATE strix_ds41_layer)
        strix_target_warnings(strix-ds41-engram-trace-bench)
    endif()
endif()
# deepseek41 decode attention: isolated host references and device kernels with strict arithmetic flags.
add_library(strix_ds41_attention STATIC src/ds41_attention.cpp)
target_include_directories(strix_ds41_attention PUBLIC include)
target_link_libraries(strix_ds41_attention PUBLIC strix_family_deepseek41)
if(BUILD_TESTING)
    add_executable(strix-hc-contract-tests tests/hc_contract_tests.cpp)
    target_link_libraries(strix-hc-contract-tests PRIVATE strix_hc strix_ds41_layer)
    strix_target_warnings(strix-hc-contract-tests)
    if(NOT MSVC)
        target_compile_options(strix-hc-contract-tests PRIVATE -ffp-contract=off)
    endif()
    add_test(NAME strix-hc-contract-tests COMMAND strix-hc-contract-tests)
    add_executable(strix-hc-coeff-bank-tests tests/hc_coeff_bank_tests.cpp)
    target_include_directories(strix-hc-coeff-bank-tests PRIVATE include)
    target_compile_features(strix-hc-coeff-bank-tests PRIVATE cxx_std_20)
    strix_target_warnings(strix-hc-coeff-bank-tests)
    add_test(NAME strix-hc-coeff-bank-tests COMMAND strix-hc-coeff-bank-tests)
    set_tests_properties(strix-hc-coeff-bank-tests PROPERTIES LABELS cpu)
    add_executable(strix-qsa-shape-tests tests/qsa_shape_tests.cpp)
    target_include_directories(strix-qsa-shape-tests PRIVATE include)
    target_compile_features(strix-qsa-shape-tests PRIVATE cxx_std_20)
    strix_target_warnings(strix-qsa-shape-tests)
    add_test(NAME strix-qsa-shape-tests COMMAND strix-qsa-shape-tests)
    set_tests_properties(strix-qsa-shape-tests PROPERTIES LABELS cpu)

    add_executable(strix-qsa-index-mapping-cells-tests tests/qsa_index_mapping_cells_tests.cpp)
    target_include_directories(strix-qsa-index-mapping-cells-tests PRIVATE include tests)
    target_compile_features(strix-qsa-index-mapping-cells-tests PRIVATE cxx_std_20)
    strix_target_warnings(strix-qsa-index-mapping-cells-tests)
    add_test(NAME strix-qsa-index-mapping-cells-tests COMMAND strix-qsa-index-mapping-cells-tests)
    set_tests_properties(strix-qsa-index-mapping-cells-tests PROPERTIES LABELS cpu)

    add_executable(strix-shared-pre-case-select-tests tests/shared_pre_case_select_tests.cpp)
    target_include_directories(strix-shared-pre-case-select-tests PRIVATE tests)
    target_compile_features(strix-shared-pre-case-select-tests PRIVATE cxx_std_20)
    strix_target_warnings(strix-shared-pre-case-select-tests)
    add_test(NAME strix-shared-pre-case-select-tests COMMAND strix-shared-pre-case-select-tests)
    set_tests_properties(strix-shared-pre-case-select-tests PROPERTIES LABELS cpu)
    add_executable(strix-hc-geometry-tests tests/hc_geometry_tests.cpp)
    target_include_directories(strix-hc-geometry-tests PRIVATE include src)
    target_compile_features(strix-hc-geometry-tests PRIVATE cxx_std_20)
    strix_target_warnings(strix-hc-geometry-tests)
    if(MSVC)
        target_compile_options(strix-hc-geometry-tests PRIVATE /fp:strict)
    else()
        target_compile_options(strix-hc-geometry-tests PRIVATE -fno-fast-math -ffp-contract=off)
    endif()
    add_test(NAME strix-hc-geometry-tests COMMAND strix-hc-geometry-tests)
    set_tests_properties(strix-hc-geometry-tests PROPERTIES LABELS cpu)
    add_executable(strix-hc-out16-form-tests tests/hc_out16_form_tests.cpp)
    target_include_directories(strix-hc-out16-form-tests PRIVATE include src)
    target_compile_features(strix-hc-out16-form-tests PRIVATE cxx_std_20)
    strix_target_warnings(strix-hc-out16-form-tests)
    if(MSVC)
        target_compile_options(strix-hc-out16-form-tests PRIVATE /fp:strict)
    else()
        target_compile_options(strix-hc-out16-form-tests PRIVATE -fno-fast-math -ffp-contract=off)
    endif()
    add_test(NAME strix-hc-out16-form-tests COMMAND strix-hc-out16-form-tests)
    set_tests_properties(strix-hc-out16-form-tests PROPERTIES LABELS cpu)
    add_executable(strix-hc-out16-preload-tests tests/hc_out16_preload_tests.cpp)
    target_include_directories(strix-hc-out16-preload-tests PRIVATE include src)
    target_compile_features(strix-hc-out16-preload-tests PRIVATE cxx_std_20)
    strix_target_warnings(strix-hc-out16-preload-tests)
    add_test(NAME strix-hc-out16-preload-tests COMMAND strix-hc-out16-preload-tests)
    set_tests_properties(strix-hc-out16-preload-tests PROPERTIES LABELS cpu)
    add_executable(strix-hc-projection-tile-tests tests/hc_projection_tile_tests.cpp)
    target_include_directories(strix-hc-projection-tile-tests PRIVATE include src)
    target_compile_features(strix-hc-projection-tile-tests PRIVATE cxx_std_20)
    strix_target_warnings(strix-hc-projection-tile-tests)
    if(MSVC)
        target_compile_options(strix-hc-projection-tile-tests PRIVATE /fp:strict)
    else()
        target_compile_options(strix-hc-projection-tile-tests PRIVATE -fno-fast-math -ffp-contract=off)
    endif()
    add_test(NAME strix-hc-projection-tile-tests COMMAND strix-hc-projection-tile-tests)
    set_tests_properties(strix-hc-projection-tile-tests PROPERTIES LABELS cpu)
    add_executable(strix-qsa-cache-only-tests tests/qsa_cache_only_tests.cpp)
    target_link_libraries(strix-qsa-cache-only-tests PRIVATE strix_core)
    target_compile_features(strix-qsa-cache-only-tests PRIVATE cxx_std_20)
    strix_target_warnings(strix-qsa-cache-only-tests)
    add_test(NAME strix-qsa-cache-only-tests COMMAND strix-qsa-cache-only-tests)
    add_test(NAME strix-qsa-cache-only-opt-in-tests COMMAND strix-qsa-cache-only-tests opt-in)
    add_test(NAME strix-qsa-cache-only-master-off-tests COMMAND strix-qsa-cache-only-tests master-off)
    set_tests_properties(strix-qsa-cache-only-tests strix-qsa-cache-only-opt-in-tests
        strix-qsa-cache-only-master-off-tests PROPERTIES LABELS cpu)
    set_tests_properties(strix-qsa-cache-only-opt-in-tests PROPERTIES
        ENVIRONMENT "STRIX_QSA_CACHE_ONLY_SKIP_Q=1;STRIX_QSA_FINAL_CONE=1")
    set_tests_properties(strix-qsa-cache-only-master-off-tests PROPERTIES
        ENVIRONMENT "STRIX_QSA_CACHE_ONLY_SKIP_Q=1;STRIX_QSA_FINAL_CONE=1;STRIX_QPF2K_DEFAULTS=0")
    add_executable(strix-strided-ahead-tests tests/strided_ahead_tests.cpp)
    target_include_directories(strix-strided-ahead-tests PRIVATE src)
    target_compile_features(strix-strided-ahead-tests PRIVATE cxx_std_20)
    strix_target_warnings(strix-strided-ahead-tests)
    if(MSVC)
        target_compile_options(strix-strided-ahead-tests PRIVATE /fp:strict)
    else()
        target_compile_options(strix-strided-ahead-tests PRIVATE -fno-fast-math -ffp-contract=off)
    endif()
    add_test(NAME strix-strided-ahead-tests COMMAND strix-strided-ahead-tests)
    set_tests_properties(strix-strided-ahead-tests PROPERTIES LABELS cpu)
    add_executable(strix-hc-lane-chain-tests tests/hc_lane_chain_tests.cpp)
    target_include_directories(strix-hc-lane-chain-tests PRIVATE include src)
    target_compile_features(strix-hc-lane-chain-tests PRIVATE cxx_std_20)
    strix_target_warnings(strix-hc-lane-chain-tests)
    if(MSVC)
        target_compile_options(strix-hc-lane-chain-tests PRIVATE /fp:strict)
    else()
        target_compile_options(strix-hc-lane-chain-tests PRIVATE -ffp-contract=off -fno-fast-math)
    endif()
    if(MSVC)
        target_compile_options(strix-hc-lane-chain-tests PRIVATE /fp:strict)
    else()
        target_compile_options(strix-hc-lane-chain-tests PRIVATE -fno-fast-math -ffp-contract=off)
    endif()
    add_test(NAME strix-hc-lane-chain-tests COMMAND strix-hc-lane-chain-tests)
    set_tests_properties(strix-hc-lane-chain-tests PROPERTIES LABELS cpu)
    add_executable(strix-hc-cohort-wmma-tests tests/hc_cohort_wmma_tests.cpp)
    target_include_directories(strix-hc-cohort-wmma-tests PRIVATE include src)
    target_compile_features(strix-hc-cohort-wmma-tests PRIVATE cxx_std_20)
    strix_target_warnings(strix-hc-cohort-wmma-tests)
    add_test(NAME strix-hc-cohort-wmma-tests COMMAND strix-hc-cohort-wmma-tests)
    set_tests_properties(strix-hc-cohort-wmma-tests PROPERTIES LABELS cpu)

    add_executable(strix-hc-packed-forms-tests tests/hc_packed_forms_tests.cpp)
    target_include_directories(strix-hc-packed-forms-tests PRIVATE include src)
    target_compile_features(strix-hc-packed-forms-tests PRIVATE cxx_std_20)
    strix_target_warnings(strix-hc-packed-forms-tests)
    if(MSVC)
        target_compile_options(strix-hc-packed-forms-tests PRIVATE /fp:strict)
    else()
        target_compile_options(strix-hc-packed-forms-tests PRIVATE -fno-fast-math -ffp-contract=off)
    endif()
    add_test(NAME strix-hc-packed-forms-tests COMMAND strix-hc-packed-forms-tests)
    set_tests_properties(strix-hc-packed-forms-tests PROPERTIES LABELS cpu)
    add_executable(strix-hc-projection-tests tests/hc_projection_tests.cpp)
    target_include_directories(strix-hc-projection-tests PRIVATE include src)
    target_compile_features(strix-hc-projection-tests PRIVATE cxx_std_20)
    strix_target_warnings(strix-hc-projection-tests)
    if(MSVC)
        target_compile_options(strix-hc-projection-tests PRIVATE /fp:strict)
    else()
        target_compile_options(strix-hc-projection-tests PRIVATE -fno-fast-math -ffp-contract=off)
    endif()
    add_test(NAME strix-hc-projection-tests COMMAND strix-hc-projection-tests)
    set_tests_properties(strix-hc-projection-tests PROPERTIES LABELS cpu)
    # Shared CUDA HC projection schedule (src/cuda/core/hc_projection.cuh) replayed on the host vs the scalar oracle.
    add_executable(strix-hc-projection-schedule-tests tests/hc_projection_schedule_tests.cpp)
    target_include_directories(strix-hc-projection-schedule-tests PRIVATE include src)
    target_compile_features(strix-hc-projection-schedule-tests PRIVATE cxx_std_20)
    strix_target_warnings(strix-hc-projection-schedule-tests)
    if(MSVC)
        target_compile_options(strix-hc-projection-schedule-tests PRIVATE /fp:strict)
    else()
        target_compile_options(strix-hc-projection-schedule-tests PRIVATE -fno-fast-math -ffp-contract=off)
    endif()
    add_test(NAME strix-hc-projection-schedule-tests COMMAND strix-hc-projection-schedule-tests)
    set_tests_properties(strix-hc-projection-schedule-tests PROPERTIES LABELS cpu)
    # Serial-lane route projection plan + both CUDA forms (src/cuda/core/router_logit_projection_serial.cuh) replayed on the host
    # vs RouteLaneDot<RouteAccFma, 1> (include/strix/moe/router_logit_projection.hpp).
    add_executable(strix-route-serial-plan-tests tests/route_serial_plan_tests.cpp)
    target_include_directories(strix-route-serial-plan-tests PRIVATE include src)
    target_compile_features(strix-route-serial-plan-tests PRIVATE cxx_std_20)
    strix_target_warnings(strix-route-serial-plan-tests)
    if(MSVC)
        target_compile_options(strix-route-serial-plan-tests PRIVATE /fp:strict)
    else()
        target_compile_options(strix-route-serial-plan-tests PRIVATE -fno-fast-math -ffp-contract=off)
    endif()
    add_test(NAME strix-route-serial-plan-tests COMMAND strix-route-serial-plan-tests)
    set_tests_properties(strix-route-serial-plan-tests PROPERTIES LABELS "cpu;moe;exactness")
endif()
target_compile_features(strix_ds41_attention PUBLIC cxx_std_20)
strix_target_warnings(strix_ds41_attention)
if(NOT MSVC)
    target_compile_options(strix_ds41_attention PRIVATE -ffp-contract=off)
endif()
if(BUILD_TESTING)
    add_executable(strix-ds41-attention-tests tests/ds41_attention_tests.cpp)
    target_link_libraries(strix-ds41-attention-tests PRIVATE strix_ds41_attention strix_ds41_formats)
    strix_target_warnings(strix-ds41-attention-tests)
    if(NOT MSVC)
        target_compile_options(strix-ds41-attention-tests PRIVATE -ffp-contract=off)
    endif()
    add_test(NAME strix-ds41-attention-tests COMMAND strix-ds41-attention-tests)
endif()
if(STRIX_ENABLE_HIP_RUNTIME)
    add_library(strix_ds41_attention_hip STATIC src/hip_ds41_attention.hip)
    target_link_libraries(strix_ds41_attention_hip PUBLIC strix_ds41_attention "${STRIX_HIP_RUNTIME_LIBRARY}")
    target_include_directories(strix_ds41_attention_hip PUBLIC include "${STRIX_HIP_INCLUDE_DIR}")
    set(strix_ds41_attention_hip_targets strix_ds41_attention_hip)
    if(BUILD_TESTING)
        add_executable(strix-hip-ds41-attention-tests tests/hip_ds41_attention_tests.hip)
        target_link_libraries(strix-hip-ds41-attention-tests PRIVATE strix_ds41_attention_hip strix_ds41_hip)
        add_test(NAME strix-hip-ds41-attention-tests COMMAND strix-hip-ds41-attention-tests)
        list(APPEND strix_ds41_attention_hip_targets strix-hip-ds41-attention-tests)
        # FAST lever ds41-attn-f16wmma-v1: error bounds vs the exact attention + timing of both
        add_executable(strix-hip-ds41-fast-attn-tests tests/hip_ds41_fast_attn_tests.hip)
        target_link_libraries(strix-hip-ds41-fast-attn-tests PRIVATE strix_ds41_attention_hip strix_ds41_hip)
        add_test(NAME strix-hip-ds41-fast-attn-tests COMMAND strix-hip-ds41-fast-attn-tests --no-timing)
        list(APPEND strix_ds41_attention_hip_targets strix-hip-ds41-fast-attn-tests)
        # timing build: the same kernels with per-block clocks (STRIX_DS41_ATTN_TIMING), not a test
        add_executable(strix-hip-ds41-attention-timing tests/hip_ds41_attention_timing.hip src/hip_ds41_attention.hip)
        target_link_libraries(strix-hip-ds41-attention-timing PRIVATE strix_ds41_attention "${STRIX_HIP_RUNTIME_LIBRARY}")
        target_include_directories(strix-hip-ds41-attention-timing PRIVATE include "${STRIX_HIP_INCLUDE_DIR}")
        target_compile_definitions(strix-hip-ds41-attention-timing PRIVATE STRIX_DS41_ATTN_TIMING)
        list(APPEND strix_ds41_attention_hip_targets strix-hip-ds41-attention-timing)
    endif()
    foreach(target ${strix_ds41_attention_hip_targets})
        set_target_properties(${target} PROPERTIES HIP_STANDARD 20 HIP_STANDARD_REQUIRED ON HIP_ARCHITECTURES "${STRIX_HIP_ARCHS}")
        target_compile_options(${target} PRIVATE ${STRIX_HIP_WAVE32_FLAG} -fno-fast-math -ffp-contract=off
            -fhip-fp32-correctly-rounded-divide-sqrt -fdenormal-fp-math=ieee)
        target_include_directories(${target} PRIVATE src)
        strix_target_warnings(${target})
    endforeach()
endif()
# deepseek41 trimmed-model host reference (integration): plan interpreter over the formats/MoE pieces.
add_library(strix_ds41_runtime STATIC src/deepseek41_host_forward.cpp src/deepseek41_attention_host.cpp src/ds41_weight_overlay.cpp
    src/deepseek41_attention_state.cpp src/deepseek41_prefix_cache.cpp src/deepseek41_pair_defaults.cpp)
target_link_libraries(strix_ds41_runtime PUBLIC strix_ds41_layer strix_ds41_formats strix_ds41_attention strix_family_deepseek41 strix_state_cache PRIVATE strix_device strix_ds41_trellis)
strix_target_warnings(strix_ds41_runtime)
if(NOT MSVC)
    target_compile_options(strix_ds41_runtime PRIVATE -ffp-contract=off)
endif()
# Session compatibility uses checkpoint loaders and serving JSON, outside the CUDA replica.
if(NOT STRIX_CUDA_DS41_ONLY)
    add_library(strix_ds41_session STATIC src/deepseek41_session_cache.cpp)
    target_link_libraries(strix_ds41_session PUBLIC strix_ds41_runtime strix_ds41_trellis strix_ds41_native_fp8 strix_state_cache strix_session)
    strix_target_warnings(strix_ds41_session)
    if(NOT MSVC)
        target_compile_options(strix_ds41_session PRIVATE -ffp-contract=off)
    endif()
endif()
# Versioned offline rank-local expert storage, shared by decode and batch.
add_library(strix_ds41_prepared_load STATIC src/ds41_prepared_load.cpp)
target_include_directories(strix_ds41_prepared_load PUBLIC include)
target_compile_features(strix_ds41_prepared_load PUBLIC cxx_std_20)
find_package(Threads REQUIRED)
target_link_libraries(strix_ds41_prepared_load PUBLIC strix_ds41_runtime Threads::Threads)
# Prepared payload verification must not silently use a slow scalar SHA when the
# accelerated backend is installed. This leaves the full-file hashing option unchanged.
if(NOT TARGET OpenSSL::Crypto)
    find_package(OpenSSL QUIET COMPONENTS Crypto)
endif()
if(TARGET OpenSSL::Crypto)
    target_compile_definitions(strix_ds41_prepared_load PRIVATE STRIX_PREPARED_OPENSSL=1)
    target_link_libraries(strix_ds41_prepared_load PRIVATE OpenSSL::Crypto)
    message(STATUS "Prepared-load chunk SHA-256: OpenSSL (v1 full verification)")
else()
    message(STATUS "Prepared-load chunk SHA-256: portable (v1 full verification, parallel chunks)")
endif()
strix_target_warnings(strix_ds41_prepared_load)
add_executable(strix-ds41-prepare-load apps/ds41_prepare_load_main.cpp)
target_link_libraries(strix-ds41-prepare-load PRIVATE strix_ds41_prepared_load)
strix_target_warnings(strix-ds41-prepare-load)
if(BUILD_TESTING)
    target_link_libraries(strix-deepseek41-model-tests PRIVATE strix_ds41_prepared_load)
    if(TARGET strix-deepseek41-model-description-tests)  # includes deepseek41_model_tests.cpp
        target_link_libraries(strix-deepseek41-model-description-tests PRIVATE strix_ds41_prepared_load)
    endif()
    add_test(NAME strix-ds41-prepare-load-help COMMAND strix-ds41-prepare-load --help)
    set_tests_properties(strix-ds41-prepare-load-help PROPERTIES PASS_REGULAR_EXPRESSION "--dry-run")
    add_executable(strix-ds41-prepared-load-tests tests/ds41_prepared_load_tests.cpp)
    target_link_libraries(strix-ds41-prepared-load-tests PRIVATE strix_ds41_prepared_load)
    strix_target_warnings(strix-ds41-prepared-load-tests)
    add_test(NAME strix-ds41-prepared-load-tests COMMAND strix-ds41-prepared-load-tests)
endif()
add_executable(strix-deepseek41-trimmed apps/deepseek41_trimmed_main.cpp)
target_link_libraries(strix-deepseek41-trimmed PRIVATE strix_ds41_runtime)
strix_target_warnings(strix-deepseek41-trimmed)
# attention-state handoff over TCP (prefill host -> decode rank 0), with --synth states of the released plan
add_executable(strix-ds41-state-send apps/ds41_state_send_main.cpp)
target_link_libraries(strix-ds41-state-send PRIVATE strix_ds41_runtime)
target_compile_definitions(strix-ds41-state-send PRIVATE STRIX_DS41_STATE_SYNTH=1)
if(WIN32)
    target_link_libraries(strix-ds41-state-send PRIVATE ws2_32)
endif()
strix_target_warnings(strix-ds41-state-send)
# link utilisation of the shared hand-off transport (strix::handoff): piece size x streams x codec sweeps, CPU cost
add_executable(strix-xfer-probe apps/xfer_probe_main.cpp)
target_link_libraries(strix-xfer-probe PRIVATE strix_handoff_transport)
strix_target_warnings(strix-xfer-probe)
if(BUILD_TESTING)
    add_executable(strix-deepseek41-attention-state-tests tests/deepseek41_attention_state_tests.cpp)
    target_link_libraries(strix-deepseek41-attention-state-tests PRIVATE strix_ds41_runtime)
    strix_target_warnings(strix-deepseek41-attention-state-tests)
    add_test(NAME strix-deepseek41-attention-state-tests COMMAND strix-deepseek41-attention-state-tests)
endif()
if(BUILD_TESTING AND NOT STRIX_CUDA_DS41_ONLY)
    add_executable(strix-serve-session-disabled-tests tests/serve_session_disabled_tests.cpp)
    target_link_libraries(strix-serve-session-disabled-tests PRIVATE strix_serve strix_device)
    target_sources(strix-serve-session-disabled-tests PRIVATE src/deepseek41_pair_defaults.cpp)
    strix_target_warnings(strix-serve-session-disabled-tests)
    add_test(NAME strix-serve-session-disabled-tests COMMAND strix-serve-session-disabled-tests --session-cache off)
    add_test(NAME strix-serve-session-enabled-tests COMMAND strix-serve-session-disabled-tests --enabled)
    strix_find_python_interpreter(QUIET)
    if(Python3_Interpreter_FOUND)
        add_test(NAME strix-serve-session-no-session-identity-tests COMMAND ${Python3_EXECUTABLE}
            ${CMAKE_CURRENT_SOURCE_DIR}/tests/serve_session_defaults_compare.py $<TARGET_FILE:strix-serve-session-disabled-tests>)
    endif()
    add_executable(strix-deepseek41-session-cache-tests tests/deepseek41_session_cache_tests.cpp src/ds41_file_reader.cpp)
    target_link_libraries(strix-deepseek41-session-cache-tests PRIVATE strix_ds41_session strix_ds41_dspark Threads::Threads)
    strix_target_warnings(strix-deepseek41-session-cache-tests)
    if(MSVC)
        target_compile_options(strix-deepseek41-session-cache-tests PRIVATE /UNDEBUG)
    else()
        target_compile_options(strix-deepseek41-session-cache-tests PRIVATE -UNDEBUG)
    endif()
    set(STRIX_DS41_CHECKPOINT_REFERENCE_DIR "" CACHE PATH "Optional independent DS41 host checkpoint entry files")
    add_test(NAME strix-deepseek41-session-cache-tests COMMAND strix-deepseek41-session-cache-tests "${STRIX_DS41_CHECKPOINT_REFERENCE_DIR}")
    set_tests_properties(strix-deepseek41-session-cache-tests PROPERTIES TIMEOUT 120)
    add_test(NAME strix-deepseek41-session-ram-retention-tests COMMAND strix-deepseek41-session-cache-tests --ram-retention)
    add_test(NAME strix-deepseek41-session-disk-quota-tests COMMAND strix-deepseek41-session-cache-tests --disk-quota)
    strix_find_python_interpreter(QUIET)
    if(Python3_Interpreter_FOUND)
        add_test(NAME strix-deepseek41-session-cache-restart-tests COMMAND ${Python3_EXECUTABLE}
            ${CMAKE_CURRENT_SOURCE_DIR}/tests/deepseek41_session_cache_restart_test.py $<TARGET_FILE:strix-deepseek41-session-cache-tests>)
        set_tests_properties(strix-deepseek41-session-cache-restart-tests PROPERTIES TIMEOUT 120)
        find_program(STRIX_SESSION_TEST_BASH bash)
        if(STRIX_SESSION_TEST_BASH)
            add_test(NAME strix-deepseek41-session-cache-gate-tests COMMAND ${Python3_EXECUTABLE}
                ${CMAKE_CURRENT_SOURCE_DIR}/tests/deepseek41_session_cache_gate_tests.py)
        endif()
    endif()
endif()
if(BUILD_TESTING)
    strix_find_python_interpreter(QUIET)
    if(Python3_Interpreter_FOUND)
        add_test(NAME strix-deepseek41-prefix-probe-tests COMMAND ${Python3_EXECUTABLE}
            ${CMAKE_CURRENT_SOURCE_DIR}/tests/ds41_prefix_cache_probe_tests.py)
    endif()
    add_executable(strix-deepseek41-serve-cache-policy-tests tests/deepseek41_serve_cache_policy_tests.cpp)
    target_include_directories(strix-deepseek41-serve-cache-policy-tests PRIVATE include)
    target_compile_features(strix-deepseek41-serve-cache-policy-tests PRIVATE cxx_std_20)
    strix_target_warnings(strix-deepseek41-serve-cache-policy-tests)
    add_test(NAME strix-deepseek41-serve-cache-policy-tests COMMAND strix-deepseek41-serve-cache-policy-tests)
    add_executable(strix-repeat-digests-tests tests/repeat_digests_tests.cpp)
    target_include_directories(strix-repeat-digests-tests PRIVATE include)
    target_compile_features(strix-repeat-digests-tests PRIVATE cxx_std_20)
    strix_target_warnings(strix-repeat-digests-tests)
    add_test(NAME strix-repeat-digests-tests COMMAND strix-repeat-digests-tests)
    add_subdirectory(tests/repeat_digests_host)
    add_executable(strix-deepseek41-prefix-cache-tests tests/deepseek41_prefix_cache_tests.cpp)
    target_link_libraries(strix-deepseek41-prefix-cache-tests PRIVATE strix_ds41_runtime)
    strix_target_warnings(strix-deepseek41-prefix-cache-tests)
    add_test(NAME strix-deepseek41-prefix-cache-tests COMMAND strix-deepseek41-prefix-cache-tests)
    add_subdirectory(tests/eager_code_load_host)
    add_subdirectory(tests/ds41_prefix_checkpoint_io)
    add_subdirectory(tests/ds41_prefix_owner)
    add_subdirectory(tests/pr584_host)
    add_subdirectory(tests/minimax_ab_qualify_host)
    strix_find_python_interpreter(QUIET)
    if(Python3_Interpreter_FOUND)
        add_subdirectory(tests/pr605_host)
    endif()
    add_subdirectory(tests/ds41_dense_forms_host)
    add_subdirectory(tests/router_wmma_host)
    add_executable(strix-deepseek41-pair-defaults-tests tests/deepseek41_pair_defaults_tests.cpp)
    target_link_libraries(strix-deepseek41-pair-defaults-tests PRIVATE strix_ds41_runtime)
    strix_target_warnings(strix-deepseek41-pair-defaults-tests)
    add_test(NAME strix-deepseek41-pair-defaults-tests COMMAND strix-deepseek41-pair-defaults-tests)
    add_executable(strix-prompt-projection-contract-tests tests/prompt_projection_contract_tests.cpp)
    target_compile_features(strix-prompt-projection-contract-tests PRIVATE cxx_std_20)
    strix_target_warnings(strix-prompt-projection-contract-tests)
    add_test(NAME strix-prompt-projection-contract-tests COMMAND strix-prompt-projection-contract-tests)
endif()
if(BUILD_TESTING AND NOT STRIX_CUDA_DS41_ONLY)
    add_subdirectory(tests/ds41_session_owner)
    add_executable(strix-deepseek41-serve-sched-tests tests/deepseek41_serve_sched_tests.cpp)
    target_link_libraries(strix-deepseek41-serve-sched-tests PRIVATE strix_ds41_runtime strix_serve)
    strix_target_warnings(strix-deepseek41-serve-sched-tests)
    add_test(NAME strix-deepseek41-serve-sched-tests COMMAND strix-deepseek41-serve-sched-tests)
    add_executable(strix-deepseek41-serve-observe-tests tests/deepseek41_serve_observe_tests.cpp)
    target_include_directories(strix-deepseek41-serve-observe-tests PRIVATE include)
    target_compile_features(strix-deepseek41-serve-observe-tests PRIVATE cxx_std_20)
    target_link_libraries(strix-deepseek41-serve-observe-tests PRIVATE strix_serve)
    strix_target_warnings(strix-deepseek41-serve-observe-tests)
    add_test(NAME strix-deepseek41-serve-observe-tests COMMAND strix-deepseek41-serve-observe-tests)
endif()
if(STRIX_ENABLE_HIP_RUNTIME)
    # src/hip_ds41_formats_mall_q2_nt.hip: the non-temporal Q2_K instance selected at run time by STRIX_EXPERIMENTAL_MALL_Q2_DOWN_NT=1.
    add_library(strix_ds41_hip STATIC src/hip_ds41_formats.hip src/hip_ds41_formats_mall_q2_nt.hip src/hip_ds41_routes_fast.hip
        src/hip_ds41_expert_tp.hip)
    target_link_libraries(strix_ds41_hip PUBLIC strix_ds41_formats "${STRIX_HIP_RUNTIME_LIBRARY}")
    if(TARGET strix_tierstream AND NOT STRIX_ENABLE_CUDA_DS41)
        option(STRIX_TS_PROMPT_LANDINGS "Linked TierStream exports ts_dg_prefetch_landings" OFF)
        if(STRIX_TS_PROMPT_LANDINGS)
            target_compile_definitions(strix_ds41_hip PRIVATE STRIX_TS_PROMPT_LANDINGS=1)
        endif()
        target_sources(strix_ds41_hip PRIVATE src/deepseek41/serve/hip_tier_site.hip)
        target_link_libraries(strix_ds41_hip PRIVATE strix_runtime_tier)
        if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
            # TierStream has no public direct-read destination hook. Scope
            # wrapping to its Linux ring dispatch, never process-wide pread.
            execute_process(COMMAND "${CMAKE_NM}" -u "${STRIX_TIERSTREAM_LIBRARY}"
                            OUTPUT_VARIABLE _tier_imports)
            # Older HIP archives use driver pages for expert payloads. Those
            # reject O_DIRECT under the default runtime host-memory policy.
            if(_tier_imports MATCHES " U _ZN2ts9ring_readEmiPvmm[\r\n]" AND
               _tier_imports MATCHES "dg_ctx_hip.cpp.o:[^:]* U hipHostRegister[\r\n]")
                add_library(strix_hip_tier_read OBJECT src/core/hip_tier_read.cpp)
                strix_target_warnings(strix_hip_tier_read)
                target_sources(strix_ds41_hip PRIVATE $<TARGET_OBJECTS:strix_hip_tier_read>)
                target_link_options(strix_ds41_hip INTERFACE "LINKER:--wrap=_ZN2ts9ring_readEmiPvmm,-u,__wrap__ZN2ts9ring_readEmiPvmm")
            else()
                target_compile_definitions(strix_ds41_hip PRIVATE STRIX_HIP_TIER_BUFFERED=1)
            endif()
            unset(_tier_imports)
        endif()
        target_include_directories(strix_ds41_hip PRIVATE "${STRIX_TIERSTREAM_DIR}")
        target_link_libraries(strix_ds41_hip PUBLIC strix_tierstream PRIVATE strix_serve_json)
        target_compile_definitions(strix_ds41_hip PUBLIC STRIX_HAVE_TIERSTREAM_HIP=1)
    endif()
    target_include_directories(strix_ds41_hip PUBLIC include "${STRIX_HIP_INCLUDE_DIR}" PRIVATE src)
    if(BUILD_TESTING)
        add_executable(strix-hip-ds41-formats-tests tests/hip_ds41_formats_tests.hip)
        target_link_libraries(strix-hip-ds41-formats-tests PRIVATE strix_ds41_hip strix_dist strix_core)
        add_test(NAME strix-hip-ds41-formats-tests COMMAND strix-hip-ds41-formats-tests)
        # A8 rows stored by their producer (src/ops/a8: norm store, sigmoid gate / SwiGLU quantiser) and the strided rmsnorm ==
        # the separate passes they replace (bitwise).
        add_executable(strix-hip-a8-producer-tests tests/hip_a8_producer_tests.hip)
        target_include_directories(strix-hip-a8-producer-tests PRIVATE src)
        target_link_libraries(strix-hip-a8-producer-tests PRIVATE strix_ds41_hip strix_dist strix_core)
        add_test(NAME strix-hip-a8-producer-tests COMMAND strix-hip-a8-producer-tests)
        set_tests_properties(strix-hip-a8-producer-tests PROPERTIES SKIP_RETURN_CODE 77)
        # DS41 W4A4 streamed image: the step table searched on the device (moe_core/grouped_iu4a4_csr.hpp
        # enqueue_stream_gguf_steps) and the codes at it == the host build of DS41's decoders + build_matrix (bitwise).
        add_executable(strix-hip-ds41-w4a4-steps-tests tests/hip_ds41_w4a4_steps_tests.hip)
        target_include_directories(strix-hip-ds41-w4a4-steps-tests PRIVATE src include)
        target_link_libraries(strix-hip-ds41-w4a4-steps-tests PRIVATE strix_ds41_formats "${STRIX_HIP_RUNTIME_LIBRARY}")
        strix_target_warnings(strix-hip-ds41-w4a4-steps-tests)
        target_compile_options(strix-hip-ds41-w4a4-steps-tests PRIVATE -O3 -mno-wavefrontsize64 -ffp-contract=off -fno-fast-math
            -fhip-fp32-correctly-rounded-divide-sqrt -fdenormal-fp-math=ieee)
        add_test(NAME strix-hip-ds41-w4a4-steps-tests COMMAND strix-hip-ds41-w4a4-steps-tests)
        set_tests_properties(strix-hip-ds41-w4a4-steps-tests PROPERTIES SKIP_RETURN_CODE 77)
        set(strix_ds41_hip_targets strix_ds41_hip strix-hip-ds41-formats-tests strix-hip-a8-producer-tests
            strix-hip-ds41-w4a4-steps-tests)
    else()
        set(strix_ds41_hip_targets strix_ds41_hip)
    endif()
    # K2 routed experts (FAST, decode_k2_experts) on the shared trellis MoE family (src/moe_core/exl3_trellis.hpp).
    add_library(strix_ds41_k2_hip STATIC src/hip_ds41_k2_experts.hip)
    target_link_libraries(strix_ds41_k2_hip PUBLIC strix_ds41_trellis "${STRIX_HIP_RUNTIME_LIBRARY}")
    target_include_directories(strix_ds41_k2_hip PUBLIC include "${STRIX_HIP_INCLUDE_DIR}" PRIVATE src)
    target_compile_options(strix_ds41_k2_hip PRIVATE $<$<COMPILE_LANGUAGE:HIP>:-ffp-contract=off -fno-fast-math>)
    list(APPEND strix_ds41_hip_targets strix_ds41_k2_hip)
    if(BUILD_TESTING)
        add_executable(strix-hip-ds41-k2-experts-tests tests/hip_ds41_k2_experts_tests.hip)
        target_link_libraries(strix-hip-ds41-k2-experts-tests PRIVATE strix_ds41_k2_hip)
        target_include_directories(strix-hip-ds41-k2-experts-tests PRIVATE src)
        target_compile_options(strix-hip-ds41-k2-experts-tests PRIVATE -ffp-contract=off -fno-fast-math)
        add_test(NAME strix-hip-ds41-k2-experts-tests COMMAND strix-hip-ds41-k2-experts-tests)
        set_tests_properties(strix-hip-ds41-k2-experts-tests PROPERTIES LABELS "gpu;ds41;exactness"
            ENVIRONMENT "STRIX_DS41_K2_DIRECT_R1=1")
        list(APPEND strix_ds41_hip_targets strix-hip-ds41-k2-experts-tests)
    endif()
    add_library(strix_ds41_layer_hip STATIC src/hip_ds41_layer.hip src/hip_ds41_f16_rows.hip src/hip_ds41_rn_wide.hip src/hip_ds41_rn_table.hip src/hip_ds41_f8_rows_fast.hip)
    target_link_libraries(strix_ds41_layer_hip PUBLIC strix_ds41_hip strix_ds41_layer strix_ds41_prefill_hip)
    target_include_directories(strix_ds41_layer_hip PUBLIC include "${STRIX_HIP_INCLUDE_DIR}")
    if(BUILD_TESTING)
        target_compile_definitions(strix_ds41_layer_hip PRIVATE STRIX_DS41_ENGRAM_DIAG=1)
    endif()
    list(APPEND strix_ds41_hip_targets strix_ds41_layer_hip)
    if(BUILD_TESTING)
        # FAST lever ds41-dense-f16-v1 (shared policy dense-q8a8-f16-v1): error vs the exact Q8_0 x A8 products + timing
        add_executable(strix-hip-ds41-fast-dense-tests tests/hip_ds41_fast_dense_tests.hip)
        target_link_libraries(strix-hip-ds41-fast-dense-tests PRIVATE strix_ds41_layer_hip)
        target_include_directories(strix-hip-ds41-fast-dense-tests PRIVATE src)
        add_test(NAME strix-hip-ds41-fast-dense-tests COMMAND strix-hip-ds41-fast-dense-tests --no-timing)
        list(APPEND strix_ds41_hip_targets strix-hip-ds41-fast-dense-tests)
    endif()
    # hipBLASLt availability is a build capability. The registered
    # STRIX_DS41_PREFILL_FP16_DENSE runtime lever still defaults to off.
    if(UNIX)
        find_library(STRIX_HIPBLASLT_LIBRARY NAMES hipblaslt
            HINTS "$ENV{ROCM_PATH}" "${CMAKE_HIP_COMPILER_ROCM_ROOT}"
            PATHS /opt/rocm /opt/rocm/core-10.1 PATH_SUFFIXES lib lib64)
        find_path(STRIX_HIPBLASLT_INCLUDE_DIR NAMES hipblaslt/hipblaslt-ext.hpp
            HINTS "$ENV{ROCM_PATH}" "${CMAKE_HIP_COMPILER_ROCM_ROOT}" "${STRIX_HIP_INCLUDE_DIR}"
            PATHS /opt/rocm /opt/rocm/core-10.1 PATH_SUFFIXES include)
    endif()
    if(UNIX AND STRIX_HIPBLASLT_LIBRARY AND EXISTS "${STRIX_HIPBLASLT_LIBRARY}" AND
       EXISTS "${STRIX_HIPBLASLT_INCLUDE_DIR}/hipblaslt/hipblaslt.h" AND
       EXISTS "${STRIX_HIPBLASLT_INCLUDE_DIR}/hipblaslt/hipblaslt-ext.hpp")
        target_sources(strix_ds41_layer_hip PRIVATE src/hip_ds41_dense_fp16.hip)
        target_include_directories(strix_ds41_layer_hip SYSTEM PRIVATE "${STRIX_HIPBLASLT_INCLUDE_DIR}")
        target_link_libraries(strix_ds41_layer_hip PUBLIC "${STRIX_HIPBLASLT_LIBRARY}")
        get_filename_component(strix_hipblaslt_real "${STRIX_HIPBLASLT_LIBRARY}" REALPATH)
        get_filename_component(strix_hipblaslt_dir "${strix_hipblaslt_real}" DIRECTORY)
        target_link_options(strix_ds41_layer_hip INTERFACE "-Wl,-rpath,${strix_hipblaslt_dir}")

        set_property(SOURCE src/hip_deepseek41_prefill.hip APPEND PROPERTY COMPILE_DEFINITIONS STRIX_HAS_DS41_PREFILL_FP16_LT=1)
        if(BUILD_TESTING OR STRIX_DS41_PREFILL_FP16_LT)
            add_executable(strix-hip-ds41-approx-prefill-tests tests/hip_ds41_approx_prefill_tests.hip)
            target_link_libraries(strix-hip-ds41-approx-prefill-tests PRIVATE strix_ds41_layer_hip strix_ds41_attention_hip)
            list(APPEND strix_ds41_hip_targets strix-hip-ds41-approx-prefill-tests)
        endif()
    elseif(STRIX_DS41_PREFILL_FP16_LT)
        # A legacy explicit ON still diagnoses a missing dependency.
        message(FATAL_ERROR "The requested DS41 FP16 prefill backend requires the hipBLASLt library and headers")
    endif()
    # Trellis dense sites (ds41_trellis.hpp): device side on the external trellis library (C ABI 1, a static archive
    # checked by its SHA256). No default location: pass -DSTRIX_DS41_TRELLIS_LIBRARY=<archive> and
    # -DSTRIX_DS41_TRELLIS_INCLUDE_DIR=<dir with strix_trellis.h>. Link when both are available; pack selection is
    # controlled at runtime by STRIX_DS41_TRELLIS and STRIX_DS41_TRELLIS_MIX.
    set(STRIX_DS41_TRELLIS_LIBRARY "" CACHE FILEPATH "Trellis library archive (with the dense-r1 and grouped GEMV APIs for the default dense_r1 adapter)")
    set(STRIX_DS41_TRELLIS_INCLUDE_DIR "" CACHE PATH "Directory with strix_trellis.h")
    set(strix_ds41_trellis_available OFF)
    if(STRIX_DS41_TRELLIS_LIBRARY AND STRIX_DS41_TRELLIS_INCLUDE_DIR AND EXISTS "${STRIX_DS41_TRELLIS_LIBRARY}"
       AND EXISTS "${STRIX_DS41_TRELLIS_INCLUDE_DIR}/strix_trellis.h")
        set(strix_ds41_trellis_available ON)
    elseif(STRIX_DS41_TRELLIS)
        # A legacy explicit ON still diagnoses a missing dependency.
        message(FATAL_ERROR "The requested DS41 trellis backend requires STRIX_DS41_TRELLIS_LIBRARY (archive) and "
                            "STRIX_DS41_TRELLIS_INCLUDE_DIR (with strix_trellis.h)")
    endif()
    set(STRIX_DS41_TRELLIS_API "dense_r1" CACHE STRING "Trellis adapter: dense_r1 (qualified production identity), v12, tp03, splitk04")
    set_property(CACHE STRIX_DS41_TRELLIS_API PROPERTY STRINGS v12 tp03 splitk04 dense_r1)
    if(NOT STRIX_DS41_TRELLIS_API MATCHES "^(v12|tp03|splitk04|dense_r1)$")
        message(FATAL_ERROR "Unknown STRIX_DS41_TRELLIS_API=${STRIX_DS41_TRELLIS_API}")
    endif()
    add_library(strix_ds41_trellis_hip STATIC src/core/lowprec_hip/ds41_trellis.hip src/core/lowprec_hip/ds41_trellis_group.hip src/hip_ds41_shexp_tp.hip)
    target_link_libraries(strix_ds41_trellis_hip PUBLIC strix_ds41_trellis strix_ds41_formats "${STRIX_HIP_RUNTIME_LIBRARY}")
    target_include_directories(strix_ds41_trellis_hip PUBLIC include "${STRIX_HIP_INCLUDE_DIR}" PRIVATE src)
    if(strix_ds41_trellis_available)
        if(NOT STRIX_DS41_TRELLIS_API STREQUAL "v12")
            target_compile_definitions(strix_ds41_trellis_hip PRIVATE STRIX_DS41_TRELLIS_PREPARED=1)
        endif()
        if(STRIX_DS41_TRELLIS_API MATCHES "^(splitk04|dense_r1)$")
            target_compile_definitions(strix_ds41_trellis_hip PRIVATE STRIX_DS41_TRELLIS_SPLITK=1)
        endif()
        if(STRIX_DS41_TRELLIS_API STREQUAL "dense_r1")
            target_compile_definitions(strix_ds41_trellis_hip PRIVATE STRIX_DS41_TRELLIS_DENSE_R1=1)
            # the apps' production defaults (deepseek41_pair_defaults.hpp) put the trellis packs on only with this API
            target_compile_definitions(strix_ds41_trellis_hip PUBLIC STRIX_DS41_PAIR_DENSE_R1=1)
        endif()
        message(STATUS "deepseek41 trellis: ${STRIX_DS41_TRELLIS_LIBRARY}")
        target_compile_definitions(strix_ds41_trellis_hip PRIVATE STRIX_DS41_TRELLIS_LIB=1)
        target_include_directories(strix_ds41_trellis_hip SYSTEM PUBLIC "${STRIX_DS41_TRELLIS_INCLUDE_DIR}")
        target_link_libraries(strix_ds41_trellis_hip PUBLIC "${STRIX_DS41_TRELLIS_LIBRARY}")
    endif()
    list(APPEND strix_ds41_hip_targets strix_ds41_trellis_hip)
    if(BUILD_TESTING AND strix_ds41_trellis_available)
        # R-invariance of the library rows (GEMV R = 1..8, GEMM, the chunked linear) on real pack tensors; run explicitly on a GPU
        add_executable(strix-hip-ds41-trellis-tests tests/hip_ds41_trellis_tests.hip)
        target_link_libraries(strix-hip-ds41-trellis-tests PRIVATE strix_ds41_trellis_hip)
        list(APPEND strix_ds41_hip_targets strix-hip-ds41-trellis-tests)
        # Persistent split-K counters: changing layouts and generic GEMV must not overwrite another plan's counters.
        # Explicit invocation on a GPU only; no CTest registration.
        add_executable(strix-hip-ds41-trellis-workspace-tests tests/hip_ds41_trellis_workspace_tests.hip)
        target_link_libraries(strix-hip-ds41-trellis-workspace-tests PRIVATE strix_ds41_trellis_hip)
        list(APPEND strix_ds41_hip_targets strix-hip-ds41-trellis-workspace-tests)
        # trellis LM head adapter (STRIX_DS41_TRELLIS_HEADOUT): in-place output / padding vs today's staging; run explicitly on a GPU
        add_executable(strix-hip-ds41-trellis-headout-bench tests/hip_ds41_trellis_headout_bench.hip)
        target_link_libraries(strix-hip-ds41-trellis-headout-bench PRIVATE strix_ds41_trellis_hip strix_ds41_layer_hip)
        list(APPEND strix_ds41_hip_targets strix-hip-ds41-trellis-headout-bench)
        # TrellisGroupRunner's grouped-library path against a shim of the requested grouped strided GEMV; run explicitly on a GPU
        add_executable(strix-hip-ds41-trellis-group-shim-tests tests/hip_ds41_trellis_group_shim_tests.hip)
        target_link_libraries(strix-hip-ds41-trellis-group-shim-tests PRIVATE strix_ds41_trellis_hip)
        list(APPEND strix_ds41_hip_targets strix-hip-ds41-trellis-group-shim-tests)
        # shared expert TP on the trellis library (ds41-trellis-k5-v1:shexp-tp): exactness of the lean chain, cold timing
        add_executable(strix-hip-ds41-shexp-tp-bench tests/hip_ds41_shexp_tp_bench.hip)
        target_link_libraries(strix-hip-ds41-shexp-tp-bench PRIVATE strix_ds41_trellis_hip)
        list(APPEND strix_ds41_hip_targets strix-hip-ds41-shexp-tp-bench)
    endif()
    # trimmed-model device forward (P4) and the host/device lockstep gate
    add_library(strix_ds41_device_forward STATIC src/hip_deepseek41_device_forward.hip)
    target_link_libraries(strix_ds41_device_forward PUBLIC strix_ds41_prepared_load strix_ds41_layer_hip strix_ds41_attention_hip strix_ds41_runtime strix_dist
        strix_ds41_native_fp8 strix_ds41_pipeline strix_ds41_trellis_hip)
    target_include_directories(strix_ds41_device_forward PUBLIC include "${STRIX_HIP_INCLUDE_DIR}")
    # STRIX_HYBRID_ROT_LUT_PACK: the shared overlay launch of the head (strix/hip_hybrid_rot_lut_overlay.hpp).
    target_link_libraries(strix_ds41_device_forward PUBLIC strix_hip_rot_lut)
    list(APPEND strix_ds41_hip_targets strix_ds41_device_forward)
    add_executable(strix-deepseek41-lockstep apps/deepseek41_lockstep_main.cpp)
    target_link_libraries(strix-deepseek41-lockstep PRIVATE strix_ds41_device_forward)
    strix_target_warnings(strix-deepseek41-lockstep)
    # one rank of the two-node decode (expert halves + split head over the communicator), or both ranks in-process
    add_executable(strix-deepseek41-rank apps/deepseek41_rank_main.cpp)
    target_link_libraries(strix-deepseek41-rank PRIVATE strix_ds41_device_forward strix_dist strix_ds41_pipeline_front strix_ds41_session strix_deepseek41_model_description)
    strix_target_warnings(strix-deepseek41-rank)
    # the FRONT of a pipeline (layers [0, K) here, the rest on a strix-deepseek41-rank --role pipeline-stage TAIL)
    add_executable(strix-deepseek41-pipeline-front apps/deepseek41_pipeline_front_main.cpp)
    target_link_libraries(strix-deepseek41-pipeline-front PRIVATE strix_ds41_device_forward strix_ds41_pipeline_front)
    strix_target_warnings(strix-deepseek41-pipeline-front)
    # requantization quality gate: teacher-forced windows, reference slices and per-row statistics, calibration sums
    add_executable(strix-deepseek41-requant-eval apps/deepseek41_requant_eval_main.cpp)
    target_link_libraries(strix-deepseek41-requant-eval PRIVATE strix_ds41_device_forward strix_dist strix_weight_archive)
    strix_target_warnings(strix-deepseek41-requant-eval)
    # several requests per forward step (BatchForward), its gate/measurement app and the DeepSeek HTTP server
    # the DS41 Channel (xport::Channel<prefill_xport::Traits>): prefill lease and decode exchanges (STRIX_DS41_DECODE_XPORT)
    add_library(strix_ds41_xport STATIC src/hip_deepseek41_prefill_xport.hip src/xport/bf16_exchange.hip)
    target_link_libraries(strix_ds41_xport PUBLIC strix_dist)
    target_include_directories(strix_ds41_xport PUBLIC include "${STRIX_HIP_INCLUDE_DIR}")
    list(APPEND strix_ds41_hip_targets strix_ds41_xport)
    add_library(strix_ds41_batch_forward STATIC
        src/hip_deepseek41_batch_forward.hip
        src/deepseek41/serve/batch_forward_load.hip
        src/deepseek41/serve/batch_forward_verify.hip)
    target_link_libraries(strix_ds41_batch_forward PUBLIC strix_hip_logprob strix_hip_token_sampling PRIVATE strix_core)
    target_link_libraries(strix_ds41_batch_forward PUBLIC strix_ds41_xport strix_ds41_prepared_load strix_ds41_layer_hip strix_ds41_attention_hip strix_ds41_runtime strix_dist strix_ds41_trellis_hip strix_ds41_pipeline strix_hip_rot_lut strix_ds41_k2_hip)
    target_include_directories(strix_ds41_batch_forward PUBLIC include "${STRIX_HIP_INCLUDE_DIR}")
    list(APPEND strix_ds41_hip_targets strix_ds41_batch_forward)
    add_executable(strix-deepseek41-batch apps/deepseek41_batch_main.cpp)
    target_link_libraries(strix-deepseek41-batch PRIVATE strix_ds41_batch_dspark strix_ds41_batch_forward strix_dist)
    strix_target_warnings(strix-deepseek41-batch)
    # The serve entry is a library: strix-deepseek41-serve wraps it, and strix-serve hosts it as engine row "deepseek41"
    # (registered by strix_session_link_services).
    add_library(strix_ds41_serve_entry STATIC apps/deepseek41_serve_main.cpp src/handoff.cpp src/bp_codec.cpp)  # --import-frames
    target_include_directories(strix_ds41_serve_entry PUBLIC src)
    target_link_libraries(strix_ds41_serve_entry PRIVATE strix_runtime_tier)
    target_link_libraries(strix_ds41_serve_entry PUBLIC strix_session_runtime PRIVATE strix_ds41_batch_dspark strix_ds41_batch_forward strix_ds41_device_prefill strix_dist strix_serve strix_core strix_ds41_pipeline strix_ds41_session strix_deploy strix_ds41_http_session_owner)
    strix_target_warnings(strix_ds41_serve_entry)
    add_executable(strix-deepseek41-serve apps/deepseek41_serve_exe.cpp)
    target_link_libraries(strix-deepseek41-serve PRIVATE strix_ds41_serve_entry)
    strix_target_warnings(strix-deepseek41-serve)
    if(BUILD_TESTING)
        add_executable(strix-hip-ds41-layer-tests tests/hip_ds41_layer_tests.hip)
        add_executable(strix-hip-ds41-r1fuse-tests tests/hip_ds41_r1fuse_tests.hip)
        target_link_libraries(strix-hip-ds41-r1fuse-tests PRIVATE strix_ds41_layer_hip strix_ds41_formats)
        list(APPEND strix_ds41_hip_targets strix-hip-ds41-r1fuse-tests)
        add_test(NAME strix-hip-ds41-r1fuse-tests COMMAND strix-hip-ds41-r1fuse-tests)
        add_executable(strix-hip-ds41-gaps-bench tests/hip_ds41_gaps_bench.hip)
        target_link_libraries(strix-hip-ds41-gaps-bench PRIVATE strix_ds41_layer_hip strix_ds41_formats)
        list(APPEND strix_ds41_hip_targets strix-hip-ds41-gaps-bench)
        add_executable(strix-hip-ds41-ready-tests tests/hip_ds41_ready_tests.hip)
        target_link_libraries(strix-hip-ds41-ready-tests PRIVATE strix_ds41_layer_hip)
        list(APPEND strix_ds41_hip_targets strix-hip-ds41-ready-tests)
        add_executable(strix-hip-ds41-ready-bench tests/hip_ds41_ready_bench.hip)
        target_link_libraries(strix-hip-ds41-ready-bench PRIVATE strix_ds41_layer_hip)
        list(APPEND strix_ds41_hip_targets strix-hip-ds41-ready-bench)
        target_link_libraries(strix-hip-ds41-layer-tests PRIVATE strix_ds41_layer_hip)
        add_test(NAME strix-hip-ds41-layer-tests COMMAND strix-hip-ds41-layer-tests)
        add_executable(strix-hip-ds41-f16-rows-tests tests/hip_ds41_f16_rows_tests.hip)
        target_link_libraries(strix-hip-ds41-f16-rows-tests PRIVATE strix_ds41_layer_hip strix_ds41_formats)
        add_test(NAME strix-hip-ds41-f16-rows-tests COMMAND strix-hip-ds41-f16-rows-tests)
        list(APPEND strix_ds41_hip_targets strix-hip-ds41-f16-rows-tests)
        add_executable(strix-hip-ds41-engram-f16-pf-tests tests/hip_ds41_engram_f16_pf_tests.hip)
        target_link_libraries(strix-hip-ds41-engram-f16-pf-tests PRIVATE strix_ds41_layer_hip)
        add_test(NAME strix-hip-ds41-engram-f16-pf-tests COMMAND strix-hip-ds41-engram-f16-pf-tests)
        list(APPEND strix_ds41_hip_targets strix-hip-ds41-engram-f16-pf-tests)
        add_executable(strix-hip-ds41-layer-bench tests/hip_ds41_layer_bench.hip)
        target_link_libraries(strix-hip-ds41-layer-bench PRIVATE strix_ds41_layer_hip)
        add_executable(strix-hip-ds41-rn-wide-bench tests/hip_ds41_rn_wide_bench.hip)
        target_link_libraries(strix-hip-ds41-rn-wide-bench PRIVATE strix_ds41_layer_hip)
        list(APPEND strix_ds41_hip_targets strix-hip-ds41-rn-wide-bench)
        # trellis LM head bench: only with an external strix_trellis static library (-DSTRIX_DS41_TRELLIS_HEAD_BENCH_LIB=<.a>
        # -DSTRIX_DS41_TRELLIS_HEAD_BENCH_INCLUDE=<dir of strix_trellis.h>)
        if(STRIX_DS41_TRELLIS_HEAD_BENCH_LIB)
            add_executable(strix-hip-ds41-trellis-head-bench tests/hip_ds41_trellis_head_bench.hip)
            target_include_directories(strix-hip-ds41-trellis-head-bench PRIVATE "${STRIX_DS41_TRELLIS_HEAD_BENCH_INCLUDE}")
            target_link_libraries(strix-hip-ds41-trellis-head-bench PRIVATE strix_ds41_layer_hip strix_ds41_formats
                "${STRIX_DS41_TRELLIS_HEAD_BENCH_LIB}")
        endif()
        add_executable(strix-hip-ds41-rn-sel-bench tests/hip_ds41_rn_sel_bench.hip)
        target_link_libraries(strix-hip-ds41-rn-sel-bench PRIVATE strix_ds41_layer_hip)
        list(APPEND strix_ds41_hip_targets strix-hip-ds41-rn-sel-bench)
        # Trellis attention projections bench needs the linked trellis library.
        if(strix_ds41_trellis_available)
            add_executable(strix-hip-ds41-trellis-attn-bench tests/hip_ds41_trellis_attn_bench.hip)
            target_include_directories(strix-hip-ds41-trellis-attn-bench SYSTEM PRIVATE "${STRIX_DS41_TRELLIS_INCLUDE_DIR}")
            target_link_libraries(strix-hip-ds41-trellis-attn-bench PRIVATE strix_ds41_layer_hip "${STRIX_DS41_TRELLIS_LIBRARY}")
            # o_a adapter (per-group calls vs the grouped runner, STRIX_DS41_TRELLIS_OA_GROUP) on the real pack, + today's U6
            add_executable(strix-hip-ds41-trellis-oa-bench tests/hip_ds41_trellis_oa_bench.hip)
            target_link_libraries(strix-hip-ds41-trellis-oa-bench PRIVATE strix_ds41_trellis_hip strix_ds41_layer_hip)
        endif()
        add_executable(strix-hip-ds41-engram-bench tests/hip_ds41_engram_bench.hip)
        target_link_libraries(strix-hip-ds41-engram-bench PRIVATE strix_ds41_layer_hip)
        add_executable(strix-hip-ds41-engram-kv-bench tests/hip_ds41_engram_kv_bench.hip)
        target_link_libraries(strix-hip-ds41-engram-kv-bench PRIVATE strix_ds41_layer_hip strix_ds41_formats)
        add_executable(strix-hip-ds41-layer-prefill-bench tests/hip_ds41_layer_prefill_bench.hip)
        target_link_libraries(strix-hip-ds41-layer-prefill-bench PRIVATE strix_ds41_layer_hip)
        # native FP8 x A8 sites and the shared-expert SwiGLU + A8 epilogue against product_fp8 / quantize_a8, bitwise
        add_executable(strix-hip-ds41-native-fp8-tests tests/hip_ds41_native_fp8_tests.hip)
        target_link_libraries(strix-hip-ds41-native-fp8-tests PRIVATE strix_ds41_layer_hip strix_ds41_native_fp8)
        add_test(NAME strix-hip-ds41-native-fp8-tests COMMAND strix-hip-ds41-native-fp8-tests)
        list(APPEND strix_ds41_hip_targets strix-hip-ds41-native-fp8-tests)
        add_executable(strix-hip-ds41-f16-wide-tests tests/hip_ds41_f16_wide_tests.hip)
        target_link_libraries(strix-hip-ds41-f16-wide-tests PRIVATE strix_ds41_layer_hip)
        add_test(NAME strix-hip-ds41-f16-wide-tests COMMAND strix-hip-ds41-f16-wide-tests)
        list(APPEND strix_ds41_hip_targets strix-hip-ds41-layer-tests strix-hip-ds41-layer-bench strix-hip-ds41-engram-bench
            strix-hip-ds41-engram-kv-bench
            strix-hip-ds41-layer-prefill-bench strix-hip-ds41-f16-wide-tests)
        # routed/shared expert and head kernels at the runner's launch shapes: timings and form checks
        add_executable(strix-hip-ds41-moe-bench tests/hip_ds41_moe_bench.hip)
        target_link_libraries(strix-hip-ds41-moe-bench PRIVATE strix_ds41_layer_hip strix_core)
        list(APPEND strix_ds41_hip_targets strix-hip-ds41-moe-bench)
        add_executable(strix-hip-ds41-expert-once-bench tests/hip_ds41_expert_once_bench.hip)
        target_link_libraries(strix-hip-ds41-expert-once-bench PRIVATE strix_ds41_layer_hip strix_core)
        list(APPEND strix_ds41_hip_targets strix-hip-ds41-expert-once-bench)
        # router fast form, paired F16 projections, compress ahead: against the current kernels (STRIX_DS41_SMALL_OPS_BENCH=1: timings)
        add_executable(strix-hip-ds41-small-ops-tests tests/hip_ds41_small_ops_tests.hip)
        target_link_libraries(strix-hip-ds41-small-ops-tests PRIVATE strix_ds41_layer_hip strix_ds41_attention_hip strix_ds41_formats)
        add_test(NAME strix-hip-ds41-small-ops-tests COMMAND strix-hip-ds41-small-ops-tests)
        list(APPEND strix_ds41_hip_targets strix-hip-ds41-small-ops-tests)
    endif()
    if(BUILD_TESTING)
        # Shared HIP hyper-connection core (src/core/hc_core.hpp) vs the host oracle (strix_hc), bitwise: Hy-V4 Flash
        # sublayer + head (identity comb, F32 fn, bf16 store) and DeepSeek V4.1 (Sinkhorn, F16 fn) Specs, synthetic data.
        add_executable(strix-hip-hc-core-tests tests/hip_hc_core_tests.hip)
        target_link_libraries(strix-hip-hc-core-tests PRIVATE strix_hc strix_ds41_layer "${STRIX_HIP_RUNTIME_LIBRARY}")
        target_include_directories(strix-hip-hc-core-tests PRIVATE include src "${STRIX_HIP_INCLUDE_DIR}")
        add_test(NAME strix-hip-hc-core-tests COMMAND strix-hip-hc-core-tests)
        list(APPEND strix_ds41_hip_targets strix-hip-hc-core-tests)
    endif()
    foreach(target ${strix_ds41_hip_targets})
        set_target_properties(${target} PROPERTIES HIP_STANDARD 20 HIP_STANDARD_REQUIRED ON HIP_ARCHITECTURES "${STRIX_HIP_ARCHS}")
        target_compile_options(${target} PRIVATE ${STRIX_HIP_WAVE32_FLAG} -fno-fast-math -ffp-contract=off
            -fhip-fp32-correctly-rounded-divide-sqrt -fdenormal-fp-math=ieee)
        strix_target_warnings(${target})
    endforeach()
endif()

# deepseek41 prefill: routed experts of T rows (WMMA iu8, decode-identical arithmetic) and the exact
# suffix replay plan.
add_library(strix_ds41_prefill STATIC src/ds41_prefill.cpp)
target_include_directories(strix_ds41_prefill PUBLIC include)
target_compile_features(strix_ds41_prefill PUBLIC cxx_std_20)
strix_target_warnings(strix_ds41_prefill)
if(BUILD_TESTING)
    add_executable(strix-ds41-integer-operand-host-tests tests/ds41_integer_operand_host_tests.cpp)
    target_include_directories(strix-ds41-integer-operand-host-tests PRIVATE
        tests/ds41_integer_host src include)
    target_compile_features(strix-ds41-integer-operand-host-tests PRIVATE cxx_std_20)
    if(MSVC)
        target_compile_options(strix-ds41-integer-operand-host-tests PRIVATE /fp:strict)
    else()
        target_compile_options(strix-ds41-integer-operand-host-tests PRIVATE -ffp-contract=off)
    endif()
    add_test(NAME strix-ds41-integer-operand-host-tests COMMAND strix-ds41-integer-operand-host-tests)
    add_executable(strix-ops-a8-group-host-tests tests/ops_a8_group_host_tests.cpp)
    target_include_directories(strix-ops-a8-group-host-tests PRIVATE tests/ds41_integer_host src include)
    target_compile_features(strix-ops-a8-group-host-tests PRIVATE cxx_std_20)
    strix_target_warnings(strix-ops-a8-group-host-tests)
    if(MSVC)
        target_compile_options(strix-ops-a8-group-host-tests PRIVATE /fp:strict)
    else()
        target_compile_options(strix-ops-a8-group-host-tests PRIVATE -fno-fast-math -ffp-contract=off)
    endif()
    add_test(NAME strix-ops-a8-group-host-tests COMMAND strix-ops-a8-group-host-tests)
    # DS41 attention combine A8 epilogue (exact and flash combine) == the separate quantize pass: topology and addresses.
    add_executable(strix-ds41-attention-a8-epilogue-tests tests/ds41_attention_a8_epilogue_tests.cpp)
    target_include_directories(strix-ds41-attention-a8-epilogue-tests PRIVATE include)
    target_compile_features(strix-ds41-attention-a8-epilogue-tests PRIVATE cxx_std_20)
    strix_target_warnings(strix-ds41-attention-a8-epilogue-tests)
    if(MSVC)
        target_compile_options(strix-ds41-attention-a8-epilogue-tests PRIVATE /fp:strict)
    else()
        target_compile_options(strix-ds41-attention-a8-epilogue-tests PRIVATE -fno-fast-math -ffp-contract=off)
    endif()
    add_test(NAME strix-ds41-attention-a8-epilogue-tests COMMAND strix-ds41-attention-a8-epilogue-tests)
    add_executable(strix-ds41-native-slice-tests tests/ds41_native_slice_tests.cpp)
    target_include_directories(strix-ds41-native-slice-tests PRIVATE src)
    target_link_libraries(strix-ds41-native-slice-tests PRIVATE strix_serve_json strix_ds41_prefill strix_runtime_tier)
    strix_target_warnings(strix-ds41-native-slice-tests)
    add_test(NAME strix-ds41-native-slice-tests COMMAND strix-ds41-native-slice-tests)

    add_executable(strix-ds41-prefill-tests tests/ds41_prefill_tests.cpp)
    target_link_libraries(strix-ds41-prefill-tests PRIVATE strix_ds41_prefill)
    strix_target_warnings(strix-ds41-prefill-tests)
    add_test(NAME strix-ds41-prefill-tests COMMAND strix-ds41-prefill-tests)
    add_executable(strix-ds41-prefill-tuning-tests tests/ds41_prefill_tuning_tests.cpp)
    target_link_libraries(strix-ds41-prefill-tuning-tests PRIVATE strix_ds41_prefill)
    strix_target_warnings(strix-ds41-prefill-tuning-tests)
    add_test(NAME strix-ds41-prefill-tuning-tests COMMAND strix-ds41-prefill-tuning-tests)
    add_executable(strix-ds41-w4a4-cache-tests tests/ds41_w4a4_cache_tests.cpp)
    target_include_directories(strix-ds41-w4a4-cache-tests PRIVATE include)
    target_link_libraries(strix-ds41-w4a4-cache-tests PRIVATE strix_ds41_prefill)  # plan_suffix_replay: the load mask's rows
    target_compile_features(strix-ds41-w4a4-cache-tests PRIVATE cxx_std_20)
    if(MSVC)
        target_compile_definitions(strix-ds41-w4a4-cache-tests PRIVATE _CRT_SECURE_NO_WARNINGS)
    endif()
    strix_target_warnings(strix-ds41-w4a4-cache-tests)
    add_test(NAME strix-ds41-w4a4-cache-tests COMMAND strix-ds41-w4a4-cache-tests)
    # Context-scaled prefill buffers (strix/ds41_prefill_budget.hpp): candidate slots by local window, bit rows.
    add_executable(layer_span_prefill_tests tests/layer_span_prefill_tests.cpp)
    target_include_directories(layer_span_prefill_tests PRIVATE include)
    target_compile_features(layer_span_prefill_tests PRIVATE cxx_std_20)
    strix_target_warnings(layer_span_prefill_tests)
    add_test(NAME layer_span_prefill_tests COMMAND layer_span_prefill_tests)

    add_executable(strix-ds41-prefill-budget-tests tests/ds41_prefill_budget_tests.cpp)
    target_include_directories(strix-ds41-prefill-budget-tests PRIVATE include)
    target_compile_features(strix-ds41-prefill-budget-tests PRIVATE cxx_std_20)
    strix_target_warnings(strix-ds41-prefill-budget-tests)
    add_test(NAME strix-ds41-prefill-budget-tests COMMAND strix-ds41-prefill-budget-tests)
    add_executable(strix-ds41-host-pin-admission-tests tests/ds41_host_pin_admission_tests.cpp)
    target_link_libraries(strix-ds41-host-pin-admission-tests PRIVATE strix_ds41_prefill)
    strix_target_warnings(strix-ds41-host-pin-admission-tests)
    add_test(NAME strix-ds41-host-pin-admission-tests COMMAND strix-ds41-host-pin-admission-tests)
    add_executable(strix-ds41-host-pin-plan-tests tests/ds41_host_pin_plan_tests.cpp)
    target_link_libraries(strix-ds41-host-pin-plan-tests PRIVATE strix_ds41_prefill)
    strix_target_warnings(strix-ds41-host-pin-plan-tests)
    add_test(NAME strix-ds41-host-pin-plan-tests COMMAND strix-ds41-host-pin-plan-tests)
    add_subdirectory(tests/ds41_host_pin_driver_host)
    add_executable(strix-ds41-host-promote-tests tests/ds41_host_promote_tests.cpp)
    target_link_libraries(strix-ds41-host-promote-tests PRIVATE strix_ds41_prefill)
    strix_target_warnings(strix-ds41-host-promote-tests)
    add_test(NAME strix-ds41-host-promote-tests COMMAND strix-ds41-host-promote-tests)
endif()

# The pipeline wire (serving front end, TCP) and the DSpark drafter are not part of the CUDA-only configure.
if(NOT STRIX_CUDA_DS41_ONLY)
# deepseek41 heterogeneous pipeline (portable): the strix/ds41-pipeline-v1 wire between pipeline stages (messages, the
# cut's side sections, TCP) and the tensormeld/engine-describe-v1 description generated from the model file header.
add_library(strix_ds41_pipeline STATIC src/ds41_pipeline_wire.cpp src/ds41_pipeline_multi.cpp src/deepseek41/dspark/ds41_pipeline_dspark.cpp src/deepseek41_describe.cpp)
target_link_libraries(strix_ds41_pipeline PUBLIC strix_family_deepseek41 strix_ds41_prefill strix_serve_json strix_dist_stream)
strix_target_warnings(strix_ds41_pipeline)
# the engine revision --describe-json reports: -DSTRIX_SOURCE_REVISION=..., else the tree's .source-revision file
if(NOT STRIX_SOURCE_REVISION AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/.source-revision")
    file(STRINGS "${CMAKE_CURRENT_SOURCE_DIR}/.source-revision" STRIX_SOURCE_REVISION LIMIT_COUNT 1)
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/.source-revision")
endif()
if(STRIX_SOURCE_REVISION)
    set_source_files_properties(src/deepseek41_describe.cpp PROPERTIES COMPILE_DEFINITIONS "STRIX_SOURCE_REVISION=\"${STRIX_SOURCE_REVISION}\"")
endif()
# the FRONT side (backend interface, TAIL client, state manifest)
add_library(strix_ds41_pipeline_front STATIC src/ds41_pipeline_front.cpp)
target_link_libraries(strix_ds41_pipeline_front PUBLIC strix_ds41_pipeline strix_ds41_runtime)
strix_target_warnings(strix_ds41_pipeline_front)
# a FRONT without layers: replays recorded STEP payloads to a TAIL (exactness and TAIL timing without a FRONT's compute)
if(NOT WIN32)  # pipeline Connection/Listener implement POSIX sockets only
    add_executable(strix-deepseek41-pipeline-replay apps/deepseek41_pipeline_replay_main.cpp)
    target_link_libraries(strix-deepseek41-pipeline-replay PRIVATE strix_ds41_pipeline)
    strix_target_warnings(strix-deepseek41-pipeline-replay)
endif()
if(BUILD_TESTING)
    if(NOT WIN32)  # pipeline Connection/Listener implement POSIX sockets only
        add_executable(strix-ds41-pipeline-wire-tests tests/ds41_pipeline_wire_tests.cpp)
        target_link_libraries(strix-ds41-pipeline-wire-tests PRIVATE strix_ds41_pipeline_front)
        strix_target_warnings(strix-ds41-pipeline-wire-tests)
        add_test(NAME strix-ds41-pipeline-wire-tests COMMAND strix-ds41-pipeline-wire-tests)
        add_executable(strix-ds41-pipeline-multi-tests tests/ds41_pipeline_multi_tests.cpp)
        target_link_libraries(strix-ds41-pipeline-multi-tests PRIVATE strix_ds41_pipeline)
        strix_target_warnings(strix-ds41-pipeline-multi-tests)
        add_test(NAME strix-ds41-pipeline-multi-tests COMMAND strix-ds41-pipeline-multi-tests)
    endif()
    # Stage numerical identity and composition (header only, every host).
    add_executable(strix-ds41-pipeline-identity-tests tests/ds41_pipeline_identity_tests.cpp)
    target_include_directories(strix-ds41-pipeline-identity-tests PRIVATE include)
    target_compile_features(strix-ds41-pipeline-identity-tests PRIVATE cxx_std_20)
    strix_target_warnings(strix-ds41-pipeline-identity-tests)
    add_test(NAME strix-ds41-pipeline-identity-tests COMMAND strix-ds41-pipeline-identity-tests)
    add_executable(strix-ds41-pipeline-dspark-tests tests/ds41_pipeline_dspark_tests.cpp)
    target_link_libraries(strix-ds41-pipeline-dspark-tests PRIVATE strix_ds41_pipeline)
    strix_target_warnings(strix-ds41-pipeline-dspark-tests)
    add_executable(strix-deepseek41-describe-tests tests/deepseek41_describe_tests.cpp)
    target_link_libraries(strix-deepseek41-describe-tests PRIVATE strix_ds41_pipeline)
    strix_target_warnings(strix-deepseek41-describe-tests)
    add_test(NAME strix-deepseek41-describe-tests COMMAND strix-deepseek41-describe-tests)
    # the layer-cut seam the shared partition planner prices (models/deepseek-v4.1-flash.toml) == the pipeline step's bytes
    add_executable(strix-ds41-pipeline-seam-tests tests/ds41_pipeline_seam_tests.cpp)
    target_link_libraries(strix-ds41-pipeline-seam-tests PRIVATE strix_ds41_pipeline strix_model_description)
    target_compile_definitions(strix-ds41-pipeline-seam-tests PRIVATE STRIX_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}")
    strix_target_warnings(strix-ds41-pipeline-seam-tests)
    add_test(NAME strix-ds41-pipeline-seam-tests COMMAND strix-ds41-pipeline-seam-tests)
    # a FRONT's packed boundary export (strix/ds41_pipeline_export.hpp): one buffer, one wait, the same STEP bytes
    add_executable(strix-ds41-pipeline-export-tests tests/ds41_pipeline_export_tests.cpp)
    target_link_libraries(strix-ds41-pipeline-export-tests PRIVATE strix_ds41_pipeline)
    strix_target_warnings(strix-ds41-pipeline-export-tests)
    add_test(NAME strix-ds41-pipeline-export-tests COMMAND strix-ds41-pipeline-export-tests)
    # the per-layer state a stage holds (strix/ds41_stage_state.hpp): a TAIL keeps only its cut's live-in state before first
    add_executable(strix-ds41-stage-state-tests tests/ds41_stage_state_tests.cpp)
    target_link_libraries(strix-ds41-stage-state-tests PRIVATE strix_ds41_pipeline strix_ds41_runtime)
    strix_target_warnings(strix-ds41-stage-state-tests)
    add_test(NAME strix-ds41-stage-state-tests COMMAND strix-ds41-stage-state-tests)
    # length routing of the prefill (local two-node prefill vs offload + state handoff; header only)
    add_executable(strix-ds41-prefill-route-tests tests/ds41_prefill_route_tests.cpp)
    target_link_libraries(strix-ds41-prefill-route-tests PRIVATE strix_serve_json)
    strix_target_warnings(strix-ds41-prefill-route-tests)
    add_test(NAME strix-ds41-prefill-route-tests COMMAND strix-ds41-prefill-route-tests)
endif()
# deepseek41 expert server (portable part): the strix/ds41-expert-rpc-v1 wire between a parts-host and expert servers
# (POSIX or Winsock), the server's session loop (direct or relay over two ranks) and its CPU reference backend, and the
# round-trip probe. The HIP backend is below (STRIX_ENABLE_HIP_RUNTIME). Strict FP: the server folds and the reference
# combine must keep the one-device combine's bits.
add_library(strix_ds41_xrpc STATIC src/ds41_expert_rpc.cpp)
target_include_directories(strix_ds41_xrpc PUBLIC include)
target_link_libraries(strix_ds41_xrpc PUBLIC strix_dist_stream)
target_compile_features(strix_ds41_xrpc PUBLIC cxx_std_20)
strix_target_warnings(strix_ds41_xrpc)
add_library(strix_ds41_xs STATIC src/ds41_expert_server.cpp)
target_link_libraries(strix_ds41_xs PUBLIC strix_ds41_xrpc strix_ds41_formats strix_core Threads::Threads)
strix_target_warnings(strix_ds41_xs)
add_executable(strix-ds41-xs-probe apps/ds41_xs_probe_main.cpp)
target_link_libraries(strix-ds41-xs-probe PRIVATE strix_ds41_xrpc Threads::Threads)
strix_target_warnings(strix-ds41-xs-probe)
add_executable(strix-ds41-xs-check apps/ds41_xs_check_main.cpp)
target_link_libraries(strix-ds41-xs-check PRIVATE strix_ds41_xs)
strix_target_warnings(strix-ds41-xs-check)
if(NOT STRIX_ENABLE_HIP_RUNTIME)
    add_executable(strix-deepseek41-expert-server apps/deepseek41_expert_server_main.cpp)
    target_link_libraries(strix-deepseek41-expert-server PRIVATE strix_ds41_xs)
    strix_target_warnings(strix-deepseek41-expert-server)
endif()
if(BUILD_TESTING)
    add_executable(strix-ds41-expert-rpc-tests tests/ds41_expert_rpc_tests.cpp)
    target_link_libraries(strix-ds41-expert-rpc-tests PRIVATE strix_ds41_xs)
    strix_target_warnings(strix-ds41-expert-rpc-tests)
    add_test(NAME strix-ds41-expert-rpc-tests COMMAND strix-ds41-expert-rpc-tests)
endif()
if(STRIX_ENABLE_HIP_RUNTIME)
    # the HIP backend (routed experts resident on a gfx1151 node) and the server with relay over USB4
    add_library(strix_ds41_xs_hip STATIC src/hip_ds41_expert_backend.hip)
    target_link_libraries(strix_ds41_xs_hip PUBLIC strix_ds41_xs strix_ds41_hip strix_device_hip "${STRIX_HIP_RUNTIME_LIBRARY}")
    target_include_directories(strix_ds41_xs_hip PUBLIC include "${STRIX_HIP_INCLUDE_DIR}")
    set_target_properties(strix_ds41_xs_hip PROPERTIES HIP_STANDARD 20 HIP_STANDARD_REQUIRED ON HIP_ARCHITECTURES "${STRIX_HIP_ARCHS}")
    target_compile_options(strix_ds41_xs_hip PRIVATE ${STRIX_HIP_WAVE32_FLAG} -fno-fast-math -ffp-contract=off
        -fhip-fp32-correctly-rounded-divide-sqrt -fdenormal-fp-math=ieee)
    strix_target_warnings(strix_ds41_xs_hip)
    add_executable(strix-deepseek41-expert-server apps/deepseek41_expert_server_main.cpp)
    target_link_libraries(strix-deepseek41-expert-server PRIVATE strix_ds41_xs_hip strix_dist)
    target_compile_definitions(strix-deepseek41-expert-server PRIVATE STRIX_XS_WITH_HIP)
    strix_target_warnings(strix-deepseek41-expert-server)
endif()
if(NOT MSVC)
    foreach(target strix_ds41_xrpc strix_ds41_xs)
        target_compile_options(${target} PRIVATE -ffp-contract=off)
    endforeach()
    target_compile_options(strix-ds41-xs-check PRIVATE -ffp-contract=off)
    if(BUILD_TESTING)
        target_compile_options(strix-ds41-expert-rpc-tests PRIVATE -ffp-contract=off)
    endif()
endif()
if(STRIX_ENABLE_HIP_RUNTIME)
    add_library(strix_ds41_prefill_hip STATIC src/hip_ds41_prefill.hip)
    target_link_libraries(strix_ds41_prefill_hip PUBLIC strix_ds41_prefill strix_ds41_hip strix_ds41_formats "${STRIX_HIP_RUNTIME_LIBRARY}")
    target_include_directories(strix_ds41_prefill_hip PUBLIC include "${STRIX_HIP_INCLUDE_DIR}" PRIVATE src)
    # Two-rank prefill of one MoE layer (expert halves, half sums exchanged per chunk).
    add_executable(strix-ds41-prefill-pair apps/ds41_prefill_pair_main.hip)
    target_link_libraries(strix-ds41-prefill-pair PRIVATE strix_ds41_prefill_hip strix_ds41_hip strix_dist strix_core)
    set(strix_ds41_prefill_hip_targets strix_ds41_prefill_hip strix-ds41-prefill-pair)
    if(BUILD_TESTING)
        add_executable(strix-hip-ds41-prefill-tests tests/hip_ds41_prefill_tests.hip)
        target_link_libraries(strix-hip-ds41-prefill-tests PRIVATE strix_ds41_prefill_hip strix_ds41_hip strix_core)
        add_test(NAME strix-hip-ds41-prefill-tests COMMAND strix-hip-ds41-prefill-tests)
        # FAST lever ds41-moe-relaxed-v1: error vs the exact batch kernels + timings
        add_executable(strix-hip-ds41-fast-moe-tests tests/hip_ds41_fast_moe_tests.hip)
        target_link_libraries(strix-hip-ds41-fast-moe-tests PRIVATE strix_ds41_prefill_hip strix_ds41_hip strix_core)
        add_test(NAME strix-hip-ds41-fast-moe-tests COMMAND strix-hip-ds41-fast-moe-tests --no-timing)
        list(APPEND strix_ds41_prefill_hip_targets strix-hip-ds41-fast-moe-tests)
        list(APPEND strix_ds41_prefill_hip_targets strix-hip-ds41-prefill-tests)
    endif()
    foreach(target ${strix_ds41_prefill_hip_targets})
        set_target_properties(${target} PROPERTIES HIP_STANDARD 20 HIP_STANDARD_REQUIRED ON HIP_ARCHITECTURES "${STRIX_HIP_ARCHS}")
        target_compile_options(${target} PRIVATE ${STRIX_HIP_WAVE32_FLAG} -fno-fast-math -ffp-contract=off
            -fhip-fp32-correctly-rounded-divide-sqrt -fdenormal-fp-math=ieee)
        strix_target_warnings(${target})
    endforeach()
endif()

# deepseek41 DSpark drafter: host reference (declared arithmetic) and device kernels.
add_library(strix_ds41_dspark STATIC src/deepseek41/dspark/ds41_dspark.cpp src/deepseek41/dspark/ds41_dspark_files.cpp src/deepseek41/dspark/ds41_dspark_driver.cpp src/deepseek41/dspark/ds41_dspark_vocab.cpp)
target_link_libraries(strix_ds41_dspark PUBLIC strix_ds41_formats strix_core strix_weight_archive strix_spec)
find_package(Threads REQUIRED)
target_link_libraries(strix_ds41_dspark PUBLIC Threads::Threads)
strix_target_warnings(strix_ds41_dspark)
if(NOT MSVC)
    target_compile_options(strix_ds41_dspark PRIVATE -ffp-contract=off)
endif()
if(BUILD_TESTING)
    add_executable(strix-ds41-dspark-table-tests tests/ds41_dspark_table_tests.cpp)
    target_link_libraries(strix-ds41-dspark-table-tests PRIVATE strix_ds41_dspark strix_core)
    strix_target_warnings(strix-ds41-dspark-table-tests)
    add_test(NAME strix-ds41-dspark-table-tests COMMAND strix-ds41-dspark-table-tests)
    # A pruned stage (fewer router rows, compacted routed tensors) against the masked full stage (CPU reference).
    add_executable(strix-ds41-dspark-keep-tests tests/ds41_dspark_keep_tests.cpp)
    target_link_libraries(strix-ds41-dspark-keep-tests PRIVATE strix_ds41_dspark strix_core)
    strix_target_warnings(strix-ds41-dspark-keep-tests)
    add_test(NAME strix-ds41-dspark-keep-tests COMMAND strix-ds41-dspark-keep-tests)
    # The batched draft schedule (header only: no engine library, no device).
    add_executable(strix-ds41-dspark-batch-plan-tests tests/ds41_dspark_batch_plan_tests.cpp)
    target_include_directories(strix-ds41-dspark-batch-plan-tests PRIVATE include)
    target_compile_features(strix-ds41-dspark-batch-plan-tests PRIVATE cxx_std_20)
    strix_target_warnings(strix-ds41-dspark-batch-plan-tests)
    add_test(NAME strix-ds41-dspark-batch-plan-tests COMMAND strix-ds41-dspark-batch-plan-tests)
    # Admission of the shared DSpark candidate Markov chain (host / device form; header only, no device).
    add_executable(strix-dspark-markov-gate-tests tests/dspark_markov_gate_tests.cpp)
    target_include_directories(strix-dspark-markov-gate-tests PRIVATE include)
    target_compile_features(strix-dspark-markov-gate-tests PRIVATE cxx_std_20)
    strix_target_warnings(strix-dspark-markov-gate-tests)
    add_test(NAME strix-dspark-markov-gate-tests COMMAND strix-dspark-markov-gate-tests)
    # Host plan of the shared candidate Markov chain over a whole vocabulary (ERNIE binding): switches, H split, lane
    # reply words, and a host model of the hinged readout (candidate-set equivalence, refusal, negative controls).
    add_executable(strix-dspark-markov-cand-plan-tests tests/dspark_markov_cand_plan_tests.cpp)
    target_include_directories(strix-dspark-markov-cand-plan-tests PRIVATE include)
    target_compile_features(strix-dspark-markov-cand-plan-tests PRIVATE cxx_std_20)
    strix_target_warnings(strix-dspark-markov-cand-plan-tests)
    if(MSVC)
        target_compile_options(strix-dspark-markov-cand-plan-tests PRIVATE /fp:strict)
    else()
        target_compile_options(strix-dspark-markov-cand-plan-tests PRIVATE -ffp-contract=off -fno-fast-math)
    endif()
    add_test(NAME strix-dspark-markov-cand-plan-tests COMMAND strix-dspark-markov-cand-plan-tests)
    # DSpark shortlist draft domain over the shared shortlist head, and its DeepSeek V4.1 binding (host only).
    add_executable(strix-dspark-shortlist-domain-tests tests/dspark_shortlist_domain_tests.cpp)
    target_include_directories(strix-dspark-shortlist-domain-tests PRIVATE include)
    target_compile_features(strix-dspark-shortlist-domain-tests PRIVATE cxx_std_20)
    strix_target_warnings(strix-dspark-shortlist-domain-tests)
    add_test(NAME strix-dspark-shortlist-domain-tests COMMAND strix-dspark-shortlist-domain-tests)
    # Chained block drafting policy (header only: strix/spec/chain_window.hpp).
    add_executable(strix-spec-chain-window-tests tests/spec_chain_window_tests.cpp)
    target_include_directories(strix-spec-chain-window-tests PRIVATE include)
    target_compile_features(strix-spec-chain-window-tests PRIVATE cxx_std_20)
    strix_target_warnings(strix-spec-chain-window-tests)
    add_test(NAME strix-spec-chain-window-tests COMMAND strix-spec-chain-window-tests)
    add_executable(strix-deepseek41-batch-rows-tests tests/deepseek41_batch_rows_tests.cpp)
    target_include_directories(strix-deepseek41-batch-rows-tests PRIVATE include)
    target_compile_features(strix-deepseek41-batch-rows-tests PRIVATE cxx_std_20)
    strix_target_warnings(strix-deepseek41-batch-rows-tests)
    add_test(NAME strix-deepseek41-batch-rows-tests COMMAND strix-deepseek41-batch-rows-tests)
    # Head-row placement of the hybrid rot-lut overlay head and the trellis HEADOUT head: one rule for the rank
    # command line and the HTTP batch forward (strix/ds41_head_rows.hpp).
    add_executable(strix-deepseek41-head-rows-tests tests/deepseek41_head_rows_tests.cpp)
    target_include_directories(strix-deepseek41-head-rows-tests PRIVATE include)
    target_compile_features(strix-deepseek41-head-rows-tests PRIVATE cxx_std_20)
    strix_target_warnings(strix-deepseek41-head-rows-tests)
    add_test(NAME strix-deepseek41-head-rows-tests COMMAND strix-deepseek41-head-rows-tests)
    add_executable(strix-deepseek41-prefill-lease-tests tests/deepseek41_prefill_lease_tests.cpp)
    target_include_directories(strix-deepseek41-prefill-lease-tests PRIVATE include)
    target_compile_features(strix-deepseek41-prefill-lease-tests PRIVATE cxx_std_20)
    strix_target_warnings(strix-deepseek41-prefill-lease-tests)
    add_test(NAME strix-deepseek41-prefill-lease-tests COMMAND strix-deepseek41-prefill-lease-tests)
endif()
add_executable(strix-deepseek41-dspark apps/deepseek41_dspark_main.cpp)
target_link_libraries(strix-deepseek41-dspark PRIVATE strix_ds41_runtime strix_ds41_dspark)
strix_target_warnings(strix-deepseek41-dspark)
if(STRIX_ENABLE_HIP_RUNTIME)
    add_library(strix_ds41_dspark_hip STATIC src/deepseek41/dspark/hip_ds41_dspark.hip)
    target_link_libraries(strix_ds41_dspark_hip PUBLIC strix_ds41_dspark strix_ds41_hip)
    set(strix_ds41_dspark_hip_targets strix_ds41_dspark_hip)
    if(BUILD_TESTING)
        add_executable(strix-hip-ds41-dspark-tests tests/hip_ds41_dspark_tests.hip)
        target_link_libraries(strix-hip-ds41-dspark-tests PRIVATE strix_ds41_dspark_hip strix_dist strix_core)
        add_test(NAME strix-hip-ds41-dspark-tests COMMAND strix-hip-ds41-dspark-tests)
        list(APPEND strix_ds41_dspark_hip_targets strix-hip-ds41-dspark-tests)
    endif()
    add_executable(strix-ds41-dspark-rank tests/deepseek41/dspark/ds41_dspark_rank_main.hip)
    target_link_libraries(strix-ds41-dspark-rank PRIVATE strix_ds41_dspark_hip strix_dist)
    list(APPEND strix_ds41_dspark_hip_targets strix-ds41-dspark-rank)
    # DSpark windows inside BatchForward (several requests per step): drafting contexts per request, the planner
    add_library(strix_ds41_batch_dspark STATIC src/deepseek41/dspark/hip_deepseek41_batch_dspark.hip)
    target_link_libraries(strix_ds41_batch_dspark PUBLIC strix_ds41_dspark_hip strix_ds41_batch_forward strix_lookup strix_spec)
    list(APPEND strix_ds41_dspark_hip_targets strix_ds41_batch_dspark)
    add_executable(strix-deepseek41-dspark-rank apps/deepseek41_dspark_rank_main.hip)
    target_link_libraries(strix-deepseek41-dspark-rank PRIVATE strix_ds41_dspark_hip strix_ds41_device_forward strix_dist)
    list(APPEND strix_ds41_dspark_hip_targets strix-deepseek41-dspark-rank)
    add_executable(strix-ds41-dspark-replay tests/deepseek41/dspark/ds41_dspark_replay_main.hip)
    target_link_libraries(strix-ds41-dspark-replay PRIVATE strix_ds41_dspark_hip)
    list(APPEND strix_ds41_dspark_hip_targets strix-ds41-dspark-replay)
    # the drafter of a pipeline TAIL (speculative extension of strix/ds41-pipeline-v1)
    add_library(strix_ds41_spec_tail STATIC src/hip_ds41_spec_tail.hip)
    target_link_libraries(strix_ds41_spec_tail PUBLIC strix_ds41_dspark_hip)
    list(APPEND strix_ds41_dspark_hip_targets strix_ds41_spec_tail)
    if(TARGET strix-deepseek41-rank)
        target_link_libraries(strix-deepseek41-rank PRIVATE strix_ds41_spec_tail)
    endif()
    foreach(target ${strix_ds41_dspark_hip_targets})
        set_target_properties(${target} PROPERTIES HIP_STANDARD 20 HIP_STANDARD_REQUIRED ON HIP_ARCHITECTURES "${STRIX_HIP_ARCHS}")
        target_compile_options(${target} PRIVATE ${STRIX_HIP_WAVE32_FLAG} -fno-fast-math -ffp-contract=off
            -fhip-fp32-correctly-rounded-divide-sqrt -fdenormal-fp-math=ieee)
        strix_target_warnings(${target})
    endforeach()
endif()
# deepseek41 device prefill: T rows of the decode plan per layer (one node or one of two ranks) and its app.
if(STRIX_ENABLE_HIP_RUNTIME)
    add_library(strix_ds41_device_prefill STATIC src/hip_deepseek41_prefill.hip)
    target_link_libraries(strix_ds41_device_prefill PUBLIC strix_ds41_xport strix_ds41_device_forward strix_ds41_prefill_hip strix_ds41_layer_hip
        strix_ds41_attention_hip strix_dist strix_ds41_k2_hip PRIVATE strix_tiled_core strix_exec)
    target_include_directories(strix_ds41_device_prefill PUBLIC include "${STRIX_HIP_INCLUDE_DIR}")
    set_target_properties(strix_ds41_device_prefill PROPERTIES HIP_STANDARD 20 HIP_STANDARD_REQUIRED ON HIP_ARCHITECTURES "${STRIX_HIP_ARCHS}")
    target_compile_options(strix_ds41_device_prefill PRIVATE ${STRIX_HIP_WAVE32_FLAG} -fno-fast-math -ffp-contract=off
        -fhip-fp32-correctly-rounded-divide-sqrt -fdenormal-fp-math=ieee)
    strix_target_warnings(strix_ds41_device_prefill)
    add_executable(strix-deepseek41-prefill apps/deepseek41_prefill_main.cpp)
    target_link_libraries(strix-deepseek41-prefill PRIVATE strix_ds41_device_prefill strix_ds41_device_forward strix_ds41_batch_forward strix_dist)
    strix_target_warnings(strix-deepseek41-prefill)
    add_executable(strix-deepseek41-prefill-quality apps/deepseek41_prefill_quality_main.cpp)
    target_link_libraries(strix-deepseek41-prefill-quality PRIVATE strix_ds41_device_prefill strix_ds41_runtime strix_dist)
    strix_target_warnings(strix-deepseek41-prefill-quality)
    add_executable(strix-deepseek41-prefill-continue apps/deepseek41_prefill_continue_main.cpp)
    target_link_libraries(strix-deepseek41-prefill-continue PRIVATE strix_ds41_device_prefill strix_ds41_batch_forward strix_dist)
    strix_target_warnings(strix-deepseek41-prefill-continue)

    # long context: the device prefill's attention state handed to the decode forward (or read from a file), then decode
    add_executable(strix-deepseek41-longctx apps/deepseek41_longctx_main.cpp)
    target_link_libraries(strix-deepseek41-longctx PRIVATE strix_ds41_device_prefill strix_ds41_device_forward strix_dist)
    strix_target_warnings(strix-deepseek41-longctx)
    # prefix cache gate: a prompt resumed from cached block states == its fresh prefill (tokens, logits, state digest)
    add_executable(strix-deepseek41-prefix apps/deepseek41_prefix_main.cpp)
    target_link_libraries(strix-deepseek41-prefix PRIVATE strix_ds41_device_prefill strix_ds41_batch_forward strix_dist)
    strix_target_warnings(strix-deepseek41-prefix)
endif()
endif()  # NOT STRIX_CUDA_DS41_ONLY
# Host-forward capture for the CUDA layer-core check (host only; also built with the CUDA backend).
if(STRIX_DS41_TAP_CAPTURE OR STRIX_ENABLE_CUDA_DS41)
    add_executable(strix-ds41-tap-capture tests/cuda/ds41_core_tap_capture.cpp)
    target_link_libraries(strix-ds41-tap-capture PRIVATE strix_ds41_runtime)
    strix_target_warnings(strix-ds41-tap-capture)
endif()
# strix/ds41-expert-rpc-v1 (std only, POSIX or Winsock): the wire between a parts-host and expert servers.
# Strict FP: the reference combine must keep the one-device combine's bits. Defined once: the expert server block above
# defines it when that part of the tree is configured.
if(NOT TARGET strix_ds41_xrpc)
    add_library(strix_ds41_xrpc STATIC src/ds41_expert_rpc.cpp)
    target_include_directories(strix_ds41_xrpc PUBLIC include)
    target_link_libraries(strix_ds41_xrpc PUBLIC strix_dist_stream)
    target_compile_features(strix_ds41_xrpc PUBLIC cxx_std_20)
    strix_target_warnings(strix_ds41_xrpc)
    if(NOT MSVC)
        target_compile_options(strix_ds41_xrpc PRIVATE -ffp-contract=off)
    endif()
endif()
if(BUILD_TESTING)
    add_executable(strix-ds41-rtx-profile-tests tests/ds41_rtx_profile_tests.cpp)
    target_link_libraries(strix-ds41-rtx-profile-tests PRIVATE strix_ds41_rtx_profile)
    strix_target_warnings(strix-ds41-rtx-profile-tests)
    add_test(NAME strix-ds41-rtx-profile-tests COMMAND strix-ds41-rtx-profile-tests)
    set_tests_properties(strix-ds41-rtx-profile-tests PROPERTIES LABELS "cpu;profile")
endif()
# deepseek41 CUDA backend (sm_120, sm_89, sm_86): layer kernels with the declared arithmetic of ds41-exact-v1,
# checked against the host references. Off by default; nothing else depends on it. The kernels use the INT8
# mma.sync / ldmatrix / cp.async these architectures share (same bits on each); select_device() refuses a device
# the build has no code for.
if(STRIX_ENABLE_CUDA_DS41)
    add_executable(strix-cuda-ds41-attention-alloc-tests tests/cuda/ds41_attention_alloc_tests.cpp)
    target_link_libraries(strix-cuda-ds41-attention-alloc-tests PRIVATE strix_ds41_attention strix_ds41_prefill)
    strix_target_warnings(strix-cuda-ds41-attention-alloc-tests)
    if(BUILD_TESTING)
        add_test(NAME strix-cuda-ds41-attention-alloc-tests COMMAND strix-cuda-ds41-attention-alloc-tests)
    endif()
    if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
        set(CMAKE_CUDA_ARCHITECTURES "120a;89;86")  # 120a: sm_120 plus the e4m3 mma of the FAST prefill GEMM
    endif()
    enable_language(CUDA)
    find_package(CUDAToolkit REQUIRED)
    include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/StrixCudaBackend.cmake)
    set(STRIX_DS41_CUDA_SOURCES src/cuda/models/ds41/ds41_cuda_common.cu src/cuda/models/ds41/ds41_core.cu src/cuda/models/ds41/ds41_core_norm.cu
        src/cuda/models/ds41/ds41_core_moe.cu src/cuda/models/ds41/ds41_core_io.cu ${STRIX_CUDA_CORE_DENSE_SOURCES} src/cuda/models/ds41/ds41_core_mma.cu src/cuda/models/ds41/ds41_router_v2.cu
        src/cuda/models/ds41/ds41_core_layer.cu src/cuda/models/ds41/ds41_dense_nvfp4.cu
        src/cuda/core/dense/q8_a8_packed.cu src/cuda/core/device_image.cu src/cuda/core/engram_rows.cu
        src/cuda/core/route_select_ordered.cu)
    # Every deepseek41 CUDA binary resolves its device through the start gate before its first allocation.
    include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/StrixDevice.cmake)
    # Shared nvfp4-a8-v1 converter (strix/cuda/core/nvfp4_a8_cuda.hpp) and its host oracles, for the DS41 dense
    # onfly route (--dense-nvfp4-onfly). The Qwen-only configuration compiles the same sources into strix_qwen_cuda.
    add_library(strix_cuda_nvfp4_a8 STATIC src/cuda/core/nvfp4_a8.cu src/cuda/core/nvfp4_a8_reference.cpp)
    target_include_directories(strix_cuda_nvfp4_a8 PUBLIC include)
    target_link_libraries(strix_cuda_nvfp4_a8 PUBLIC strix-weight CUDA::cudart)
    add_library(strix_ds41_cuda STATIC ${STRIX_DS41_CUDA_SOURCES} src/cuda/core/head_screened_q8.cu)
    set_property(SOURCE src/cuda/core/head_screened_q8.cu APPEND PROPERTY INCLUDE_DIRECTORIES "${CMAKE_CURRENT_SOURCE_DIR}/src")
    target_link_libraries(strix_ds41_cuda PUBLIC strix_ds41_layer strix_ds41_formats strix_family_deepseek41 strix_device strix_cuda_core CUDA::cudart
        strix_cuda_nvfp4_a8)
    target_include_directories(strix_ds41_cuda PUBLIC include)
    set(strix_ds41_cuda_targets strix_ds41_cuda strix_cuda_nvfp4_a8)
    if(BUILD_TESTING)
        add_executable(strix-cuda-screened-head-q8 tools/bench/screened_q8.cu)
        target_link_libraries(strix-cuda-screened-head-q8 PRIVATE strix_ds41_cuda)
        list(APPEND strix_ds41_cuda_targets strix-cuda-screened-head-q8)
        add_test(NAME strix-cuda-screened-head-q8 COMMAND strix-cuda-screened-head-q8)
    endif()
    # CUDA backend core, model-agnostic: logprob partials of device rows (same contract as src/hip_logprob_partials.hip)
    add_library(strix_cuda_logprob STATIC src/cuda/logprob_partials.cu)
    target_link_libraries(strix_cuda_logprob PUBLIC strix_core CUDA::cudart)
    target_include_directories(strix_cuda_logprob PUBLIC include)
    target_compile_options(strix_cuda_logprob PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--fmad=false>)
    list(APPEND strix_ds41_cuda_targets strix_cuda_logprob)
    if(BUILD_TESTING)
        add_executable(strix-cuda-logprob-partials-tests tests/cuda/logprob_partials_tests.cu)
        target_link_libraries(strix-cuda-logprob-partials-tests PRIVATE strix_cuda_logprob strix_core)
        target_compile_options(strix-cuda-logprob-partials-tests PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--fmad=false>)
        add_test(NAME strix-cuda-logprob-partials-tests COMMAND strix-cuda-logprob-partials-tests)
        list(APPEND strix_ds41_cuda_targets strix-cuda-logprob-partials-tests)
    endif()
    if(BUILD_TESTING)
        add_executable(strix-cuda-engram-wait-tests tests/cuda_engram_wait_tests.cu)
        target_link_libraries(strix-cuda-engram-wait-tests PRIVATE strix_ds41_cuda)
        add_test(NAME strix-cuda-engram-wait-tests COMMAND strix-cuda-engram-wait-tests)
        list(APPEND strix_ds41_cuda_targets strix-cuda-engram-wait-tests)
        add_executable(strix-cuda-ds41-core-tests tests/cuda/ds41_core_tests.cu)
        target_link_libraries(strix-cuda-ds41-core-tests PRIVATE strix_ds41_cuda strix_ds41_layer strix_ds41_formats)
        add_test(NAME strix-cuda-ds41-core-tests COMMAND strix-cuda-ds41-core-tests)
        list(APPEND strix_ds41_cuda_targets strix-cuda-ds41-core-tests)
        # dense onfly binding of the shared nvfp4-a8-v1 core: image and GEMV == the shared host oracles, bitwise
        add_executable(strix-cuda-ds41-dense-nvfp4-tests tests/cuda/ds41_dense_nvfp4_tests.cu)
        target_link_libraries(strix-cuda-ds41-dense-nvfp4-tests PRIVATE strix_ds41_cuda)
        add_test(NAME strix-cuda-ds41-dense-nvfp4-tests COMMAND strix-cuda-ds41-dense-nvfp4-tests)
        list(APPEND strix_ds41_cuda_targets strix-cuda-ds41-dense-nvfp4-tests)
        # real weights (STRIX_DS41_FIXTURE_GGUF: dense tensors of layers 0-2, embedding, head); skips without it
        add_executable(strix-cuda-ds41-core-real-tests tests/cuda/ds41_core_real_tests.cu)
        target_link_libraries(strix-cuda-ds41-core-real-tests PRIVATE strix_ds41_cuda strix_family_deepseek41)
        add_test(NAME strix-cuda-ds41-core-real-tests COMMAND strix-cuda-ds41-core-real-tests)
        list(APPEND strix_ds41_cuda_targets strix-cuda-ds41-core-real-tests)
        # timing of the layer core on real weights (not a test)
        add_executable(strix-cuda-ds41-core-bench tests/cuda/ds41_core_bench.cu)
        target_link_libraries(strix-cuda-ds41-core-bench PRIVATE strix_ds41_cuda strix_family_deepseek41)
        list(APPEND strix_ds41_cuda_targets strix-cuda-ds41-core-bench)
        # replay of a host-forward capture on the device (needs a capture and the weights; not a ctest)
        add_executable(strix-cuda-ds41-core-tap-check tests/cuda/ds41_core_tap_check.cu)
        target_link_libraries(strix-cuda-ds41-core-tap-check PRIVATE strix_ds41_cuda strix_family_deepseek41)
        list(APPEND strix_ds41_cuda_targets strix-cuda-ds41-core-tap-check)
        add_executable(strix-cuda-ds41-decode-fusions-tests tests/cuda/ds41_decode_fusions_tests.cu)
        target_link_libraries(strix-cuda-ds41-decode-fusions-tests PRIVATE strix_ds41_cuda)
        add_test(NAME strix-cuda-ds41-decode-fusions-tests COMMAND strix-cuda-ds41-decode-fusions-tests)
        set_tests_properties(strix-cuda-ds41-decode-fusions-tests PROPERTIES SKIP_RETURN_CODE 77)
        list(APPEND strix_ds41_cuda_targets strix-cuda-ds41-decode-fusions-tests)
    endif()
    # Shared H64 pair format CUDA walks (rot-lut325 / rot-lut275 / rot-lut225) for DS41 routed slots when CudaCore is not already loaded.
    if(NOT TARGET strix_cuda_rot_lut325)
        add_library(strix_cuda_rot_lut325 STATIC src/cuda/core/rot_lut325_cuda.cu src/cuda/core/rot_lut275_cuda.cu
            src/cuda/core/rot_lut225_cuda.cu)
        target_include_directories(strix_cuda_rot_lut325 PUBLIC include PRIVATE src)
        target_compile_features(strix_cuda_rot_lut325 PUBLIC cxx_std_20)
        target_compile_options(strix_cuda_rot_lut325 PRIVATE
            $<$<COMPILE_LANGUAGE:CUDA>:--fmad=false;--prec-div=true;--prec-sqrt=true;--ftz=false>)
        if(MSVC)
            target_compile_options(strix_cuda_rot_lut325 PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/EHsc,/Zc:preprocessor,/utf-8>)
        endif()
        list(APPEND strix_ds41_cuda_targets strix_cuda_rot_lut325)
    endif()
    # routed experts: decode GEMVs, prefill grouped GEMM, device routes, rot-lut275/325 slots and the combine (docs/models/deepseek-v4.1/cuda-numeric-identity.md)
    add_library(strix_cuda_mxfp4 STATIC src/cuda/core/moe_mxfp4.cu)
    target_include_directories(strix_cuda_mxfp4 PUBLIC include PRIVATE src)
    target_compile_options(strix_cuda_mxfp4 PRIVATE --expt-relaxed-constexpr -Xptxas=-v)
    add_executable(strix-cuda-mxfp4-tests tests/cuda_mxfp4_tests.cu)
    target_link_libraries(strix-cuda-mxfp4-tests PRIVATE strix_cuda_mxfp4)
    list(APPEND strix_ds41_cuda_targets strix_cuda_mxfp4 strix-cuda-mxfp4-tests)
    if(BUILD_TESTING AND "120a" IN_LIST CMAKE_CUDA_ARCHITECTURES)
        add_test(NAME strix-cuda-mxfp4-tests COMMAND strix-cuda-mxfp4-tests)
        set_tests_properties(strix-cuda-mxfp4-tests PROPERTIES LABELS "gpu;mx" TIMEOUT 120)
    endif()

    add_library(strix_ds41_cuda_moe STATIC src/cuda/models/ds41/ds41_moe.cu src/cuda/models/ds41/ds41_moe_grouped.cu src/cuda/models/ds41/ds41_moe_fast.cu src/cuda/models/ds41/ds41_moe_v2.cu)
    target_link_libraries(strix_ds41_cuda_moe PUBLIC strix_ds41_cuda strix_ds41_formats strix_cuda_rot_lut325)
    list(APPEND strix_ds41_cuda_targets strix_ds41_cuda_moe)
    # shared CUDA trellis routed experts (K1 / K2 / mixed per-matrix descriptors; src/cuda/core/trellis_experts.hpp)
    add_library(strix_cuda_trellis_experts STATIC src/cuda/core/trellis_experts.cu)
    target_include_directories(strix_cuda_trellis_experts PUBLIC include PRIVATE src)
    target_link_libraries(strix_cuda_trellis_experts PUBLIC CUDA::cudart)
    list(APPEND strix_ds41_cuda_targets strix_cuda_trellis_experts)
    # K2 / K1 / K2+K1 trellis routed experts of deepseek41 (FAST decode_k2_experts, default off): the CUDA site over the
    # ds41::k2 pack loader, the engine's routes and combine
    add_library(strix_ds41_cuda_k2 STATIC src/cuda/models/ds41/ds41_k2_experts.cu)
    target_include_directories(strix_ds41_cuda_k2 PUBLIC include PRIVATE src)
    target_link_libraries(strix_ds41_cuda_k2 PUBLIC strix_cuda_trellis_experts strix_ds41_cuda_moe strix_ds41_trellis)
    list(APPEND strix_ds41_cuda_targets strix_ds41_cuda_k2)
    if(BUILD_TESTING)
        # K1 / K2 / mixed raw slots bitwise against the host emulation, float64 reference, DS41 site from a pack
        # (--bench: one DS41 layer per K form; timing only)
        add_executable(strix-cuda-ds41-k2-experts-tests tests/cuda/ds41_k2_experts_tests.cu)
        target_include_directories(strix-cuda-ds41-k2-experts-tests PRIVATE src)
        target_link_libraries(strix-cuda-ds41-k2-experts-tests PRIVATE strix_ds41_cuda_k2)
        add_test(NAME strix-cuda-ds41-k2-experts-tests COMMAND strix-cuda-ds41-k2-experts-tests)
        set_tests_properties(strix-cuda-ds41-k2-experts-tests PROPERTIES SKIP_RETURN_CODE 77)
        list(APPEND strix_ds41_cuda_targets strix-cuda-ds41-k2-experts-tests)
    endif()
    # v1 vs v2 decode kernels on real tensors (bitwise + interleaved timing)
    add_executable(strix-cuda-ds41-kern-bench tests/cuda/ds41_kern_bench.cu src/gguf_reader.cpp)
    target_link_libraries(strix-cuda-ds41-kern-bench PRIVATE strix_ds41_cuda_moe strix_ds41_cuda)
    set(strix_dsrtxk_bench_needs_parts_host ON)
    list(APPEND strix_ds41_cuda_targets strix-cuda-ds41-kern-bench)
    if(BUILD_TESTING)
        add_executable(strix-cuda-ds41-moe-tests tests/cuda/ds41_moe_tests.cu src/gguf_reader.cpp)
        target_link_libraries(strix-cuda-ds41-moe-tests PRIVATE strix_ds41_cuda_moe)
        add_test(NAME strix-cuda-ds41-moe-tests COMMAND strix-cuda-ds41-moe-tests)
        add_executable(strix-cuda-ds41-moe-grouped-tests tests/cuda/ds41_moe_grouped_tests.cu src/gguf_reader.cpp)
        target_link_libraries(strix-cuda-ds41-moe-grouped-tests PRIVATE strix_ds41_cuda_prefill)
        target_include_directories(strix-cuda-ds41-moe-grouped-tests PRIVATE src/cuda/models/ds41)
        add_test(NAME strix-cuda-ds41-moe-grouped-tests COMMAND strix-cuda-ds41-moe-grouped-tests)
        list(APPEND strix_ds41_cuda_targets strix-cuda-ds41-moe-grouped-tests)
        add_executable(strix-cuda-ds41-moe-bench tests/cuda/ds41_moe_bench.cu src/gguf_reader.cpp)
        target_link_libraries(strix-cuda-ds41-moe-bench PRIVATE strix_ds41_cuda_moe)
        list(APPEND strix_ds41_cuda_targets strix-cuda-ds41-moe-tests strix-cuda-ds41-moe-bench)
        # the prefill fast arm against the exact path on a real layer (needs the experts GGUF; --bench: ms per layer)
        add_executable(strix-cuda-ds41-moe-fast-tests tests/cuda/ds41_moe_fast_tests.cu src/gguf_reader.cpp)
        target_link_libraries(strix-cuda-ds41-moe-fast-tests PRIVATE strix_ds41_cuda_moe)
        list(APPEND strix_ds41_cuda_targets strix-cuda-ds41-moe-fast-tests)
    endif()
    add_library(strix_ds41_cuda_attn STATIC src/cuda/models/ds41/ds41_attention.cu src/cuda/models/ds41/ds41_attention_state.cu src/cuda/models/ds41/ds41_attention_export.cu
        src/cuda/models/ds41/ds41_fast_attention.cu src/cuda/models/ds41/ds41_fast_index.cu src/cuda/core/gather_device_segments.cu)
    target_link_libraries(strix_ds41_cuda_attn PUBLIC strix_ds41_cuda strix_ds41_attention strix_ds41_runtime)  # runtime: the decode state format
    list(APPEND strix_ds41_cuda_targets strix_ds41_cuda_attn)
    if(BUILD_TESTING)
        add_executable(lossless_trunk_codec_ulp_test tests/lossless_trunk_codec_ulp_test.cpp)
        target_link_libraries(lossless_trunk_codec_ulp_test PRIVATE strix_ds41_native_fp8)
        add_test(NAME lossless_trunk_codec_ulp_test COMMAND lossless_trunk_codec_ulp_test)
        set(STRIX_DS41_TEST_CHECKPOINT "" CACHE PATH "Optional native checkpoint for lossless row tests")
        if(STRIX_DS41_TEST_CHECKPOINT)
            add_test(NAME lossless_checkpoint_test COMMAND lossless_trunk_codec_ulp_test "${STRIX_DS41_TEST_CHECKPOINT}")
        endif()
        add_executable(cuda_shadow_probe_test tests/cuda/shadow_probe_test.cu)
        target_link_libraries(cuda_shadow_probe_test PRIVATE strix_ds41_cuda_moe)
        add_test(NAME cuda_shadow_probe_test COMMAND cuda_shadow_probe_test)
        list(APPEND strix_ds41_cuda_targets cuda_shadow_probe_test)
        add_executable(cuda_lossless_rows_test tests/cuda/lossless_rows_test.cu)
        target_link_libraries(cuda_lossless_rows_test PRIVATE strix_ds41_cuda_attn strix_ds41_native_fp8)
        add_test(NAME cuda_lossless_rows_test COMMAND cuda_lossless_rows_test)
        if(STRIX_DS41_TEST_CHECKPOINT)
            add_test(NAME cuda_lossless_checkpoint_test COMMAND cuda_lossless_rows_test "${STRIX_DS41_TEST_CHECKPOINT}")
        endif()
        list(APPEND strix_ds41_cuda_targets cuda_lossless_rows_test)
        add_executable(table_free_rope_ulp_test tests/cuda/table_free_rope_ulp_test.cu)
        target_link_libraries(table_free_rope_ulp_test PRIVATE strix_ds41_cuda_attn)
        add_test(NAME table_free_rope_ulp_test COMMAND table_free_rope_ulp_test)
        list(APPEND strix_ds41_cuda_targets table_free_rope_ulp_test)
        add_executable(strix-cuda-ds41-attention-tests tests/cuda/ds41_attention_tests.cu)
        target_link_libraries(strix-cuda-ds41-attention-tests PRIVATE strix_ds41_cuda_attn strix_ds41_layer strix_ds41_runtime)
        add_test(NAME strix-cuda-ds41-attention-tests COMMAND strix-cuda-ds41-attention-tests)
        list(APPEND strix_ds41_cuda_targets strix-cuda-ds41-attention-tests)
        # timing of the attention ops at prefill shapes (not a test)
        add_executable(strix-cuda-ds41-attention-prefill-bench tests/cuda/ds41_attention_prefill_bench.cu)
        target_link_libraries(strix-cuda-ds41-attention-prefill-bench PRIVATE strix_ds41_cuda_attn)
        list(APPEND strix_ds41_cuda_targets strix-cuda-ds41-attention-prefill-bench)
        # fast prefill attention against the exact kernels (error of o, fused A8 bitwise) and the times of both
        add_executable(strix-cuda-ds41-fast-attention-tests tests/cuda/ds41_fast_attention_tests.cu)
        target_link_libraries(strix-cuda-ds41-fast-attention-tests PRIVATE strix_ds41_cuda_attn)
        list(APPEND strix_ds41_cuda_targets strix-cuda-ds41-fast-attention-tests)
    endif()
    # prefill driver: the DevicePrefill plan on the CUDA kernels, tiered routed experts, Engram rows from the file
    add_library(strix_ds41_cuda_prefill STATIC src/cuda/models/ds41/ds41_prefill_driver.cu src/cuda/models/ds41/ds41_prefill_kernels.cu src/cuda/models/ds41/ds41_prefill_q8.cu
        src/cuda/models/ds41/ds41_dense_fast.cu src/cuda/models/ds41/ds41_expert_streamer.cu src/cuda/models/ds41/ds41_gpu_profile.cu src/ds41_file_reader.cpp)
    if(STRIX_CUDA_CORE)
        target_link_libraries(strix_ds41_cuda_prefill PRIVATE strix_cuda_core_kernels)
    else()
        target_sources(strix_ds41_cuda_prefill PRIVATE src/cuda/core/embed_splice.cu)
    endif()
    target_link_libraries(strix_ds41_cuda_prefill PUBLIC strix_ds41_cuda_attn strix_ds41_cuda_moe strix_ds41_cuda strix_ds41_prefill
        strix_ds41_runtime strix_ds41_layer strix_family_deepseek41 ${CMAKE_DL_LIBS})
    if(TARGET strix_tierstream)
        target_link_libraries(strix_ds41_cuda_prefill PUBLIC strix_tierstream)
    endif()
    add_executable(strix-cuda-ds41-prefill apps/cuda_ds41_prefill_main.cu)
    target_link_libraries(strix-cuda-ds41-prefill PRIVATE strix_ds41_cuda_prefill)
    list(APPEND strix_ds41_cuda_targets strix_ds41_cuda_prefill strix-cuda-ds41-prefill)
    add_executable(strix-cuda-ds41-decode apps/cuda_ds41_decode_main.cu)
    target_link_libraries(strix-cuda-ds41-decode PRIVATE strix_ds41_cuda_prefill strix_ds41_cuda_k2)
    list(APPEND strix_ds41_cuda_targets strix-cuda-ds41-decode)
    # pipeline FRONT on the CUDA decode step: the strix/ds41-pipeline-v1 messages (the portable part of the wire) and its
    # own client socket
    if(STRIX_CUDA_DS41_ONLY)
        add_library(strix_ds41_pipeline_messages STATIC src/ds41_pipeline_wire.cpp src/ds41_pipeline_multi.cpp src/deepseek41/dspark/ds41_pipeline_dspark.cpp)
        target_link_libraries(strix_ds41_pipeline_messages PUBLIC strix_family_deepseek41 strix_dist_stream)
        set(strix_ds41_pipeline_for_front strix_ds41_pipeline_messages)
    else()
        set(strix_ds41_pipeline_for_front strix_ds41_pipeline)
    endif()
    add_executable(strix-cuda-ds41-pipeline-front apps/cuda_ds41_pipeline_front_main.cu)
    target_link_libraries(strix-cuda-ds41-pipeline-front PRIVATE strix_ds41_cuda_prefill ${strix_ds41_pipeline_for_front})
    if(WIN32)
        target_link_libraries(strix-cuda-ds41-pipeline-front PRIVATE ws2_32 winmm avrt)
    endif()
    list(APPEND strix_ds41_cuda_targets strix-cuda-ds41-pipeline-front)
    # the prefill resident behind an HTTP/1.1 service (POST /v1/prefill, state handoff to a decode server's import route)
    add_executable(strix-cuda-ds41-prefill-service apps/cuda_ds41_prefill_service_main.cu src/serve/json.cpp)
    target_include_directories(strix-cuda-ds41-prefill-service PRIVATE src/serve)
    target_link_libraries(strix-cuda-ds41-prefill-service PRIVATE strix_ds41_cuda_prefill strix_core strix_ds41_rtx_profile strix_ds41_cuda_k2)
    if(WIN32)
        target_link_libraries(strix-cuda-ds41-prefill-service PRIVATE ws2_32 bcrypt)
    endif()
    list(APPEND strix_ds41_cuda_targets strix-cuda-ds41-prefill-service)
    # FRONT of several requests (strix/ds41-pipeline-multi-v1): sequence slots of one CudaPrefill, driven by a batch TAIL
    add_executable(strix-cuda-ds41-multi-front apps/cuda_ds41_multi_front_main.cu)
    target_link_libraries(strix-cuda-ds41-multi-front PRIVATE strix_ds41_cuda_prefill ${strix_ds41_pipeline_for_front})
    if(WIN32)
        target_link_libraries(strix-cuda-ds41-multi-front PRIVATE ws2_32 winmm avrt)
    endif()
    list(APPEND strix_ds41_cuda_targets strix-cuda-ds41-multi-front)
    if(BUILD_TESTING)
        # prefill-shape lane-dot kernels bitwise against the decode kernels and the host references (--bench: times)
        add_executable(strix-cuda-ds41-prefill-kernels-tests tests/cuda/ds41_prefill_kernels_tests.cu)
        target_link_libraries(strix-cuda-ds41-prefill-kernels-tests PRIVATE strix_ds41_cuda_prefill)
        add_test(NAME strix-cuda-ds41-prefill-kernels-tests COMMAND strix-cuda-ds41-prefill-kernels-tests)
        list(APPEND strix_ds41_cuda_targets strix-cuda-ds41-prefill-kernels-tests)
        # prefill-shape Q8_0 x A8 sites bitwise against the tiled kernel (--bench: times)
        add_executable(strix-cuda-ds41-prefill-q8-tests tests/cuda/ds41_prefill_q8_tests.cu)
        target_link_libraries(strix-cuda-ds41-prefill-q8-tests PRIVATE strix_ds41_cuda_prefill)
        add_test(NAME strix-cuda-ds41-prefill-q8-tests COMMAND strix-cuda-ds41-prefill-q8-tests)
        list(APPEND strix_ds41_cuda_targets strix-cuda-ds41-prefill-q8-tests)
        # sustained RAM -> device bandwidth of the expert transfer shapes (not a test)
        add_executable(strix-cuda-ds41-xfer-bench tests/cuda/ds41_xfer_bench.cu)
        target_link_libraries(strix-cuda-ds41-xfer-bench PRIVATE strix_ds41_cuda)
        list(APPEND strix_ds41_cuda_targets strix-cuda-ds41-xfer-bench)
        # fast (relaxed FP32) dense sites against the exact kernels: errors per site (--bench: times)
        add_executable(strix-cuda-ds41-dense-fast-tests tests/cuda/ds41_dense_fast_tests.cu)
        target_link_libraries(strix-cuda-ds41-dense-fast-tests PRIVATE strix_ds41_cuda_prefill)
        add_test(NAME strix-cuda-ds41-dense-fast-tests COMMAND strix-cuda-ds41-dense-fast-tests)
        list(APPEND strix_ds41_cuda_targets strix-cuda-ds41-dense-fast-tests)
    endif()
    # the Engram pages a prompt reads (to complete a partial model copy for that prompt)
    add_executable(strix-ds41-engram-pages apps/ds41_engram_pages_main.cpp)
    target_link_libraries(strix-ds41-engram-pages PRIVATE strix_ds41_layer strix_family_deepseek41)
    list(APPEND strix_ds41_cuda_targets strix-ds41-engram-pages)
    # parts-host: resident-expert routes, the seeded combine and the layer driver with expert servers
    add_library(strix_ds41_cuda_parts_host STATIC src/cuda/models/ds41/ds41_parts_host.cu src/cuda/models/ds41/ds41_parts_host_driver.cpp)
    target_link_libraries(strix_ds41_cuda_parts_host PUBLIC strix_ds41_cuda_moe strix_ds41_xrpc)
    if(strix_dsrtxk_bench_needs_parts_host)
        target_link_libraries(strix-cuda-ds41-kern-bench PRIVATE strix_ds41_cuda_parts_host)
    endif()
    list(APPEND strix_ds41_cuda_targets strix_ds41_cuda_parts_host)
    # residency from a hot-expert placement (static + dynamic slots) and the decode replay over recorded routes
    add_library(strix_ds41_cuda_hot_residency STATIC src/cuda/models/ds41/ds41_hot_residency.cpp src/cuda/models/ds41/ds41_hot_site.cu src/gguf_reader.cpp)
    target_link_libraries(strix_ds41_cuda_hot_residency PUBLIC strix_ds41_cuda_parts_host strix_ds41_hot_placement CUDA::cuda_driver)
    list(APPEND strix_ds41_cuda_targets strix_ds41_cuda_hot_residency)
    add_executable(strix-cuda-ds41-parts-host-check apps/cuda_ds41_parts_host_check.cpp)
    target_link_libraries(strix-cuda-ds41-parts-host-check PRIVATE strix_ds41_cuda_hot_residency strix_ds41_cuda)
    list(APPEND strix_ds41_cuda_targets strix-cuda-ds41-parts-host-check)
    # decode with dense + hot experts: CudaPrefill::step with the parts-host at every MoE site
    add_executable(strix-cuda-ds41-hot-decode apps/cuda_ds41_hot_decode.cu)
    target_link_libraries(strix-cuda-ds41-hot-decode PRIVATE strix_ds41_cuda_hot_residency strix_ds41_cuda_prefill strix_ds41_cuda_k2)
    list(APPEND strix_ds41_cuda_targets strix-cuda-ds41-hot-decode)
    # independent replica with streamed routed experts (design notes) on tierstream's device-gated decode mode
    # (device arena + pinned host tier + lookahead): needs a CUDA build of tierstream (STRIX_TIERSTREAM_DIR)
    if(TARGET strix_tierstream)
        target_link_libraries(strix_tierstream INTERFACE CUDA::cudart CUDA::cuda_driver)
        strix_check_tierstream()
        if(BUILD_TESTING AND EXISTS "${STRIX_TIERSTREAM_DIR}/include/tierstream/subset_lease.hpp")
            add_executable(strix-ready-subsets-tests tests/ready_subsets_tests.cpp)
            target_include_directories(strix-ready-subsets-tests PRIVATE include)
            target_compile_features(strix-ready-subsets-tests PRIVATE cxx_std_20)
            target_link_libraries(strix-ready-subsets-tests PRIVATE strix_tierstream)
            add_test(NAME strix-ready-subsets-tests COMMAND strix-ready-subsets-tests)
            set_tests_properties(strix-ready-subsets-tests PROPERTIES TIMEOUT 15)
        endif()
        add_library(strix_ds41_cuda_tier STATIC src/cuda/models/ds41/ds41_tier_site.cu src/bp_codec.cpp)
        target_link_libraries(strix_ds41_cuda_tier PRIVATE strix_runtime_tier)
        option(STRIX_TS_PROMPT_LANDINGS "Linked TierStream exports ts_dg_prefetch_landings" OFF)
        if(STRIX_TS_PROMPT_LANDINGS)
            target_compile_definitions(strix_ds41_cuda_tier PRIVATE STRIX_TS_PROMPT_LANDINGS=1)
        endif()
        target_compile_options(strix_ds41_cuda_tier PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr>)
        if(STRIX_CUDA_CORE)
            target_link_libraries(strix_ds41_cuda_tier PRIVATE strix_cuda_rot_lut325)
        else()
            target_sources(strix_ds41_cuda_tier PRIVATE src/cuda/core/rot_lut325_cuda.cu src/cuda/core/rot_lut275_cuda.cu)
            target_include_directories(strix_ds41_cuda_tier PRIVATE src)
        endif()
        target_link_libraries(strix_ds41_cuda_tier PUBLIC strix_ds41_cuda_hot_residency strix_tierstream strix-weight PRIVATE strix_cuda_mxfp4 strix_serve_json)
        list(APPEND strix_ds41_cuda_targets strix_ds41_cuda_tier)
        add_executable(strix-cuda-ds41-replica apps/cuda_ds41_replica.cu)
        target_link_libraries(strix-cuda-ds41-replica PRIVATE strix_runtime_tier)
        target_link_libraries(strix-cuda-ds41-replica PRIVATE strix_prefix_ring)
        target_include_directories(strix-cuda-ds41-replica PRIVATE src)
        if(STRIX_CUDA_DS41_ONLY)
            target_sources(strix-cuda-ds41-replica PRIVATE src/serve/bpe_tokenizer.cpp src/serve/thinking_loop_guard.cpp)
            target_link_libraries(strix-cuda-ds41-replica PRIVATE strix_serve_json)
        else()
            target_link_libraries(strix-cuda-ds41-replica PRIVATE strix_serve)
        endif()
        target_link_libraries(strix-cuda-ds41-replica PRIVATE strix_session strix_ds41_cuda_tier strix_ds41_cuda_prefill strix_ds41_cuda_dspark
                              strix_ds41_cuda_k2 strix_ds41_rtx_profile strix_spec)
        target_compile_definitions(strix-cuda-ds41-replica PRIVATE STRIX_TIERSTREAM_SHA256="${strix_tierstream_sha256}")
        list(APPEND strix_ds41_cuda_targets strix-cuda-ds41-replica)
        if(BUILD_TESTING)
            add_executable(strix-cuda-ds41-pair-tests tests/cuda/ds41_pair_tests.cpp)
            target_link_libraries(strix-cuda-ds41-pair-tests PRIVATE strix_ds41_cuda_tier strix_ds41_cuda_prefill)
            target_compile_features(strix-cuda-ds41-pair-tests PRIVATE cxx_std_20)
            if(strix_tierstream_slot_ready)
                add_executable(strix-cuda-ds41-tier-site-tests tests/cuda/ds41_tier_site_tests.cu)
                target_link_libraries(strix-cuda-ds41-tier-site-tests PRIVATE strix_ds41_cuda_tier strix_ds41_cuda_prefill)
                target_include_directories(strix-cuda-ds41-tier-site-tests PRIVATE src/cuda/models/ds41)
                list(APPEND strix_ds41_cuda_targets strix-cuda-ds41-tier-site-tests)
                add_test(NAME strix-cuda-ds41-tier-site-tests COMMAND strix-cuda-ds41-tier-site-tests)
                add_test(NAME strix-cuda-ds41-native-tier-tests COMMAND strix-cuda-ds41-tier-site-tests --native)
                set_tests_properties(strix-cuda-ds41-native-tier-tests PROPERTIES LABELS "gpu;ds41" TIMEOUT 180)
                set_tests_properties(strix-cuda-ds41-tier-site-tests PROPERTIES LABELS "gpu;ds41;exactness" TIMEOUT 180)
            endif()
            add_executable(strix-cuda-ds41-rtx-schedule-tests tests/ds41_rtx_schedule_tests.cpp)
            target_include_directories(strix-cuda-ds41-rtx-schedule-tests PRIVATE include)
            target_compile_features(strix-cuda-ds41-rtx-schedule-tests PRIVATE cxx_std_20)
            target_link_libraries(strix-cuda-ds41-rtx-schedule-tests PRIVATE strix_tierstream)
            add_test(NAME strix-cuda-ds41-rtx-schedule-tests COMMAND strix-cuda-ds41-rtx-schedule-tests)
            set_tests_properties(strix-cuda-ds41-rtx-schedule-tests PROPERTIES LABELS "cpu;schedule")
            add_executable(strix-cuda-ds41-serve-tests tests/ds41_replica_serve_tests.cpp)
            target_include_directories(strix-cuda-ds41-serve-tests PRIVATE include)
            target_compile_features(strix-cuda-ds41-serve-tests PRIVATE cxx_std_20)
            add_test(NAME strix-cuda-ds41-serve-tests COMMAND strix-cuda-ds41-serve-tests)
            set_tests_properties(strix-cuda-ds41-serve-tests PROPERTIES LABELS "cpu;serve")
            add_executable(strix-cuda-ds41-census-tests tests/ds41_replica_census_tests.cpp)
            target_include_directories(strix-cuda-ds41-census-tests PRIVATE include)
            target_compile_features(strix-cuda-ds41-census-tests PRIVATE cxx_std_20)
            add_test(NAME strix-cuda-ds41-census-tests COMMAND strix-cuda-ds41-census-tests)
            set_tests_properties(strix-cuda-ds41-census-tests PROPERTIES LABELS "cpu;census")
            add_executable(strix-ds41-rtx-drafter-select-tests tests/ds41_rtx_drafter_select_tests.cpp)
            target_include_directories(strix-ds41-rtx-drafter-select-tests PRIVATE include)
            target_compile_features(strix-ds41-rtx-drafter-select-tests PRIVATE cxx_std_20)
            add_test(NAME strix-ds41-rtx-drafter-select-tests COMMAND strix-ds41-rtx-drafter-select-tests)
            set_tests_properties(strix-ds41-rtx-drafter-select-tests PROPERTIES LABELS "cpu;drafter")
            strix_find_python_interpreter(REQUIRED)
            add_custom_target(strix-cuda-ds41-config-tests DEPENDS strix-cuda-ds41-replica)
            add_test(NAME strix-cuda-ds41-config-tests
                COMMAND ${Python3_EXECUTABLE} -B ${CMAKE_SOURCE_DIR}/tests/cuda_ds41_config_test.py
                    $<TARGET_FILE:strix-cuda-ds41-replica>)
            # The inspection matrix launches the executable for each switch and
            # each launch resolves the device declaration on this host.
            set_tests_properties(strix-cuda-ds41-config-tests PROPERTIES LABELS "config" TIMEOUT 300)
        endif()

    endif()
    # DSpark drafter on CUDA (design notes): the host reference library (built here in the CUDA-only tree) and
    # the device drafter, bitwise against the host reference on the real weights
    if(STRIX_CUDA_DS41_ONLY)
        add_library(strix_ds41_dspark STATIC src/deepseek41/dspark/ds41_dspark.cpp src/deepseek41/dspark/ds41_dspark_files.cpp src/deepseek41/dspark/ds41_dspark_driver.cpp src/deepseek41/dspark/ds41_dspark_vocab.cpp)
        target_link_libraries(strix_ds41_dspark PUBLIC strix_ds41_formats strix_core strix_weight_archive strix_spec Threads::Threads)
        list(APPEND strix_ds41_cuda_targets strix_ds41_dspark)
        # the window controller's survival table + token identity under any table (CPU only)
        add_executable(strix-ds41-dspark-table-tests tests/ds41_dspark_table_tests.cpp)
        target_link_libraries(strix-ds41-dspark-table-tests PRIVATE strix_ds41_dspark)
        add_test(NAME strix-ds41-dspark-table-tests COMMAND strix-ds41-dspark-table-tests)
        list(APPEND strix_ds41_cuda_targets strix-ds41-dspark-table-tests)
    endif()
    add_library(strix_ds41_cuda_dspark STATIC src/cuda/models/ds41/ds41_dspark.cu)
    target_link_libraries(strix_ds41_cuda_dspark PUBLIC strix_ds41_cuda_moe strix_ds41_cuda strix_ds41_dspark)
    list(APPEND strix_ds41_cuda_targets strix_ds41_cuda_dspark)
    add_executable(strix-cuda-ds41-dspark-tests tests/cuda/ds41_dspark_tests.cu)
    target_link_libraries(strix-cuda-ds41-dspark-tests PRIVATE strix_ds41_cuda_dspark)
    list(APPEND strix_ds41_cuda_targets strix-cuda-ds41-dspark-tests)
    add_executable(strix-cuda-ds41-hot-replay apps/cuda_ds41_hot_replay.cu)
    target_link_libraries(strix-cuda-ds41-hot-replay PRIVATE strix_ds41_cuda_hot_residency strix_ds41_cuda)
    list(APPEND strix_ds41_cuda_targets strix-cuda-ds41-hot-replay)
    if(BUILD_TESTING)
        add_executable(strix-cuda-ds41-parts-host-tests tests/cuda/ds41_parts_host_tests.cu)
        target_link_libraries(strix-cuda-ds41-parts-host-tests PRIVATE strix_ds41_cuda_parts_host)
        add_test(NAME strix-cuda-ds41-parts-host-tests COMMAND strix-cuda-ds41-parts-host-tests)
        list(APPEND strix_ds41_cuda_targets strix-cuda-ds41-parts-host-tests)
    endif()
    # Strict arithmetic: no contraction into FMA, IEEE division and square root, denormals kept.
    if(STRIX_ENABLE_CUDA_TRELLIS)
        add_library(strix_cuda_trellis STATIC ${STRIX_CUDA_CORE_TRELLIS_SOURCES})
        target_link_libraries(strix_cuda_trellis PUBLIC strix_ds41_cuda)
        list(APPEND strix_ds41_cuda_targets strix_cuda_trellis)
        # the decode step's trellis shared expert (CudaPrefillOptions::trellis_shexp)
        target_link_libraries(strix_ds41_cuda_prefill PUBLIC strix_cuda_trellis)
        target_compile_definitions(strix_ds41_cuda_prefill PRIVATE STRIX_DS41_CUDA_TRELLIS=1)
        if(BUILD_TESTING)
            add_executable(strix-cuda-trellis-tests tests/cuda/trellis_tests.cu)
            target_link_libraries(strix-cuda-trellis-tests PRIVATE strix_cuda_trellis)
            list(APPEND strix_ds41_cuda_targets strix-cuda-trellis-tests)
            # the decode step's trellis shared expert vs the pair's per-row outputs (a dump from the AMD node)
            add_executable(strix-cuda-trellis-shexp-dump-check tests/cuda/trellis_shexp_dump_check.cu)
            target_link_libraries(strix-cuda-trellis-shexp-dump-check PRIVATE strix_cuda_trellis)
            list(APPEND strix_ds41_cuda_targets strix-cuda-trellis-shexp-dump-check)
            add_test(NAME strix-cuda-trellis-contract-tests COMMAND strix-cuda-trellis-tests --contract-only)
            # Native runs require explicit external fixtures; do not silently
            # pass/skip a missing oracle or select a shared GPU during configure.
        endif()
    endif()
    foreach(target ${strix_ds41_cuda_targets})
        set_target_properties(${target} PROPERTIES CUDA_STANDARD 20 CUDA_STANDARD_REQUIRED ON CXX_STANDARD 20)
        if(MSVC)
            # MSVC host compiler: /fp:precise (no contraction, see STRIX_CUDA_DS41_ONLY) in both the .cu host
            # passes and the plain C++ sources; the device flags are the same as on Linux.
            target_compile_options(${target} PRIVATE
                $<$<COMPILE_LANGUAGE:CUDA>:--fmad=false -prec-div=true -prec-sqrt=true -ftz=false
                    -Xcompiler=/fp:precise,/Zc:__cplusplus,/Zc:preprocessor,/permissive-,/utf-8,/bigobj,/EHsc>
                $<$<COMPILE_LANGUAGE:CXX>:/fp:precise>)
        else()
            target_compile_options(${target} PRIVATE
                $<$<COMPILE_LANGUAGE:CUDA>:--fmad=false -prec-div=true -prec-sqrt=true -ftz=false -Xcompiler=-ffp-contract=off,-Wall,-Wextra>
                $<$<COMPILE_LANGUAGE:CXX>:-ffp-contract=off -Wall -Wextra>)
        endif()
    endforeach()
endif()
endif()  # STRIX_FAMILY_DEEPSEEK41

# minimax-m3 bring-up: MSA and fused post-exchange host references, their gfx1151 kernels, and the layer gates.
if(STRIX_FAMILY_MINIMAX)
    # Defaults-on resolver (host only): the default-ON items, STRIX_MM_BASELINE=1 master switch, --print-effective-config.
    option(STRIX_MINIMAX_GU4_SCALAR "MiniMax gu4 MoE expert addressing (exact, 6a8d4ab6); OFF = the former reader" ON)
    if(STRIX_MINIMAX_GU4_SCALAR)
        set(strix_minimax_gu4 1)
    else()
        set(strix_minimax_gu4 0)
    endif()
    add_library(strix_minimax_defaults STATIC src/minimax/engine/mm_defaults.cpp)
    target_include_directories(strix_minimax_defaults PUBLIC src include)
    target_compile_features(strix_minimax_defaults PUBLIC cxx_std_20)
    target_compile_definitions(strix_minimax_defaults PRIVATE STRIX_MM_GU4_SCALAR=${strix_minimax_gu4})
    strix_target_warnings(strix_minimax_defaults)
    if(BUILD_TESTING)
        add_executable(strix-minimax-index-layout-tests tests/minimax_index_layout_tests.cpp)
        target_include_directories(strix-minimax-index-layout-tests PRIVATE src include)
        target_compile_features(strix-minimax-index-layout-tests PRIVATE cxx_std_20)
        strix_target_warnings(strix-minimax-index-layout-tests)
        add_test(NAME strix-minimax-index-layout-tests COMMAND strix-minimax-index-layout-tests)
        add_executable(strix-minimax-auto-tests tests/minimax_auto_tests.cpp src/serve/json.cpp)
        target_include_directories(strix-minimax-auto-tests PRIVATE src include)
        target_compile_features(strix-minimax-auto-tests PRIVATE cxx_std_20)
        strix_target_warnings(strix-minimax-auto-tests)
        add_test(NAME strix-minimax-auto-tests COMMAND strix-minimax-auto-tests)
        # DSpark pair levers (host): output-split drafter plan + bitwise block replica, Markov device-gate admission.
        add_executable(strix-minimax-dspark-tp2-tests tests/minimax_dspark_tp2_tests.cpp)
        target_include_directories(strix-minimax-dspark-tp2-tests PRIVATE src include)
        target_compile_features(strix-minimax-dspark-tp2-tests PRIVATE cxx_std_20)
        strix_target_warnings(strix-minimax-dspark-tp2-tests)
        if(NOT MSVC)
            target_compile_options(strix-minimax-dspark-tp2-tests PRIVATE -ffp-contract=off -fno-fast-math)
        endif()
        add_test(NAME strix-minimax-dspark-tp2-tests COMMAND strix-minimax-dspark-tp2-tests)
        # Chunk-invariant order contract: host reference of the bound K chain across chunk sizes and tails.
        add_executable(strix-chunk-order-contract-tests tests/chunk_order_contract_tests.cpp)
        target_include_directories(strix-chunk-order-contract-tests PRIVATE src include)
        target_compile_features(strix-chunk-order-contract-tests PRIVATE cxx_std_20)
        strix_target_warnings(strix-chunk-order-contract-tests)
        add_test(NAME strix-chunk-order-contract-tests COMMAND strix-chunk-order-contract-tests)
        # Pure host policy census; source receipts reject unaudited selectors.
        add_executable(strix-minimax-route-identity-tests tests/minimax_route_identity_tests.cpp)
        target_link_libraries(strix-minimax-route-identity-tests PRIVATE strix_minimax_defaults)
        target_compile_definitions(strix-minimax-route-identity-tests PRIVATE STRIX_ROUTE_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}")
        strix_target_warnings(strix-minimax-route-identity-tests)
        if(NOT MSVC)
            target_compile_options(strix-minimax-route-identity-tests PRIVATE -Wsign-conversion)
        endif()
        add_test(NAME strix-minimax-route-identity-tests COMMAND strix-minimax-route-identity-tests)
        add_test(NAME strix-minimax-route-source-audit COMMAND strix-minimax-route-identity-tests --audit-sources)
        set_tests_properties(strix-minimax-route-source-audit PROPERTIES LABELS "cpu;profile" TIMEOUT 60)
        strix_find_python_interpreter(QUIET)
        if(Python3_Interpreter_FOUND)
            add_test(NAME strix-minimax-route-source-audit-negative
                COMMAND "${Python3_EXECUTABLE}" -B "${CMAKE_CURRENT_SOURCE_DIR}/tests/minimax_route_source_audit_tests.py"
                    "$<TARGET_FILE:strix-minimax-route-identity-tests>")
            set_tests_properties(strix-minimax-route-source-audit-negative PROPERTIES LABELS "cpu;profile" TIMEOUT 120)
            if(WIN32)
                # The negative census materializes multiple independent source trees.
                set_property(TEST strix-minimax-route-source-audit-negative PROPERTY TIMEOUT 900)
            endif()
        endif()
        # Separate queue object: test clock/work counters never enter production or DeepSeek.
        add_executable(strix-minimax-lead-tests tests/minimax_lead_tests.cpp src/serve/engine.cpp src/serve/json.cpp
            src/minimax/dspark/minimax_dspark_host.cpp)
        target_compile_definitions(strix-minimax-lead-tests PRIVATE STRIX_SERVE_QUEUE_TEST=1)
        if(MSVC)
            # Host-only spelling of the same rounding operation; no device TU.
            target_compile_definitions(strix-minimax-lead-tests PRIVATE __builtin_rintf=rintf)
        endif()
        target_link_libraries(strix-minimax-lead-tests PRIVATE strix_serve strix_lookup strix_session_owner)
        target_include_directories(strix-minimax-lead-tests PRIVATE src include)
        target_compile_features(strix-minimax-lead-tests PRIVATE cxx_std_20)
        strix_target_warnings(strix-minimax-lead-tests)
        add_test(NAME strix-minimax-lead-tests COMMAND strix-minimax-lead-tests)
        add_executable(strix-minimax-sched-tests tests/minimax_sched_tests.cpp)
        target_link_libraries(strix-minimax-sched-tests PRIVATE strix_serve)
        target_include_directories(strix-minimax-sched-tests PRIVATE src include)
        strix_target_warnings(strix-minimax-sched-tests)
        add_test(NAME strix-minimax-sched-tests COMMAND strix-minimax-sched-tests)
        add_executable(strix-minimax-defaults-tests tests/minimax_defaults_tests.cpp)
        target_link_libraries(strix-minimax-defaults-tests PRIVATE strix_minimax_defaults)
        strix_target_warnings(strix-minimax-defaults-tests)
        add_test(NAME strix-minimax-defaults-tests COMMAND strix-minimax-defaults-tests
            ${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures/minimax_production_receipt.txt)
        add_executable(strix-minimax-sp4-attn-tests tests/minimax_sp4_attn_tests.cpp)
        target_link_libraries(strix-minimax-sp4-attn-tests PRIVATE strix_minimax_defaults strix-weight)
        strix_target_warnings(strix-minimax-sp4-attn-tests)
        add_test(NAME strix-minimax-sp4-attn-tests COMMAND strix-minimax-sp4-attn-tests)
    endif()
    add_library(strix_minimax_model_description STATIC src/minimax/model_description.cpp src/minimax/model_graph.cpp)
    target_include_directories(strix_minimax_model_description PUBLIC include)
    target_link_libraries(strix_minimax_model_description PUBLIC strix_model_description strix_serve_json strix_model_graph strix_minimax_defaults)
    target_compile_features(strix_minimax_model_description PUBLIC cxx_std_20)
    strix_target_warnings(strix_minimax_model_description)
    if(BUILD_TESTING)
        add_executable(strix-minimax-model-description-tests tests/minimax_model_description_tests.cpp)
        target_link_libraries(strix-minimax-model-description-tests PRIVATE strix_minimax_model_description strix_minimax_assets)
        strix_target_warnings(strix-minimax-model-description-tests)
        add_test(NAME strix-minimax-model-description-tests COMMAND strix-minimax-model-description-tests
            ${CMAKE_CURRENT_SOURCE_DIR}/models/minimax-m3.1-flash.toml)
        add_executable(strix-minimax-model-graph-tests tests/minimax_model_graph_tests.cpp)
        target_link_libraries(strix-minimax-model-graph-tests PRIVATE strix_minimax_model_description)
        strix_target_warnings(strix-minimax-model-graph-tests)
        add_test(NAME strix-minimax-model-graph-tests COMMAND strix-minimax-model-graph-tests
            ${CMAKE_CURRENT_SOURCE_DIR}/models/minimax-m3.1-flash.toml)
    endif()
    add_library(strix_minimax_assets STATIC src/minimax/model_assets.cpp)
    target_include_directories(strix_minimax_assets PUBLIC include PRIVATE src)
    target_link_libraries(strix_minimax_assets PUBLIC strix_serve_json strix_minimax_model_description)
    target_compile_features(strix_minimax_assets PUBLIC cxx_std_20)
    strix_target_warnings(strix_minimax_assets)

    add_library(strix_minimax_session STATIC src/minimax/session/session_cache.cpp)
    target_include_directories(strix_minimax_session PUBLIC include)
    target_link_libraries(strix_minimax_session PUBLIC strix_core strix_minimax_assets strix_session)
    target_compile_features(strix_minimax_session PUBLIC cxx_std_20)
    strix_target_warnings(strix_minimax_session)
    if(BUILD_TESTING)
        add_executable(strix-minimax-session-tests tests/minimax_session_cache_tests.cpp)
        target_link_libraries(strix-minimax-session-tests PRIVATE strix_minimax_session Threads::Threads)
        if(NOT WIN32)
            # Exercise the production pack reader with tiny host-only fixtures.
            target_sources(strix-minimax-session-tests PRIVATE src/minimax/engine/mm_pack.cpp)
            target_include_directories(strix-minimax-session-tests PRIVATE src)
        endif()
        strix_target_warnings(strix-minimax-session-tests)
        add_test(NAME strix-minimax-session-tests COMMAND strix-minimax-session-tests)
        add_executable(strix-minimax-session-api-tests tests/minimax_session_api_tests.cpp)
        target_link_libraries(strix-minimax-session-api-tests PRIVATE strix_serve Threads::Threads)
        target_include_directories(strix-minimax-session-api-tests PRIVATE src)
        strix_target_warnings(strix-minimax-session-api-tests)
        add_test(NAME strix-minimax-session-api-tests COMMAND strix-minimax-session-api-tests)
        strix_find_python_interpreter(QUIET)
        if(Python3_Interpreter_FOUND)
            add_test(NAME minimax-session-gate-helpers COMMAND ${Python3_EXECUTABLE} -B ${CMAKE_CURRENT_SOURCE_DIR}/tests/minimax_session_cache_gate_tests.py)
            set_tests_properties(minimax-session-gate-helpers PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 30)
            add_test(NAME minimax-session-phasing COMMAND ${Python3_EXECUTABLE} -B ${CMAKE_CURRENT_SOURCE_DIR}/tests/minimax_session_phasing_tests.py)
            add_test(NAME minimax-session-default-observer COMMAND ${Python3_EXECUTABLE} -B ${CMAKE_CURRENT_SOURCE_DIR}/tests/minimax_session_default_probe_tests.py)
            add_test(NAME minimax-serve-gate-audit COMMAND ${Python3_EXECUTABLE} -B ${CMAKE_CURRENT_SOURCE_DIR}/tests/minimax_serve_gate_audit.py)
            # The prefix-reuse exactness gate itself needs the running pair; only its comparison logic is checked here.
            add_test(NAME minimax-prefix-cache-gate-selftest COMMAND ${Python3_EXECUTABLE} -B ${CMAKE_CURRENT_SOURCE_DIR}/tests/minimax_prefix_cache_gpu_gate.py self-test)
        endif()
    endif()
    # MiniMax tokenizer (tokenizer.json BPE: o200k-style split, NFC, byte level) and chat template, host only.
    add_library(strix_minimax_serve STATIC src/minimax/serve/minimax_tokenizer.cpp src/minimax/serve/minimax_chat.cpp
        src/minimax/serve/minimax_observe.cpp src/minimax/serve/minimax_api.cpp)
    target_include_directories(strix_minimax_serve PUBLIC src include)
    target_compile_features(strix_minimax_serve PUBLIC cxx_std_20)
    target_link_libraries(strix_minimax_serve PUBLIC strix_serve strix_lookup)
    strix_target_warnings(strix_minimax_serve)

    add_library(strix_minimax_session_service STATIC
        src/minimax/serve/session_service.cpp src/minimax/serve/serve_runtime.cpp)
    target_link_libraries(strix_minimax_session_service PUBLIC strix_minimax_serve
        strix_minimax_model_description strix_minimax_defaults strix_engine_deploy strix_session_runtime)
    target_include_directories(strix_minimax_session_service PUBLIC src include)
    target_compile_features(strix_minimax_session_service PUBLIC cxx_std_20)
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/minimax/serve/session_engine.cpp")
        target_sources(strix_minimax_session_service PRIVATE src/minimax/serve/session_engine.cpp)
        if(TARGET strix-minimax-lead-tests)
            target_sources(strix-minimax-lead-tests PRIVATE src/minimax/serve/session_engine.cpp)
        endif()
    else()
        message(STATUS "MiniMax shared owner source absent: native integration pending")
    endif()
    if(MSVC)
        target_compile_definitions(strix_minimax_session_service PUBLIC __builtin_rintf=rintf)
        target_compile_definitions(strix_minimax_session_service PRIVATE _CRT_SECURE_NO_WARNINGS)
    endif()
    strix_target_warnings(strix_minimax_session_service)
    if(BUILD_TESTING)
        add_subdirectory(tests/minimax_service)
    endif()
    if(BUILD_TESTING)
        add_executable(strix-minimax-tool-choice-none-tests tests/serve_tool_choice_none_tests.cpp)
        target_compile_definitions(strix-minimax-tool-choice-none-tests PRIVATE STRIX_TOOLNONE_MINIMAX)
        target_link_libraries(strix-minimax-tool-choice-none-tests PRIVATE strix_minimax_serve)
        strix_target_warnings(strix-minimax-tool-choice-none-tests)
        add_test(NAME strix-minimax-tool-choice-none-tests COMMAND strix-minimax-tool-choice-none-tests)
        add_executable(strix-minimax-tokenizer-tests tests/minimax_tokenizer_tests.cpp)
        target_compile_definitions(strix-minimax-tokenizer-tests PRIVATE
            STRIX_MINIMAX_MEMO_FIXTURE="${CMAKE_CURRENT_SOURCE_DIR}/tests/minimax_tokenizer_memo.json")
        target_link_libraries(strix-minimax-tokenizer-tests PRIVATE strix_minimax_serve)
        strix_target_warnings(strix-minimax-tokenizer-tests)
        set(STRIX_MINIMAX_TOKENIZER_JSON "" CACHE FILEPATH "MiniMax tokenizer.json (optional; enables encode/decode checks)")
        add_test(NAME strix-minimax-tokenizer-tests COMMAND strix-minimax-tokenizer-tests
            ${CMAKE_CURRENT_SOURCE_DIR}/src/minimax/serve/fixtures/minimax_tokenizer_fixtures.json ${STRIX_MINIMAX_TOKENIZER_JSON})
        # serve HTTP API and observability (request ids, status ring, metrics text, armed histograms), host only
        add_executable(strix-minimax-observe-tests tests/minimax_observe_tests.cpp)
        target_link_libraries(strix-minimax-observe-tests PRIVATE strix_minimax_serve)
        strix_target_warnings(strix-minimax-observe-tests)
        add_test(NAME strix-minimax-observe-tests COMMAND strix-minimax-observe-tests)
        add_executable(strix-minimax-api-tests tests/minimax_api_tests.cpp)
        target_link_libraries(strix-minimax-api-tests PRIVATE strix_minimax_serve)
        strix_target_warnings(strix-minimax-api-tests)
        add_test(NAME strix-minimax-api-tests COMMAND strix-minimax-api-tests)
        # Pinned key order and reply bytes: a host with a readable power source (cpufreq on some CI runners) would
        # append the shared power receipt to every reply's timings.
        set_tests_properties(strix-minimax-api-tests PROPERTIES ENVIRONMENT "STRIX_POWER_SAMPLER=0")
        strix_find_python_interpreter(QUIET)
        if(Python3_Interpreter_FOUND)
            add_test(NAME strix-minimax-serve-check-tests
                COMMAND ${Python3_EXECUTABLE} -B ${CMAKE_CURRENT_SOURCE_DIR}/tools/minimax/serve_observe_check_test.py)
        endif()
    endif()
    add_library(strix_minimax_msa STATIC src/minimax_msa.cpp src/minimax_moe.cpp)
    target_include_directories(strix_minimax_msa PUBLIC include)
    target_compile_features(strix_minimax_msa PUBLIC cxx_std_20)
    strix_target_warnings(strix_minimax_msa)
    if(NOT MSVC)
        target_compile_options(strix_minimax_msa PRIVATE -ffp-contract=off)
    endif()
    if(BUILD_TESTING)
        add_executable(strix-minimax-msa-tests tests/minimax_msa_tests.cpp)
        target_link_libraries(strix-minimax-msa-tests PRIVATE strix_minimax_msa)
        strix_target_warnings(strix-minimax-msa-tests)
        if(NOT MSVC)
            target_compile_options(strix-minimax-msa-tests PRIVATE -ffp-contract=off)
        endif()
        add_test(NAME strix-minimax-msa-tests COMMAND strix-minimax-msa-tests)
        add_executable(strix-minimax-inblock-layout-tests tests/minimax_inblock_layout_tests.cpp)
        target_compile_features(strix-minimax-inblock-layout-tests PRIVATE cxx_std_20)
        strix_target_warnings(strix-minimax-inblock-layout-tests)
        add_test(NAME strix-minimax-inblock-layout-tests COMMAND strix-minimax-inblock-layout-tests)
    endif()
    if(STRIX_ENABLE_HIP_RUNTIME)
        add_library(strix_minimax_msa_hip STATIC src/hip_minimax_msa.hip src/hip_minimax_moe.hip)
        target_link_libraries(strix_minimax_msa_hip PUBLIC strix_minimax_msa "${STRIX_HIP_RUNTIME_LIBRARY}")
        target_include_directories(strix_minimax_msa_hip PUBLIC include "${STRIX_HIP_INCLUDE_DIR}")
        set(strix_minimax_msa_hip_targets strix_minimax_msa_hip)
        # Optimized decode MoE / dense EXL3 kernels (src/minimax/moe/, minimax/moe-opt 92e664f8):
        # self-contained, no library link.
        add_library(strix_minimax_moe_opt_hip STATIC src/minimax/moe/mmx_moe.hip src/minimax/moe/mmx_prefill.hip
            src/minimax/rtxpf/fp32_identity.hip)
        # FP32 prefill identity: no contraction, the RTX PRO build must produce the same bits.
        set_source_files_properties(src/minimax/rtxpf/fp32_identity.hip PROPERTIES COMPILE_OPTIONS "-ffp-contract=off")
        target_link_libraries(strix_minimax_moe_opt_hip PUBLIC strix_minimax_msa "${STRIX_HIP_RUNTIME_LIBRARY}")
        target_include_directories(strix_minimax_moe_opt_hip PUBLIC src include "${STRIX_HIP_INCLUDE_DIR}")
        target_compile_definitions(strix_minimax_moe_opt_hip PRIVATE STRIX_MM_GU4_SCALAR=${strix_minimax_gu4})
        list(APPEND strix_minimax_msa_hip_targets strix_minimax_moe_opt_hip)
        # The one strix-trellis tree of the MiniMax build: include/strix_trellis.h + build-qualification-v03/libstrix_trellis.a.
        set(STRIX_MINIMAX_TRELLIS_DIR ""
            CACHE PATH "strix-trellis 0.3 tree: include/strix_trellis.h and build-qualification-v03/libstrix_trellis.a")
        set(strix_minimax_trellis_lib "${STRIX_MINIMAX_TRELLIS_DIR}/build-qualification-v03/libstrix_trellis.a")
        # FAST_I4 (STRIX_MMX_MODEL_FORMAT=fast_i4, opt-in, lossy): the grouped IU4 kernel and convert_exl3_iu4 of the one
        # shared tiled core (src/core, archive strix_tiled_core; GLM and DS41 use the same copy).
        target_link_libraries(strix_minimax_moe_opt_hip PUBLIC strix_tiled_core)
        set_property(SOURCE src/minimax/moe/mmx_prefill.hip APPEND PROPERTY COMPILE_DEFINITIONS STRIX_MMX_IU4_LIB=1)
        if(BUILD_TESTING)
            add_executable(strix-hip-minimax-msa-tests tests/hip_minimax_msa_tests.hip)
            target_link_libraries(strix-hip-minimax-msa-tests PRIVATE strix_minimax_msa_hip)
            add_test(NAME strix-hip-minimax-msa-tests COMMAND strix-hip-minimax-msa-tests)
            list(APPEND strix_minimax_msa_hip_targets strix-hip-minimax-msa-tests)
            add_executable(strix-hip-minimax-moe-tests tests/hip_minimax_moe_tests.hip)
            target_link_libraries(strix-hip-minimax-moe-tests PRIVATE strix_minimax_msa_hip)
            add_test(NAME strix-hip-minimax-moe-tests COMMAND strix-hip-minimax-moe-tests)
            list(APPEND strix_minimax_msa_hip_targets strix-hip-minimax-moe-tests)
            add_executable(strix-hip-mm-router-wmma-tests tests/hip_mm_router_wmma_tests.hip)  # FAST mm-pf-router-wmma-v1: forms, fallback, drift, timing
            target_link_libraries(strix-hip-mm-router-wmma-tests PRIVATE strix_minimax_msa_hip)
            add_test(NAME strix-hip-mm-router-wmma-tests COMMAND strix-hip-mm-router-wmma-tests)
            list(APPEND strix_minimax_msa_hip_targets strix-hip-mm-router-wmma-tests)
            add_executable(strix-hip-mm-fp32id-tests tests/hip_mm_fp32_identity_tests.hip)
            target_link_libraries(strix-hip-mm-fp32id-tests PRIVATE strix_minimax_moe_opt_hip)
            target_compile_options(strix-hip-mm-fp32id-tests PRIVATE -ffp-contract=off)
            add_test(NAME strix-hip-mm-fp32id-tests COMMAND strix-hip-mm-fp32id-tests)
            list(APPEND strix_minimax_msa_hip_targets strix-hip-mm-fp32id-tests)
        endif()
        # Layer gates G3 (one node) and G4 (two-rank TP): only with an external strix-trellis 0.3 tree (header + archive).
        if(BUILD_TESTING AND EXISTS "${STRIX_MINIMAX_TRELLIS_DIR}/include/strix_trellis.h" AND EXISTS "${strix_minimax_trellis_lib}")
            add_executable(strix-hip-minimax-g3 tests/hip_minimax_g3.hip)
            target_link_libraries(strix-hip-minimax-g3 PRIVATE strix_minimax_msa_hip "${strix_minimax_trellis_lib}")
            target_include_directories(strix-hip-minimax-g3 PRIVATE "${STRIX_MINIMAX_TRELLIS_DIR}/include")
            list(APPEND strix_minimax_msa_hip_targets strix-hip-minimax-g3)
            add_executable(strix-hip-mmx-moe-bench tests/hip_mmx_moe_bench.hip)
            target_link_libraries(strix-hip-mmx-moe-bench PRIVATE strix_minimax_moe_opt_hip strix_minimax_msa_hip "${strix_minimax_trellis_lib}")
            target_include_directories(strix-hip-mmx-moe-bench PRIVATE "${STRIX_MINIMAX_TRELLIS_DIR}/include")
            list(APPEND strix_minimax_msa_hip_targets strix-hip-mmx-moe-bench)
            if(TARGET strix_dist)
                add_executable(strix-hip-minimax-g4 tests/hip_minimax_g4.hip)
                target_link_libraries(strix-hip-minimax-g4 PRIVATE strix_minimax_msa_hip strix_dist "${strix_minimax_trellis_lib}")
                target_include_directories(strix-hip-minimax-g4 PRIVATE "${STRIX_MINIMAX_TRELLIS_DIR}/include")
                list(APPEND strix_minimax_msa_hip_targets strix-hip-minimax-g4)
            endif()
        endif()
        # MiniMax engine (fork of the DS41 TP2 engine): resident TP2 forward, gates, sessions, batched decode.
        if(TARGET strix_dist AND EXISTS "${STRIX_MINIMAX_TRELLIS_DIR}/include/strix_trellis.h" AND EXISTS "${strix_minimax_trellis_lib}")
            # Prefill exchange module (src/minimax/pfx): chunked wire, CRC lanes, in-place slots.
            add_library(strix_minimax_pfx STATIC src/minimax/pfx/pf_exchange.hip src/minimax/pfx/pf_crc.cpp)
            target_link_libraries(strix_minimax_pfx PUBLIC strix_dist "${STRIX_HIP_RUNTIME_LIBRARY}" Threads::Threads)
            target_include_directories(strix_minimax_pfx PUBLIC include src "${STRIX_HIP_INCLUDE_DIR}")
            set_target_properties(strix_minimax_pfx PROPERTIES HIP_STANDARD 20 HIP_STANDARD_REQUIRED ON HIP_ARCHITECTURES "${STRIX_HIP_ARCHS}")
            target_compile_features(strix_minimax_pfx PUBLIC cxx_std_20)
            target_compile_options(strix_minimax_pfx PRIVATE $<$<COMPILE_LANGUAGE:HIP>:${STRIX_HIP_WAVE32_FLAG}>)
            strix_target_warnings(strix_minimax_pfx)
            if(BUILD_TESTING)
                add_executable(strix-hip-mm-pfx-tests tests/hip_mm_pfx_tests.hip)
                target_link_libraries(strix-hip-mm-pfx-tests PRIVATE strix_minimax_pfx)
                set_target_properties(strix-hip-mm-pfx-tests PROPERTIES HIP_STANDARD 20 HIP_STANDARD_REQUIRED ON HIP_ARCHITECTURES "${STRIX_HIP_ARCHS}")
                target_compile_options(strix-hip-mm-pfx-tests PRIVATE ${STRIX_HIP_WAVE32_FLAG})
            endif()
            add_library(strix_minimax_engine STATIC src/minimax/engine/engine.hip src/minimax/engine/engine_decode.hip
                src/minimax/engine/engine_prefill.hip src/minimax/engine/engine_verify.hip
                src/minimax/engine/draft_lin.hip src/minimax/engine/mm_pack.cpp
                src/minimax/attn/msa_fused.hip src/minimax/attn/index_proj.hip src/minimax/xfer/minimax_xfer.hip)
            target_link_libraries(strix_minimax_engine PUBLIC strix_state_cache strix_xport strix_minimax_assets strix_minimax_defaults strix_minimax_msa_hip strix_minimax_moe_opt_hip strix_minimax_pfx strix_dist strix_deploy strix_engine_deploy "${strix_minimax_trellis_lib}")
            target_link_libraries(strix_minimax_engine PRIVATE strix_core)
            target_link_libraries(strix_minimax_engine PUBLIC strix_hip_rot_lut)  # STRIX_HYBRID_ROT_LUT_PACK: the shared overlay launch
            target_include_directories(strix_minimax_engine PUBLIC include src "${STRIX_HIP_INCLUDE_DIR}"
                PRIVATE "${STRIX_MINIMAX_TRELLIS_DIR}/include")
            set_target_properties(strix_minimax_engine PROPERTIES HIP_STANDARD 20 HIP_STANDARD_REQUIRED ON HIP_ARCHITECTURES "${STRIX_HIP_ARCHS}")
            target_compile_features(strix_minimax_engine PUBLIC cxx_std_20)
            target_compile_options(strix_minimax_engine PRIVATE $<$<COMPILE_LANGUAGE:HIP>:${STRIX_HIP_WAVE32_FLAG} -fno-fast-math
                -ffp-contract=off -fhip-fp32-correctly-rounded-divide-sqrt -fdenormal-fp-math=ieee>)
            strix_target_warnings(strix_minimax_engine)
            if(BUILD_TESTING)  # FAST shared WMMA indexer core: gate + timing against the exact Q64 index kernel
                add_executable(strix-hip-idx-wmma-mm-tests tests/hip_idx_wmma_tests.hip)
                target_link_libraries(strix-hip-idx-wmma-mm-tests PRIVATE strix_minimax_engine)
                target_compile_definitions(strix-hip-idx-wmma-mm-tests PRIVATE IDXW_MM)
                set_target_properties(strix-hip-idx-wmma-mm-tests PROPERTIES HIP_STANDARD 20 HIP_STANDARD_REQUIRED ON HIP_ARCHITECTURES "${STRIX_HIP_ARCHS}")
                target_compile_options(strix-hip-idx-wmma-mm-tests PRIVATE ${STRIX_HIP_WAVE32_FLAG})
            endif()
            # DSpark speculative draft (src/minimax/dspark): host reference + gfx1151 kernels.
            add_library(strix_minimax_dspark STATIC src/minimax/dspark/hip_minimax_dspark.hip src/minimax/dspark/markov_cand.hip src/minimax/dspark/minimax_dspark_host.cpp
                src/minimax/dspark/minimax_dspark_files.cpp)
            target_include_directories(strix_minimax_dspark PUBLIC src/minimax/dspark "${STRIX_HIP_INCLUDE_DIR}")
            target_link_libraries(strix_minimax_dspark PUBLIC strix_minimax_assets "${STRIX_HIP_RUNTIME_LIBRARY}" Threads::Threads)
            set_target_properties(strix_minimax_dspark PROPERTIES HIP_STANDARD 20 HIP_STANDARD_REQUIRED ON HIP_ARCHITECTURES "${STRIX_HIP_ARCHS}")
            target_compile_features(strix_minimax_dspark PUBLIC cxx_std_20)
            target_compile_options(strix_minimax_dspark PRIVATE -fno-fast-math -ffp-contract=off $<$<COMPILE_LANGUAGE:HIP>:${STRIX_HIP_WAVE32_FLAG}
                -fhip-fp32-correctly-rounded-divide-sqrt -fdenormal-fp-math=ieee>)
            target_link_libraries(strix_minimax_dspark PUBLIC strix_lookup)
    strix_target_warnings(strix_minimax_dspark)
            if(BUILD_TESTING)
                add_executable(strix-mm-dspark-tests tests/minimax/dspark/minimax_dspark_tests.cpp)
                target_link_libraries(strix-mm-dspark-tests PRIVATE strix_minimax_dspark)
                target_compile_options(strix-mm-dspark-tests PRIVATE -ffp-contract=off)
                add_test(NAME strix-mm-dspark-tests COMMAND strix-mm-dspark-tests)
                add_executable(strix-hip-mm-markov-cand-tests tests/minimax/dspark/hip_markov_cand_tests.hip)
                target_link_libraries(strix-hip-mm-markov-cand-tests PRIVATE strix_minimax_dspark Threads::Threads)
                set_target_properties(strix-hip-mm-markov-cand-tests PROPERTIES HIP_STANDARD 20 HIP_STANDARD_REQUIRED ON HIP_ARCHITECTURES "${STRIX_HIP_ARCHS}")
                target_compile_options(strix-hip-mm-markov-cand-tests PRIVATE ${STRIX_HIP_WAVE32_FLAG} -fno-fast-math -ffp-contract=off
                    -fhip-fp32-correctly-rounded-divide-sqrt -fdenormal-fp-math=ieee)
                add_executable(strix-hip-mm-dspark-tests tests/minimax/dspark/hip_minimax_dspark_tests.hip)
                target_link_libraries(strix-hip-mm-dspark-tests PRIVATE strix_minimax_dspark)
                set_target_properties(strix-hip-mm-dspark-tests PROPERTIES HIP_STANDARD 20 HIP_STANDARD_REQUIRED ON HIP_ARCHITECTURES "${STRIX_HIP_ARCHS}")
                target_compile_options(strix-hip-mm-dspark-tests PRIVATE ${STRIX_HIP_WAVE32_FLAG} -fno-fast-math -ffp-contract=off
                    -fhip-fp32-correctly-rounded-divide-sqrt -fdenormal-fp-math=ieee)
            endif()
            add_library(strix_minimax_session_runtime STATIC src/minimax/session/runtime.cpp)
            target_link_libraries(strix_minimax_session_runtime PUBLIC strix_minimax_session strix_minimax_engine strix_minimax_dspark)
            target_include_directories(strix_minimax_session_runtime PUBLIC src)
            target_compile_features(strix_minimax_session_runtime PUBLIC cxx_std_20)
            strix_target_warnings(strix_minimax_session_runtime)
            # Native setup/protocol is extracted once and remains available with legacy mains OFF.
            target_sources(strix_minimax_session_service PRIVATE src/minimax/serve/serve_runner.cpp)
            target_compile_definitions(strix_minimax_session_service PRIVATE STRIX_MINIMAX_NATIVE=1)
            target_link_libraries(strix_minimax_session_service PRIVATE strix_minimax_engine
                strix_minimax_dspark strix_minimax_session_runtime strix_device_hip)
            add_executable(strix-minimax-rank apps/minimax_rank_main.cpp src/bp_codec.cpp src/handoff.cpp)  # bp-v1: RTX hand-off frames
            target_link_libraries(strix-minimax-rank PRIVATE strix_minimax_engine strix_minimax_dspark strix_minimax_serve strix_minimax_session_runtime strix_device_hip)
            target_compile_features(strix-minimax-rank PRIVATE cxx_std_20)
            strix_target_warnings(strix-minimax-rank)
            if(BUILD_TESTING)  # drafter EXL3 linears: bitwise A/B + ABA timing
                add_executable(strix-hip-mmx-draft-bench tests/hip_mmx_draft_bench.hip)
                target_link_libraries(strix-hip-mmx-draft-bench PRIVATE strix_minimax_engine strix_minimax_dspark)
                target_include_directories(strix-hip-mmx-draft-bench PRIVATE "${STRIX_MINIMAX_TRELLIS_DIR}/include")
                set_target_properties(strix-hip-mmx-draft-bench PROPERTIES HIP_STANDARD 20 HIP_STANDARD_REQUIRED ON HIP_ARCHITECTURES "${STRIX_HIP_ARCHS}")
                target_compile_options(strix-hip-mmx-draft-bench PRIVATE ${STRIX_HIP_WAVE32_FLAG} -fno-fast-math -ffp-contract=off)
            endif()
            # Legacy serve main: in the default build only with STRIX_LEGACY_MAINS; otherwise built when named.
            add_executable(strix-minimax-serve apps/minimax_serve_main.cpp)
            target_link_libraries(strix-minimax-serve PRIVATE strix_session_shell strix_minimax_session_service strix_cli
                strix_cli_inspection_bindings)
            # Use the same installed or build-tree data as the shared launcher.
            target_compile_definitions(strix-minimax-serve PRIVATE STRIX_MINIMAX_SERVE_SHIPPED_DATA=1)
            target_compile_features(strix-minimax-serve PRIVATE cxx_std_20)
            strix_target_warnings(strix-minimax-serve)
            if(NOT STRIX_LEGACY_MAINS)
                set_target_properties(strix-minimax-serve PROPERTIES EXCLUDE_FROM_ALL ON)
            else()
                if(BUILD_TESTING AND Python3_Interpreter_FOUND)
                    add_test(NAME strix-minimax-prefill-order-startup
                        COMMAND "${Python3_EXECUTABLE}" -B "${CMAKE_CURRENT_SOURCE_DIR}/tests/minimax_route_host/startup.py"
                            "$<TARGET_FILE:strix-minimax-rank>" "$<TARGET_FILE:strix-minimax-serve>")
                endif()
            endif()
        else()
            # Say why the engine targets are absent instead of skipping them silently (a dangling library link in the
            # trellis tree is the usual cause).
            message(STATUS "MiniMax engine targets skipped: need strix_dist and STRIX_MINIMAX_TRELLIS_DIR with include/strix_trellis.h and build-qualification-v03/libstrix_trellis.a (STRIX_MINIMAX_TRELLIS_DIR='${STRIX_MINIMAX_TRELLIS_DIR}')")
        endif()
        foreach(target ${strix_minimax_msa_hip_targets})
            set_target_properties(${target} PROPERTIES HIP_STANDARD 20 HIP_STANDARD_REQUIRED ON HIP_ARCHITECTURES "${STRIX_HIP_ARCHS}")
            target_compile_options(${target} PRIVATE ${STRIX_HIP_WAVE32_FLAG} -fno-fast-math -ffp-contract=off
                -fhip-fp32-correctly-rounded-divide-sqrt -fdenormal-fp-math=ieee)
            strix_target_warnings(${target})
        endforeach()
    endif()
endif()
option(STRIX_FAMILY_H3 "Build the MiniMax H3 audio+video DiT family modules (opt-in)" OFF)
if(STRIX_FAMILY_H3)
    file(GLOB strix_h3_cmake CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/cmake/h3_*.cmake")
    list(SORT strix_h3_cmake)
    foreach(f IN LISTS strix_h3_cmake)
        include(${f})
    endforeach()
endif()
option(STRIX_FAMILY_GEMMA4 "Build the gemma4 (Nemotron 3.5 Bolt E4B) family modules" OFF)
include(cmake/StrixCpuLinear.cmake)
if(TARGET strix-ernie-cpu)
    target_link_libraries(strix-ernie-cpu PRIVATE strix_cpu_linear)
    if(TARGET strix-ernie-forward-schedule-tests)
        target_link_libraries(strix-ernie-forward-schedule-tests PRIVATE strix_cpu_linear)
    endif()
endif()
if(STRIX_FAMILY_GEMMA4)
    file(GLOB strix_gemma4_cmake CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/cmake/gemma4_*.cmake")
    foreach(f IN LISTS strix_gemma4_cmake)
        include(${f})
    endforeach()
endif()

# GLM-5.3-Flash engine (glm/engine): Tier A host emulation + CPU semantic test, Tier A / DSA device
# kernels + gate-K tests, and the TP2 engine (strix-glm5-rank) on strix-trellis (design notes).
option(STRIX_FAMILY_GLM5 "Build the GLM-5.3-Flash engine (glm/engine)" OFF)
if(STRIX_FAMILY_GLM5)
    if(BUILD_TESTING)
        add_executable(strix-glm5-moe-traits-host-tests tests/glm_moe_traits_host_tests.cpp)
        target_include_directories(strix-glm5-moe-traits-host-tests PRIVATE src)
        target_link_libraries(strix-glm5-moe-traits-host-tests PRIVATE strix_model_data)
        target_compile_features(strix-glm5-moe-traits-host-tests PRIVATE cxx_std_20)
        if(MSVC)
            target_compile_definitions(strix-glm5-moe-traits-host-tests PRIVATE _CRT_SECURE_NO_WARNINGS)
            target_compile_options(strix-glm5-moe-traits-host-tests PRIVATE /W4 /WX /fp:strict)
        else()
            target_compile_options(strix-glm5-moe-traits-host-tests PRIVATE -Wall -Wextra -Werror -ffp-contract=off -fno-fast-math)
        endif()
        add_test(NAME strix-glm5-moe-traits-host-tests COMMAND strix-glm5-moe-traits-host-tests)
        set_tests_properties(strix-glm5-moe-traits-host-tests PROPERTIES LABELS "cpu;glm;exactness")
    endif()
    add_library(strix_glm5_model_description STATIC
        src/glm/load/glm_model_description.cpp src/glm/load/glm_rank_plan_graph.cpp)
    target_include_directories(strix_glm5_model_description PUBLIC src include)
    target_link_libraries(strix_glm5_model_description PUBLIC strix_model_description strix_serve_json strix_model_graph)
    target_compile_features(strix_glm5_model_description PUBLIC cxx_std_20)
    strix_target_warnings(strix_glm5_model_description)
    if(BUILD_TESTING)
        add_executable(strix-glm5-model-graph-tests tests/glm_model_graph_tests.cpp)
        target_link_libraries(strix-glm5-model-graph-tests PRIVATE strix_glm5_model_description)
        strix_target_warnings(strix-glm5-model-graph-tests)
        add_test(NAME strix-glm5-model-graph-tests COMMAND strix-glm5-model-graph-tests
            ${CMAKE_CURRENT_SOURCE_DIR}/models/glm-5.3-flash.toml)
        set_tests_properties(strix-glm5-model-graph-tests PROPERTIES LABELS "cpu;model-graph")
        add_executable(strix-glm5-model-description-tests tests/glm_model_description_tests.cpp)
        target_link_libraries(strix-glm5-model-description-tests PRIVATE strix_glm5_model_description)
        strix_target_warnings(strix-glm5-model-description-tests)
        add_test(NAME strix-glm5-model-description-tests COMMAND strix-glm5-model-description-tests
            ${CMAKE_CURRENT_SOURCE_DIR}/models/glm-5.3-flash.toml)
        set_tests_properties(strix-glm5-model-description-tests PROPERTIES LABELS "cpu;model-description")
    endif()
    add_library(strix_glm5_host STATIC src/glm/host/glm_host.cpp src/glm/spec/glm_spec_host.cpp src/glm/spec/glm_spec_merge.cpp)
    target_include_directories(strix_glm5_host PUBLIC src include)
    target_compile_features(strix_glm5_host PUBLIC cxx_std_20)
    target_compile_options(strix_glm5_host PRIVATE -ffp-contract=off -fno-fast-math)
    strix_target_warnings(strix_glm5_host)
    if(BUILD_TESTING)
        add_executable(strix-glm5-host-cpu-tests tests/glm_host_cpu_tests.cpp)
        target_link_libraries(strix-glm5-host-cpu-tests PRIVATE strix_glm5_host)
        target_compile_options(strix-glm5-host-cpu-tests PRIVATE -ffp-contract=off -fno-fast-math)
        # The declared-helper unit checks need no data and always run. The real-weight oracle cases come from
        # tools/glm/export_host_case.py (model weights, not in the tree): set STRIX_GLM5_HOST_CASES_DIR to the exported
        # directory to register them; without it that test is not registered (never a silent pass).
        add_test(NAME strix-glm5-host-cpu-units COMMAND strix-glm5-host-cpu-tests --units-only)
        set_tests_properties(strix-glm5-host-cpu-units PROPERTIES LABELS "cpu;glm" TIMEOUT 60)
        set(STRIX_GLM5_HOST_CASES_DIR "" CACHE PATH "Exported GLM Tier A host cases (tools/glm/export_host_case.py)")
        if(STRIX_GLM5_HOST_CASES_DIR)
            if(NOT EXISTS "${STRIX_GLM5_HOST_CASES_DIR}/manifest.txt")
                message(FATAL_ERROR "STRIX_GLM5_HOST_CASES_DIR has no manifest.txt: ${STRIX_GLM5_HOST_CASES_DIR}")
            endif()
            add_test(NAME strix-glm5-host-cpu-tests COMMAND strix-glm5-host-cpu-tests "${STRIX_GLM5_HOST_CASES_DIR}")
            set_tests_properties(strix-glm5-host-cpu-tests PROPERTIES LABELS "cpu;glm;exactness" TIMEOUT 300)
        endif()
        add_executable(strix-glm5-spec-cpu-tests tests/glm_spec_cpu_tests.cpp)
        target_link_libraries(strix-glm5-spec-cpu-tests PRIVATE strix_glm5_host strix_spec)
        target_compile_options(strix-glm5-spec-cpu-tests PRIVATE -ffp-contract=off -fno-fast-math)
        add_test(NAME strix-glm5-spec-cpu-tests COMMAND strix-glm5-spec-cpu-tests)
        set_tests_properties(strix-glm5-spec-cpu-tests PROPERTIES LABELS "cpu;glm;exactness" TIMEOUT 900)
        # load memory accounting (design notes): probe / admission / cost model / trace + watchdog / PackReader
        # streaming a synthetic multi-GiB pack (page cache and RSS bounded); host-only, Linux
        add_executable(strix-glm5-mem-cpu-tests tests/glm_mem_cpu_tests.cpp src/glm/engine/glm_mem.cpp src/glm/engine/glm_pack.cpp)
        target_include_directories(strix-glm5-mem-cpu-tests PRIVATE src include)
        target_compile_features(strix-glm5-mem-cpu-tests PRIVATE cxx_std_20)
        target_link_libraries(strix-glm5-mem-cpu-tests PRIVATE Threads::Threads strix_deploy strix-weight)
        strix_target_warnings(strix-glm5-mem-cpu-tests)
        if(UNIX)
            # Writes a synthetic 4 GiB pack under the test's temporary directory (GLM_MEM_TEST_GIB overrides the size).
            add_test(NAME strix-glm5-mem-cpu-tests COMMAND strix-glm5-mem-cpu-tests)
            set_tests_properties(strix-glm5-mem-cpu-tests PROPERTIES LABELS "cpu;glm;memory" TIMEOUT 600 RUN_SERIAL TRUE)
        endif()
        # PackReader input validation: malformed model directories (shard names, data_offsets, header length, element
        # sizes, read ranges) are refused with an error; a valid pack reads as before (host-only, Linux)
        if(UNIX)
            add_executable(strix-glm5-pack-safety-tests tests/glm_pack_safety_tests.cpp src/glm/engine/glm_pack.cpp)
            target_include_directories(strix-glm5-pack-safety-tests PRIVATE src include)
            target_compile_features(strix-glm5-pack-safety-tests PRIVATE cxx_std_20)
            target_link_libraries(strix-glm5-pack-safety-tests PRIVATE strix-weight)
            strix_target_warnings(strix-glm5-pack-safety-tests)
            add_test(NAME strix-glm5-pack-safety-tests COMMAND strix-glm5-pack-safety-tests)
            set_tests_properties(strix-glm5-pack-safety-tests PROPERTIES LABELS "cpu")
            # fast_i4 pack manifest bound to the checkpoint content (changed weight byte, moved directory, format 1 refusal)
            add_executable(strix-glm5-fast-i4-pack-tests tests/glm_fast_i4_pack_tests.cpp)
            target_include_directories(strix-glm5-fast-i4-pack-tests PRIVATE src include)
            target_compile_features(strix-glm5-fast-i4-pack-tests PRIVATE cxx_std_20)
            target_link_libraries(strix-glm5-fast-i4-pack-tests PRIVATE strix_core Threads::Threads)
            strix_target_warnings(strix-glm5-fast-i4-pack-tests)
            add_test(NAME strix-glm5-fast-i4-pack-tests COMMAND strix-glm5-fast-i4-pack-tests)
            set_tests_properties(strix-glm5-fast-i4-pack-tests PROPERTIES LABELS "cpu")
        endif()
        # strix-glm5-rank defaults: plain invocation == production receipt, off switches / baseline == old path (host-only)
        add_executable(strix-glm5-rank-defaults-cpu-tests tests/glm_rank_defaults_cpu_tests.cpp src/glm/engine/glm_mem.cpp)
        target_link_libraries(strix-glm5-rank-defaults-cpu-tests PRIVATE strix_glm5_host Threads::Threads strix_deploy)
        target_include_directories(strix-glm5-rank-defaults-cpu-tests PRIVATE apps)
        target_compile_features(strix-glm5-rank-defaults-cpu-tests PRIVATE cxx_std_20)
        strix_target_warnings(strix-glm5-rank-defaults-cpu-tests)
        add_test(NAME strix-glm5-rank-defaults-cpu-tests COMMAND strix-glm5-rank-defaults-cpu-tests)
        # GLM MLA dispatch (host-only): the real explicit/automatic entry points of glm_prefill.hip, compiled with a
        # recording stub; exact version APIs never take FAST, resolved switches are cached (no copied dispatch logic).
        file(READ "${CMAKE_CURRENT_SOURCE_DIR}/src/glm/prefill/glm_prefill.hip" strix_glm_mla_prefill_src)
        set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
            "${CMAKE_CURRENT_SOURCE_DIR}/src/glm/prefill/glm_prefill.hip")
        string(FIND "${strix_glm_mla_prefill_src}" "\nvoid mla_attention_rows_versions(" strix_glm_mla_begin)
        if(strix_glm_mla_begin LESS 0)
            message(FATAL_ERROR "glm_prefill.hip: MLA explicit entry points missing")
        endif()
        string(SUBSTRING "${strix_glm_mla_prefill_src}" ${strix_glm_mla_begin} -1 strix_glm_mla_wrappers)
        string(REPLACE "}  // namespace strix::glm::pf" "" strix_glm_mla_wrappers "${strix_glm_mla_wrappers}")
        file(CONFIGURE OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/glm_mla_dispatch/mla_wrappers.inc"
            CONTENT "@strix_glm_mla_wrappers@" @ONLY)
        add_executable(strix-glm-mla-dispatch-host-tests tests/glm_mla_dispatch_host_tests.cpp)
        target_compile_features(strix-glm-mla-dispatch-host-tests PRIVATE cxx_std_20)
        target_include_directories(strix-glm-mla-dispatch-host-tests PRIVATE src include
            "${CMAKE_CURRENT_BINARY_DIR}/glm_mla_dispatch")
        strix_target_warnings(strix-glm-mla-dispatch-host-tests)
        foreach(mode inherit off force)
            add_test(NAME strix-glm-mla-dispatch-host-tests-${mode} COMMAND strix-glm-mla-dispatch-host-tests ${mode})
            set_tests_properties(strix-glm-mla-dispatch-host-tests-${mode} PROPERTIES TIMEOUT 10)
        endforeach()
        # The rank CLI's per-prompt pf_wmma scope never shadows an explicit STRIX_GLM_PF_WMMA (served-route rule).
        add_executable(strix-glm-pf-wmma-scope-host-tests tests/glm_pf_wmma_scope_host_tests.cpp)
        target_compile_features(strix-glm-pf-wmma-scope-host-tests PRIVATE cxx_std_20)
        target_include_directories(strix-glm-pf-wmma-scope-host-tests PRIVATE src include)
        strix_target_warnings(strix-glm-pf-wmma-scope-host-tests)
        foreach(mode unset explicit1 explicit0)
            add_test(NAME strix-glm-pf-wmma-scope-host-tests-${mode} COMMAND strix-glm-pf-wmma-scope-host-tests ${mode})
            set_tests_properties(strix-glm-pf-wmma-scope-host-tests-${mode} PROPERTIES TIMEOUT 10)
        endforeach()
        # Compile the real overlap diagnostic guard with host-only recording work.
        string(FIND "${strix_glm_mla_prefill_src}" "static void topk_overlap_diag(" strix_glm_overlap_begin)
        string(FIND "${strix_glm_mla_prefill_src}" "    unsigned long long z[2][4] = {};" strix_glm_overlap_end)
        if(strix_glm_overlap_begin LESS 0 OR strix_glm_overlap_end LESS 0 OR
           strix_glm_overlap_end LESS_EQUAL strix_glm_overlap_begin)
            message(FATAL_ERROR "glm_prefill.hip: overlap host guard boundaries missing")
        endif()
        math(EXPR strix_glm_overlap_length "${strix_glm_overlap_end} - ${strix_glm_overlap_begin}")
        string(SUBSTRING "${strix_glm_mla_prefill_src}" ${strix_glm_overlap_begin}
            ${strix_glm_overlap_length} strix_glm_overlap_guard)
        file(CONFIGURE OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/glm_env_arms/overlap_guard.inc"
            CONTENT "@strix_glm_overlap_guard@(void)tokens; (void)n; (void)C; (void)s; ++diagnostic_calls;\n}\n" @ONLY)
        add_executable(strix-glm-env-arms-host-tests tests/glm_env_arms_host_tests.cpp)
        target_compile_features(strix-glm-env-arms-host-tests PRIVATE cxx_std_20)
        target_include_directories(strix-glm-env-arms-host-tests PRIVATE include
            "${CMAKE_CURRENT_BINARY_DIR}/glm_env_arms")
        if(MSVC)
            target_compile_definitions(strix-glm-env-arms-host-tests PRIVATE _CRT_SECURE_NO_WARNINGS)
        endif()
        strix_target_warnings(strix-glm-env-arms-host-tests)
        foreach(case no-arms governed-snapshot overlap-cache)
            add_test(NAME strix-glm-env-arms-host-tests-${case} COMMAND strix-glm-env-arms-host-tests ${case})
            set_tests_properties(strix-glm-env-arms-host-tests-${case} PROPERTIES TIMEOUT 10)
        endforeach()
        if(TARGET strix_serve)
            # strix-glm5-serve control channel, lead / follower protocol and scheduling on a fake engine (host-only)
            if(NOT MSVC)  # the GLM host arithmetic uses compiler builtins
                add_subdirectory(tests/glm_session_owner)
            endif()
            add_executable(strix-glm5-serve-cpu-tests tests/glm_serve_cpu_tests.cpp)
            target_link_libraries(strix-glm5-serve-cpu-tests PRIVATE strix_serve strix_glm5_host strix_core Threads::Threads strix_glm_session_owner)
            target_include_directories(strix-glm5-serve-cpu-tests PRIVATE src include)
            target_compile_features(strix-glm5-serve-cpu-tests PRIVATE cxx_std_20)
            strix_target_warnings(strix-glm5-serve-cpu-tests)
            add_test(NAME strix-glm5-serve-cpu-tests COMMAND strix-glm5-serve-cpu-tests)
            # GLM through the shared multi-request decoder (glm_cohort_decoder.hpp) on a fake engine (host-only)
            add_executable(strix-glm5-cohort-tests tests/glm_cohort_decoder_tests.cpp)
            target_link_libraries(strix-glm5-cohort-tests PRIVATE strix_cohort_session strix_serve strix_glm5_host strix_core Threads::Threads)
            target_include_directories(strix-glm5-cohort-tests PRIVATE src include)
            target_compile_features(strix-glm5-cohort-tests PRIVATE cxx_std_20)
            strix_target_warnings(strix-glm5-cohort-tests)
            add_test(NAME strix-glm5-cohort-tests COMMAND strix-glm5-cohort-tests)
        endif()
    endif()
    if(STRIX_ENABLE_HIP_RUNTIME)
        set(strix_glm5_hip_flags ${STRIX_HIP_WAVE32_FLAG} -fno-fast-math -ffp-contract=off -fhip-fp32-correctly-rounded-divide-sqrt
            -fdenormal-fp-math=ieee -fno-gpu-flush-denormals-to-zero)
        add_library(strix_glm5_kernels STATIC src/glm/kernels/glm_tier_a.hip src/glm/kernels/glm_dsa.hip src/glm/attn/glm_attn_fast.hip src/glm/spec/glm_spec_dev.hip
            src/glm/prefill/glm_prefill.hip src/glm/xfer/glm_post_fast.hip src/glm/moe/glm_moe.hip src/glm/engine/glm_r1b.hip src/glm/attn/glm_attn_tierb.hip)
        target_link_libraries(strix_glm5_kernels PUBLIC strix_glm5_host "${STRIX_HIP_RUNTIME_LIBRARY}")
        target_include_directories(strix_glm5_kernels PUBLIC src include "${STRIX_HIP_INCLUDE_DIR}")
        set(strix_glm5_hip_targets strix_glm5_kernels)
        if(BUILD_TESTING)
            add_executable(strix-hip-glm5-tier-a-tests tests/hip_glm_tier_a_tests.hip)
            target_link_libraries(strix-hip-glm5-tier-a-tests PRIVATE strix_glm5_kernels)
            add_executable(strix-hip-glm5-dsa-tests tests/hip_glm_dsa_tests.hip)
            target_link_libraries(strix-hip-glm5-dsa-tests PRIVATE strix_glm5_kernels)
            add_executable(strix-hip-glm5-attn-fast-tests tests/hip_glm_attn_fast_tests.hip)
            target_link_libraries(strix-hip-glm5-attn-fast-tests PRIVATE strix_glm5_kernels)
            add_executable(strix-hip-glm5-spec-tests tests/hip_glm_spec_tests.hip)
            target_link_libraries(strix-hip-glm5-spec-tests PRIVATE strix_glm5_kernels)
            add_executable(strix-hip-glm5-r1b-tests tests/hip_glm_r1b_tests.hip)
            target_link_libraries(strix-hip-glm5-r1b-tests PRIVATE strix_glm5_kernels)
            list(APPEND strix_glm5_hip_targets strix-hip-glm5-r1b-tests)
            list(APPEND strix_glm5_hip_targets strix-hip-glm5-tier-a-tests strix-hip-glm5-dsa-tests strix-hip-glm5-attn-fast-tests
                 strix-hip-glm5-spec-tests)
        endif()
        set(STRIX_GLM5_TRELLIS_DIR ""
            CACHE PATH "strix-trellis tree linked by the GLM engine (Tier B reference): include/strix_trellis.h + build-qualification-v03/libstrix_trellis.a")
        set(strix_glm5_trellis_lib "${STRIX_GLM5_TRELLIS_DIR}/build-qualification-v03/libstrix_trellis.a")
        if(TARGET strix_dist AND EXISTS "${STRIX_GLM5_TRELLIS_DIR}/include/strix_trellis.h" AND EXISTS "${strix_glm5_trellis_lib}")
            # Two optional parts of the linked strix-trellis tree, read from the tree itself: the strix_gemm_pinned entry
            # point (announced by the library as STRIX_TRELLIS_HAS_GEMM_PINNED; the engine guards it the same way in
            # glm_lib.hpp) feeds the Tier B pinned-GEMM gates and the layer bench; the source tree (src/trellis_device.hpp)
            # feeds the decode-primitive tools. A library-only tree without them skips just those targets.
            file(STRINGS "${STRIX_GLM5_TRELLIS_DIR}/include/strix_trellis.h" strix_glm5_trellis_pinned
                REGEX "^[ \t]*#[ \t]*define[ \t]+STRIX_TRELLIS_HAS_GEMM_PINNED")
            set(strix_glm5_trellis_src OFF)
            if(EXISTS "${STRIX_GLM5_TRELLIS_DIR}/src/trellis_device.hpp")
                set(strix_glm5_trellis_src ON)
            endif()
            if(NOT strix_glm5_trellis_pinned)
                message(STATUS "GLM5: strix-trellis without STRIX_TRELLIS_HAS_GEMM_PINNED; skipping strix-hip-glm5-pf-tierb-tests, strix-hip-glm5-pf-moe-tests, strix-hip-glm5-pf-layer-bench")
            endif()
            if(NOT strix_glm5_trellis_src)
                message(STATUS "GLM5: strix-trellis tree without src/trellis_device.hpp; skipping strix-glm5-gate-d-digest, strix-glm5-decode-q")
            endif()
            add_library(strix_glm5_engine STATIC
                src/glm/engine/engine.hip src/glm/engine/engine_decode.hip
                src/glm/engine/engine_prefill.hip src/glm/engine/engine_verify.hip
                src/glm/engine/glm_fast_attn.hip src/glm/engine/glm_fast_moe.hip
                src/glm/engine/glm_rot_lut325_moe.hip
                src/glm/engine/glm_kvshard.hip
                src/glm/engine/glm_pack.cpp src/glm/engine/glm_mem.cpp
                src/glm/xfer/glm_xfer.hip src/glm/xfer/glm_xfer_exchange.hip src/glm/xfer/glm_post_exchange.hip
                src/glm/prefill/glm_pf_moe.hip src/glm/prefill/glm_pf_path.hip src/glm/prefill/glm_pf_exact.hip src/glm/prefill/glm_pf_exact_moe.hip)
            target_link_libraries(strix_glm5_engine PUBLIC strix_tiled_core PRIVATE strix_core)
            target_compile_definitions(strix_glm5_engine PRIVATE STRIX_GLM_PF_IU4_LIB=1)
            target_link_libraries(strix_glm5_kernels PUBLIC strix_tiled_core)
            target_compile_definitions(strix_glm5_kernels PRIVATE STRIX_GLM_FAST_I4_CORE=1)
            target_link_libraries(strix_glm5_engine PUBLIC strix_xport strix_glm5_kernels strix_glm5_model_description strix_dist strix_deploy "${strix_glm5_trellis_lib}")
            target_link_libraries(strix_glm5_engine PUBLIC strix-weight)  # STRIX_GLM_DECODE_SP4: the transcoded pack reader
            target_link_libraries(strix_glm5_engine PUBLIC strix_hip_rot_lut)  # STRIX_HYBRID_ROT_LUT_PACK: the shared overlay launch
            target_sources(strix_glm5_engine PRIVATE src/glm/load/glm_rank_plan.cpp)
            set_source_files_properties(src/glm/engine/glm_kvshard.hip PROPERTIES
                COMPILE_OPTIONS "-Werror;-Wshadow;-Wsign-conversion;-Wunused-function;-Wcuda-compat")
            target_include_directories(strix_glm5_engine PUBLIC include src "${STRIX_HIP_INCLUDE_DIR}"
                PRIVATE "${STRIX_GLM5_TRELLIS_DIR}/include")
            list(APPEND strix_glm5_hip_targets strix_glm5_engine)
            if(BUILD_TESTING)
                add_executable(strix-hip-glm5-post-exchange-rows-tests tests/hip_glm_post_exchange_rows_tests.hip)
                target_link_libraries(strix-hip-glm5-post-exchange-rows-tests PRIVATE strix_glm5_engine)
                list(APPEND strix_glm5_hip_targets strix-hip-glm5-post-exchange-rows-tests)
                # FastAttn multi-slot verify windows == single-slot verify calls, bitwise
                add_executable(strix-hip-glm5-fast-verify-tests tests/hip_glm_fast_verify_tests.hip)
                target_link_libraries(strix-hip-glm5-fast-verify-tests PRIVATE strix_glm5_engine)
                list(APPEND strix_glm5_hip_targets strix-hip-glm5-fast-verify-tests)
            endif()
            add_executable(strix-glm5-g3-replay tests/glm_g3_replay.hip)
            target_link_libraries(strix-glm5-g3-replay PRIVATE strix_glm5_engine)
            target_include_directories(strix-glm5-g3-replay PRIVATE "${STRIX_GLM5_TRELLIS_DIR}/include")
            list(APPEND strix_glm5_hip_targets strix-glm5-g3-replay)
            # fused attention Tier B: gate (bitwise vs the linked strix_gemv) + bench
            add_executable(strix-hip-glm5-attn-tierb-tests tests/hip_glm_attn_tierb_tests.hip)
            target_link_libraries(strix-hip-glm5-attn-tierb-tests PRIVATE strix_glm5_kernels "${strix_glm5_trellis_lib}")
            target_include_directories(strix-hip-glm5-attn-tierb-tests PRIVATE "${STRIX_GLM5_TRELLIS_DIR}/include")
            list(APPEND strix_glm5_hip_targets strix-hip-glm5-attn-tierb-tests)
            if(strix_glm5_trellis_src)
                add_executable(strix-glm5-gate-d-digest tests/glm_gate_d_digest.hip)
                target_link_libraries(strix-glm5-gate-d-digest PRIVATE strix_glm5_engine)
                target_include_directories(strix-glm5-gate-d-digest PRIVATE "${STRIX_GLM5_TRELLIS_DIR}/include")
                target_include_directories(strix-glm5-gate-d-digest SYSTEM PRIVATE "${STRIX_GLM5_TRELLIS_DIR}/src")
                list(APPEND strix_glm5_hip_targets strix-glm5-gate-d-digest)
                add_executable(strix-glm5-decode-q tools/glm/omath/decode_q.hip)
                target_link_libraries(strix-glm5-decode-q PRIVATE strix_glm5_engine)
                target_include_directories(strix-glm5-decode-q PRIVATE "${STRIX_GLM5_TRELLIS_DIR}/include")
                target_include_directories(strix-glm5-decode-q SYSTEM PRIVATE "${STRIX_GLM5_TRELLIS_DIR}/src")
                list(APPEND strix_glm5_hip_targets strix-glm5-decode-q)
            endif()
            # chunked prefill gate / timing app and the prefill gates (design notes)
            add_executable(strix-glm5-pf apps/glm_pf_main.cpp)
            target_link_libraries(strix-glm5-pf PRIVATE strix_glm5_engine strix_device_hip)
            target_include_directories(strix-glm5-pf PRIVATE "${STRIX_GLM5_TRELLIS_DIR}/include")
            target_compile_features(strix-glm5-pf PRIVATE cxx_std_20)
            strix_target_warnings(strix-glm5-pf)
            add_executable(strix-hip-glm5-prefill-tests tests/hip_glm_prefill_tests.hip)
            target_link_libraries(strix-hip-glm5-prefill-tests PRIVATE strix_glm5_kernels)
            if(strix_glm5_trellis_pinned)
                add_executable(strix-hip-glm5-pf-tierb-tests tests/hip_glm_pf_tierb_tests.hip)
                target_link_libraries(strix-hip-glm5-pf-tierb-tests PRIVATE strix_glm5_engine)
                target_include_directories(strix-hip-glm5-pf-tierb-tests PRIVATE "${STRIX_GLM5_TRELLIS_DIR}/include")
            endif()
            add_executable(strix-hip-glm5-pf-exact-tests tests/hip_glm_pf_exact_tests.hip)
            target_link_libraries(strix-hip-glm5-pf-exact-tests PRIVATE strix_glm5_engine)
            target_include_directories(strix-hip-glm5-pf-exact-tests PRIVATE "${STRIX_GLM5_TRELLIS_DIR}/include")
            list(APPEND strix_glm5_hip_targets strix-hip-glm5-pf-exact-tests)
            if(strix_glm5_trellis_pinned)
                add_executable(strix-hip-glm5-pf-layer-bench tests/hip_glm_pf_layer_bench.hip)  # MLA / layer stage timing (no gate)
                target_link_libraries(strix-hip-glm5-pf-layer-bench PRIVATE strix_glm5_engine)
                target_include_directories(strix-hip-glm5-pf-layer-bench PRIVATE "${STRIX_GLM5_TRELLIS_DIR}/include")
            endif()
            add_executable(strix-hip-attn-core-sparse-tests tests/hip_attn_core_sparse_tests.hip)  # shared sparse flash core vs FP64 (GLM MLA + MSA shapes)
            target_link_libraries(strix-hip-attn-core-sparse-tests PRIVATE strix_glm5_kernels)
            add_executable(strix-hip-glm5-pf-exact-moe-tests tests/hip_glm_pf_exact_moe_tests.hip)
            target_link_libraries(strix-hip-glm5-pf-exact-moe-tests PRIVATE strix_glm5_engine)
            target_include_directories(strix-hip-glm5-pf-exact-moe-tests PRIVATE "${STRIX_GLM5_TRELLIS_DIR}/include")
            list(APPEND strix_glm5_hip_targets strix-hip-glm5-pf-exact-moe-tests)
            add_executable(strix-hip-glm5-pf-wmma-tests tests/hip_glm_pf_wmma_tests.hip)  # FAST glm-pf-wmma-x drift gate + timing
            target_link_libraries(strix-hip-glm5-pf-wmma-tests PRIVATE strix_glm5_engine)
            target_include_directories(strix-hip-glm5-pf-wmma-tests PRIVATE "${STRIX_GLM5_TRELLIS_DIR}/include")
            list(APPEND strix_glm5_hip_targets strix-hip-glm5-pf-wmma-tests)
            add_executable(strix-hip-glm5-pf-iu4-chain-tests tests/hip_glm_pf_iu4_chain_tests.hip)  # FAST_I4 chain plan policy: bits + timing
            target_link_libraries(strix-hip-glm5-pf-iu4-chain-tests PRIVATE strix_glm5_engine)
            target_include_directories(strix-hip-glm5-pf-iu4-chain-tests PRIVATE "${STRIX_GLM5_TRELLIS_DIR}/include")
            list(APPEND strix_glm5_hip_targets strix-hip-glm5-pf-iu4-chain-tests)
            add_executable(strix-hip-glm5-pf-kda-wmma-tests tests/hip_glm_pf_kda_wmma_tests.hip)  # FAST glm-pf-kda-wmma-v1 contract + drift gate + timing
            target_link_libraries(strix-hip-glm5-pf-kda-wmma-tests PRIVATE strix_glm5_engine)
            list(APPEND strix_glm5_hip_targets strix-hip-glm5-pf-kda-wmma-tests)
            add_executable(strix-hip-glm5-pf-router-wmma-tests tests/hip_glm_pf_router_wmma_tests.hip)  # FAST glm-pf-router-wmma-v1: forms, fallback, drift, timing
            target_link_libraries(strix-hip-glm5-pf-router-wmma-tests PRIVATE strix_glm5_engine)
            list(APPEND strix_glm5_hip_targets strix-hip-glm5-pf-router-wmma-tests)
            add_executable(strix-hip-glm5-pf-mla-wmma-tests tests/hip_glm_pf_mla_wmma_tests.hip)  # FAST glm-pf-mla-wmma-v1 contract + drift gate + timing
            target_link_libraries(strix-hip-glm5-pf-mla-wmma-tests PRIVATE strix_glm5_engine)
            list(APPEND strix_glm5_hip_targets strix-hip-glm5-pf-mla-wmma-tests)
            add_executable(strix-hip-fma-rows-tests tests/hip_fma_rows_tests.hip)  # shared exact FMA-rows core: bitwise gate + timing
            target_link_libraries(strix-hip-fma-rows-tests PRIVATE strix_glm5_engine)
            list(APPEND strix_glm5_hip_targets strix-hip-fma-rows-tests)
            list(APPEND strix_glm5_hip_targets strix-hip-glm5-prefill-tests)
            if(strix_glm5_trellis_pinned)
                add_executable(strix-hip-glm5-pf-moe-tests tests/hip_glm_pf_moe_tests.hip)
                target_link_libraries(strix-hip-glm5-pf-moe-tests PRIVATE strix_glm5_engine)
                target_include_directories(strix-hip-glm5-pf-moe-tests PRIVATE "${STRIX_GLM5_TRELLIS_DIR}/include")
                list(APPEND strix_glm5_hip_targets strix-hip-glm5-pf-tierb-tests strix-hip-glm5-pf-moe-tests)
            endif()
            add_executable(strix-hip-idx-wmma-glm-tests tests/hip_idx_wmma_tests.hip)  # FAST shared WMMA indexer core: gate + timing
            target_link_libraries(strix-hip-idx-wmma-glm-tests PRIVATE strix_glm5_kernels)
            target_compile_definitions(strix-hip-idx-wmma-glm-tests PRIVATE IDXW_GLM)
            list(APPEND strix_glm5_hip_targets strix-hip-idx-wmma-glm-tests)
            add_executable(strix-glm5-rank apps/glm_rank_main.cpp src/glm/spec/glm_spec_run.cpp)
            target_link_libraries(strix-glm5-rank PRIVATE strix_state_cache strix_spec strix_serve strix_glm5_engine strix_device_profile strix_device_hip)
            target_include_directories(strix-glm5-rank PRIVATE "${STRIX_GLM5_TRELLIS_DIR}/include")
            target_compile_features(strix-glm5-rank PRIVATE cxx_std_20)
            strix_target_warnings(strix-glm5-rank)
            if(TARGET strix_serve)
                # TP2 HTTP server with continuous batched decode (rank 0 lead + HTTP, rank 1 follower)
                # The serve entry is a library: strix-glm5-serve wraps it, and strix-serve hosts it as engine row "glm5"
                # (registered by strix_session_link_services).
                add_library(strix_glm5_serve_entry STATIC apps/glm_serve_main.cpp src/glm/spec/glm_spec_run.cpp)
                target_link_libraries(strix_glm5_serve_entry PUBLIC strix_session_runtime PRIVATE strix_state_cache strix_spec strix_glm5_engine strix_serve strix_glm_session_owner strix_device_hip)
                target_include_directories(strix_glm5_serve_entry PUBLIC src PRIVATE "${STRIX_GLM5_TRELLIS_DIR}/include")
                target_compile_features(strix_glm5_serve_entry PRIVATE cxx_std_20)
                strix_target_warnings(strix_glm5_serve_entry)
                add_executable(strix-glm5-serve apps/glm_serve_exe.cpp)
                target_link_libraries(strix-glm5-serve PRIVATE strix_glm5_serve_entry)
                target_compile_features(strix-glm5-serve PRIVATE cxx_std_20)
                strix_target_warnings(strix-glm5-serve)
            endif()
        else()
            # Say why the TP2 engine targets are absent instead of skipping them silently (a dangling library link
            # in the trellis tree is the usual cause).
            message(STATUS "GLM-5 TP2 engine targets skipped: need strix_dist and STRIX_GLM5_TRELLIS_DIR with include/strix_trellis.h and build-qualification-v03/libstrix_trellis.a (STRIX_GLM5_TRELLIS_DIR='${STRIX_GLM5_TRELLIS_DIR}')")
        endif()
        foreach(target ${strix_glm5_hip_targets})
            set_target_properties(${target} PROPERTIES HIP_STANDARD 20 HIP_STANDARD_REQUIRED ON HIP_ARCHITECTURES "${STRIX_HIP_ARCHS}")
            target_compile_options(${target} PRIVATE $<$<COMPILE_LANGUAGE:HIP>:${strix_glm5_hip_flags}>)
            strix_target_warnings(${target})
        endforeach()
        foreach(target strix-hip-glm5-prefill-tests strix-hip-glm5-pf-tierb-tests strix-hip-glm5-pf-moe-tests strix-hip-glm5-pf-exact-tests strix-hip-glm5-pf-exact-moe-tests)  # prefill gates
            if(TARGET ${target})
                target_compile_options(${target} PRIVATE -Wno-sign-conversion)
            endif()
        endforeach()
        if(TARGET strix-hip-glm5-attn-fast-tests)  # attention gate compiled without -Wsign-conversion
            target_compile_options(strix-hip-glm5-attn-fast-tests PRIVATE -Wno-sign-conversion)
        endif()
    endif()
endif()

# Model-backed gates run manually on the selected pair or two pairs.
if(BUILD_TESTING AND TARGET strix_minimax_engine)
    add_executable(strix-minimax-tp-grouped-gate tests/hip_tp_grouped_gate.cpp)
    target_compile_definitions(strix-minimax-tp-grouped-gate PRIVATE STRIX_TP_GATE_MINIMAX)
    target_compile_features(strix-minimax-tp-grouped-gate PRIVATE cxx_std_20)
    target_link_libraries(strix-minimax-tp-grouped-gate PRIVATE strix_minimax_engine)
    strix_target_warnings(strix-minimax-tp-grouped-gate)
endif()
if(BUILD_TESTING AND TARGET strix_glm5_engine)
    add_executable(strix-glm5-tp-grouped-gate tests/hip_tp_grouped_gate.cpp)
    target_compile_features(strix-glm5-tp-grouped-gate PRIVATE cxx_std_20)
    target_link_libraries(strix-glm5-tp-grouped-gate PRIVATE strix_glm5_engine)
    strix_target_warnings(strix-glm5-tp-grouped-gate)
endif()

# Host-only RTX session envelope/LRU tests (also available in CUDA-only builds).
if(BUILD_TESTING AND STRIX_FAMILY_DEEPSEEK41)
    add_executable(strix-ds41-session-cache-tests tests/ds41_session_cache_test.cpp src/deepseek41_attention_state.cpp)
    target_link_libraries(strix-ds41-session-cache-tests PRIVATE strix_core strix_session strix_ds41_attention strix_ds41_formats Threads::Threads)
    target_include_directories(strix-ds41-session-cache-tests PRIVATE include)
    target_compile_features(strix-ds41-session-cache-tests PRIVATE cxx_std_20)
    if(MSVC)
        target_compile_definitions(strix-ds41-session-cache-tests PRIVATE _CRT_SECURE_NO_WARNINGS)
    endif()
    strix_target_warnings(strix-ds41-session-cache-tests)
    add_test(NAME strix-ds41-session-cache-tests COMMAND strix-ds41-session-cache-tests
        "${CMAKE_CURRENT_BINARY_DIR}/session-test-${CMAKE_BUILD_TYPE}")
    add_executable(strix-ds41-session-admission-tests tests/ds41_session_admission_test.cpp)
    target_link_libraries(strix-ds41-session-admission-tests PRIVATE strix_session)
    target_include_directories(strix-ds41-session-admission-tests PRIVATE include)
    target_compile_features(strix-ds41-session-admission-tests PRIVATE cxx_std_20)
    strix_target_warnings(strix-ds41-session-admission-tests)
    add_test(NAME strix-ds41-session-admission-tests COMMAND strix-ds41-session-admission-tests
        "${CMAKE_CURRENT_BINARY_DIR}/session-admission-test-${CMAKE_BUILD_TYPE}")
    set_tests_properties(strix-ds41-session-admission-tests PROPERTIES LABELS "cpu;session" TIMEOUT 120)
    add_test(NAME strix-ds41-session-admission-ram-retention-tests
        COMMAND strix-ds41-session-admission-tests --ram-retention)
    set_tests_properties(strix-ds41-session-admission-ram-retention-tests PROPERTIES LABELS "cpu;session")
    foreach(checkpoint_test strix-ds41-session-cache-tests strix-ds41-session-admission-tests)
        if(MSVC)
            target_compile_options(${checkpoint_test} PRIVATE /UNDEBUG)
        else()
            target_compile_options(${checkpoint_test} PRIVATE -UNDEBUG)
        endif()
    endforeach()
    set(STRIX_CUDA_DS41_CHECKPOINT_REFERENCE_DIR "" CACHE PATH "Optional independent CUDA DS41 host checkpoint reference directory")
    if(STRIX_CUDA_DS41_CHECKPOINT_REFERENCE_DIR)
        add_test(NAME strix-ds41-session-reference-tests COMMAND strix-ds41-session-cache-tests
            --verify "${STRIX_CUDA_DS41_CHECKPOINT_REFERENCE_DIR}")
        set_tests_properties(strix-ds41-session-reference-tests PROPERTIES LABELS "cpu;session" TIMEOUT 120)
    endif()
endif()

# Full-content hash checks are also available in the CUDA-only host library.
if(BUILD_TESTING AND STRIX_CUDA_DS41_ONLY)
    add_executable(strix-model-content-hash-tests tests/model_content_hash_tests.cpp)
    target_link_libraries(strix-model-content-hash-tests PRIVATE strix_core)
    strix_target_warnings(strix-model-content-hash-tests)
    add_test(NAME strix-model-content-hash-tests COMMAND strix-model-content-hash-tests)
endif()
if(BUILD_TESTING AND STRIX_FAMILY_DEEPSEEK41)
    strix_find_python_interpreter(REQUIRED)
    add_test(NAME strix-rtx-session-gate-tests
        COMMAND ${Python3_EXECUTABLE} -B ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_rtx_session_gate.py)
    set_tests_properties(strix-ds41-session-cache-tests strix-rtx-session-gate-tests PROPERTIES LABELS "cpu;session" TIMEOUT 120)
endif()
if(BUILD_TESTING)
    strix_find_python_interpreter(QUIET)
    if(Python3_Interpreter_FOUND)
        add_test(NAME strix-mmflash-ranges-tests
            COMMAND ${Python3_EXECUTABLE} -B ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_mmflash_ranges.py)
        add_test(NAME strix-rtx-gpu-guard-tests
            COMMAND ${Python3_EXECUTABLE} -B ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_gpu_guard.py)
    endif()
endif()

# Host-only layer-split wire-layout gate; native Qwen execution is qualified separately.
if(BUILD_TESTING)
    add_executable(strix-qwen-prefill-pipeline-tests tests/qwen_prefill_pipeline_tests.cpp)
    target_include_directories(strix-qwen-prefill-pipeline-tests PRIVATE include)
    target_compile_features(strix-qwen-prefill-pipeline-tests PRIVATE cxx_std_20)
    if(MSVC)
        target_compile_options(strix-qwen-prefill-pipeline-tests PRIVATE /W4 /WX)
    else()
        target_compile_options(strix-qwen-prefill-pipeline-tests PRIVATE -Wall -Wextra -Werror -Wshadow -Wsign-conversion)
    endif()
    add_test(NAME qwen-prefill-pipeline COMMAND strix-qwen-prefill-pipeline-tests)
endif()
if(BUILD_TESTING)
    find_package(Threads REQUIRED)
    add_executable(strix-qwen-prefill-handoff-tests tests/qwen_prefill_handoff_tests.cpp)
    target_include_directories(strix-qwen-prefill-handoff-tests PRIVATE include)
    target_compile_features(strix-qwen-prefill-handoff-tests PRIVATE cxx_std_20)
    target_link_libraries(strix-qwen-prefill-handoff-tests PRIVATE Threads::Threads)
    if(MSVC)
        target_compile_options(strix-qwen-prefill-handoff-tests PRIVATE /W4 /WX /EHsc /wd4996)
    else()
        target_compile_options(strix-qwen-prefill-handoff-tests PRIVATE -Wall -Wextra -Werror -Wshadow -Wsign-conversion)
    endif()
    add_test(NAME qwen-prefill-handoff COMMAND strix-qwen-prefill-handoff-tests)
    add_executable(strix-pair-regime-tests tests/pair_regime_tests.cpp)
    target_include_directories(strix-pair-regime-tests PRIVATE include)
    target_compile_features(strix-pair-regime-tests PRIVATE cxx_std_20)
    strix_target_warnings(strix-pair-regime-tests)
    add_test(NAME strix-pair-regime-tests COMMAND strix-pair-regime-tests)
    add_executable(strix-pair-layercut-pack-tests tests/pair_layercut_pack_tests.cpp src/cuda/models/minimax/mm_rtx_pack.cpp)
    target_include_directories(strix-pair-layercut-pack-tests PRIVATE src)
    target_link_libraries(strix-pair-layercut-pack-tests PRIVATE strix_serve_json)
    target_compile_features(strix-pair-layercut-pack-tests PRIVATE cxx_std_20)
    if(MSVC)
        target_compile_options(strix-pair-layercut-pack-tests PRIVATE /wd4996)
    endif()
    add_test(NAME strix-pair-layercut-pack-tests COMMAND strix-pair-layercut-pack-tests "${CMAKE_CURRENT_BINARY_DIR}/layercut-pack-fixture")
    add_executable(strix-pair-layercut-tests tests/pair_layercut_tests.cpp)
    target_include_directories(strix-pair-layercut-tests PRIVATE include)
    target_compile_features(strix-pair-layercut-tests PRIVATE cxx_std_20)
    strix_target_warnings(strix-pair-layercut-tests)
    add_test(NAME strix-pair-layercut-tests COMMAND strix-pair-layercut-tests)
    add_executable(strix-handoff-lanes-tests tests/handoff_lanes_tests.cpp)
    target_link_libraries(strix-handoff-lanes-tests PRIVATE strix_handoff_transport)
    strix_target_warnings(strix-handoff-lanes-tests)
    add_test(NAME strix-handoff-lanes-tests COMMAND strix-handoff-lanes-tests)
    add_test(NAME strix-handoff-lanes-failed-write COMMAND strix-handoff-lanes-tests --failure)
    add_test(NAME strix-handoff-lanes-rejection COMMAND strix-handoff-lanes-tests --rejection)
    add_test(NAME strix-handoff-lanes-stopped COMMAND strix-handoff-lanes-tests --stopped)
    add_test(NAME strix-handoff-lanes-mixed COMMAND strix-handoff-lanes-tests --mixed)
    set_tests_properties(strix-handoff-lanes-tests strix-handoff-lanes-failed-write
        strix-handoff-lanes-rejection strix-handoff-lanes-stopped strix-handoff-lanes-mixed PROPERTIES TIMEOUT 25)
    add_executable(strix-pair-stage-pipes-tests tests/pair_stage_pipes_tests.cpp)
    target_include_directories(strix-pair-stage-pipes-tests PRIVATE include)
    target_compile_features(strix-pair-stage-pipes-tests PRIVATE cxx_std_20)
    target_link_libraries(strix-pair-stage-pipes-tests PRIVATE Threads::Threads)
    strix_target_warnings(strix-pair-stage-pipes-tests)
    add_test(NAME strix-pair-stage-pipes-tests COMMAND strix-pair-stage-pipes-tests)
    add_executable(strix-pair-stage-map-wall-tests tests/pair_stage_map_wall_tests.cpp)
    target_include_directories(strix-pair-stage-map-wall-tests PRIVATE include)
    target_compile_features(strix-pair-stage-map-wall-tests PRIVATE cxx_std_20)
    target_link_libraries(strix-pair-stage-map-wall-tests PRIVATE Threads::Threads)
    strix_target_warnings(strix-pair-stage-map-wall-tests)
    add_test(NAME strix-pair-stage-map-wall-tests COMMAND strix-pair-stage-map-wall-tests)
    add_executable(strix-pair-stage-map-halves-tests tests/pair_stage_map_halves_tests.cpp)
    target_include_directories(strix-pair-stage-map-halves-tests PRIVATE include)
    target_compile_features(strix-pair-stage-map-halves-tests PRIVATE cxx_std_20)
    strix_target_warnings(strix-pair-stage-map-halves-tests)
    add_test(NAME strix-pair-stage-map-halves-tests COMMAND strix-pair-stage-map-halves-tests)
    add_executable(strix-pair-pipe-crc-tests tests/pair_pipe_crc_tests.cpp)
    target_include_directories(strix-pair-pipe-crc-tests PRIVATE include)
    target_compile_features(strix-pair-pipe-crc-tests PRIVATE cxx_std_20)
    target_link_libraries(strix-pair-pipe-crc-tests PRIVATE Threads::Threads)
    strix_target_warnings(strix-pair-pipe-crc-tests)
    add_test(NAME strix-pair-pipe-crc-tests COMMAND strix-pair-pipe-crc-tests)
    add_executable(strix-pair-chain-tests tests/pair_chain_tests.cpp)
    target_include_directories(strix-pair-chain-tests PRIVATE include)
    target_compile_features(strix-pair-chain-tests PRIVATE cxx_std_20)
    strix_target_warnings(strix-pair-chain-tests)
    add_test(NAME strix-pair-chain-tests COMMAND strix-pair-chain-tests)
    add_executable(strix-pair-window-overlap-tests tests/pair_window_overlap_tests.cpp)
    target_include_directories(strix-pair-window-overlap-tests PRIVATE include)
    target_compile_features(strix-pair-window-overlap-tests PRIVATE cxx_std_20)
    strix_target_warnings(strix-pair-window-overlap-tests)
    add_test(NAME strix-pair-window-overlap-tests COMMAND strix-pair-window-overlap-tests)
    add_executable(strix-pair-lane-overlap-tests tests/pair_lane_overlap_tests.cpp)
    target_include_directories(strix-pair-lane-overlap-tests PRIVATE include)
    target_compile_features(strix-pair-lane-overlap-tests PRIVATE cxx_std_20)
    target_link_libraries(strix-pair-lane-overlap-tests PRIVATE Threads::Threads)
    strix_target_warnings(strix-pair-lane-overlap-tests)
    add_test(NAME strix-pair-lane-overlap-tests COMMAND strix-pair-lane-overlap-tests)
    add_executable(strix-pair-row-split-tests tests/pair_row_split_tests.cpp)
    target_include_directories(strix-pair-row-split-tests PRIVATE include)
    target_compile_features(strix-pair-row-split-tests PRIVATE cxx_std_20)
    target_link_libraries(strix-pair-row-split-tests PRIVATE Threads::Threads)
    strix_target_warnings(strix-pair-row-split-tests)
    add_test(NAME strix-pair-row-split-tests COMMAND strix-pair-row-split-tests)
    add_executable(strix-pair-block-partials-tests tests/pair_block_partials_tests.cpp)
    target_include_directories(strix-pair-block-partials-tests PRIVATE include src)
    target_compile_features(strix-pair-block-partials-tests PRIVATE cxx_std_20)
    target_link_libraries(strix-pair-block-partials-tests PRIVATE Threads::Threads)
    strix_target_warnings(strix-pair-block-partials-tests)
    add_test(NAME strix-pair-block-partials-tests COMMAND strix-pair-block-partials-tests)
    add_executable(strix-pair-tensor-collectives-tests tests/pair_tensor_collectives_tests.cpp)
    target_include_directories(strix-pair-tensor-collectives-tests PRIVATE include)
    target_compile_features(strix-pair-tensor-collectives-tests PRIVATE cxx_std_20)
    target_link_libraries(strix-pair-tensor-collectives-tests PRIVATE Threads::Threads strix_model_data)
    strix_target_warnings(strix-pair-tensor-collectives-tests)
    add_test(NAME strix-pair-tensor-collectives-tests COMMAND strix-pair-tensor-collectives-tests)
    set_tests_properties(strix-pair-tensor-collectives-tests PROPERTIES LABELS "cpu;pair;exactness" TIMEOUT 20)
    add_executable(strix-qwen35-pair-plan-tests tests/qwen35_pair_plan_tests.cpp)
    target_include_directories(strix-qwen35-pair-plan-tests PRIVATE include)
    target_compile_features(strix-qwen35-pair-plan-tests PRIVATE cxx_std_20)
    strix_target_warnings(strix-qwen35-pair-plan-tests)
    add_test(NAME strix-qwen35-pair-plan-tests COMMAND strix-qwen35-pair-plan-tests)
    # Resident pair forms (tp2-resident, layer-pair-serve) on the shared provider, Qwen4 described binding, loopback session.
    add_executable(strix-resident-pair-tests tests/resident_pair_tests.cpp)
    target_include_directories(strix-resident-pair-tests PRIVATE include)
    target_compile_features(strix-resident-pair-tests PRIVATE cxx_std_20)
    target_link_libraries(strix-resident-pair-tests PRIVATE strix_deploy Threads::Threads)
    strix_target_warnings(strix-resident-pair-tests)
    add_test(NAME strix-resident-pair-tests COMMAND strix-resident-pair-tests)
    add_executable(strix-pair-mode-tests tests/pair_mode_tests.cpp)
    target_link_libraries(strix-pair-mode-tests PRIVATE strix_deploy strix_serve_json)
    target_compile_features(strix-pair-mode-tests PRIVATE cxx_std_20)
    strix_target_warnings(strix-pair-mode-tests)
    add_test(NAME strix-pair-mode-tests COMMAND strix-pair-mode-tests)
    set_tests_properties(strix-pair-mode-tests PROPERTIES LABELS "cpu;pair")
    # --pair-mode=disaggregate serving contract (pair/disaggregate_serve.hpp): admission, routes, framing, abort symmetry.
    add_executable(strix-pair-disaggregate-serve-tests tests/pair_disaggregate_serve_tests.cpp)
    target_link_libraries(strix-pair-disaggregate-serve-tests PRIVATE strix_deploy strix_serve_json Threads::Threads)
    target_compile_features(strix-pair-disaggregate-serve-tests PRIVATE cxx_std_20)
    strix_target_warnings(strix-pair-disaggregate-serve-tests)
    add_test(NAME strix-pair-disaggregate-serve-tests COMMAND strix-pair-disaggregate-serve-tests)
    set_tests_properties(strix-pair-disaggregate-serve-tests PROPERTIES LABELS "cpu;pair" TIMEOUT 60)
    # Hy4-flash placement on the shared planners (pair/placement_inputs.hpp + chain + column_split) over the pack table.
    add_executable(strix-hy4-placement-tests tests/hy4_placement_tests.cpp)
    target_include_directories(strix-hy4-placement-tests PRIVATE include)
    target_compile_features(strix-hy4-placement-tests PRIVATE cxx_std_20)
    strix_target_warnings(strix-hy4-placement-tests)
    add_test(NAME strix-hy4-placement-tests COMMAND strix-hy4-placement-tests
        ${CMAKE_CURRENT_SOURCE_DIR}/tests/data/hy4/q4km-component-bytes.tsv)
    # Hy4-flash exact tensor-parallel layout (strix/hy4/tp_layout.hpp): shares tile, MoE join, planner joins = step gathers.
    add_executable(strix-hy4-tp-layout-tests tests/hy4_tp_layout_tests.cpp)
    target_include_directories(strix-hy4-tp-layout-tests PRIVATE include)
    target_compile_features(strix-hy4-tp-layout-tests PRIVATE cxx_std_20)
    strix_target_warnings(strix-hy4-tp-layout-tests)
    add_test(NAME strix-hy4-tp-layout-tests COMMAND strix-hy4-tp-layout-tests)
    # Shared prompt windows (strix/session/prompt_windows.hpp) and the two-stage window picker.
    add_executable(strix-prompt-windows-tests tests/prompt_windows_tests.cpp)
    target_include_directories(strix-prompt-windows-tests PRIVATE include)
    target_compile_features(strix-prompt-windows-tests PRIVATE cxx_std_20)
    target_link_libraries(strix-prompt-windows-tests PRIVATE Threads::Threads)
    strix_target_warnings(strix-prompt-windows-tests)
    add_test(NAME strix-prompt-windows-tests COMMAND strix-prompt-windows-tests)
    # N-rank layer pipeline (strix/pair/layer_pipeline.hpp): composed prefill + decode == one rank, bytes, N = 1..4.
    add_executable(strix-pair-layer-pipeline-tests tests/pair_layer_pipeline_tests.cpp)
    target_include_directories(strix-pair-layer-pipeline-tests PRIVATE include)
    target_compile_features(strix-pair-layer-pipeline-tests PRIVATE cxx_std_20)
    target_link_libraries(strix-pair-layer-pipeline-tests PRIVATE Threads::Threads)
    strix_target_warnings(strix-pair-layer-pipeline-tests)
    add_test(NAME strix-pair-layer-pipeline-tests COMMAND strix-pair-layer-pipeline-tests)
    # Pair prefill + state relay to one decoder (strix/pair/first_token.hpp prefill_relay): tail windows == one-node chunks,
    # looped visit ranges compose, visit state regions, two in-process ranks (decoder state == one rank).
    add_executable(strix-pair-prefill-relay-tests tests/pair_prefill_relay_tests.cpp)
    target_include_directories(strix-pair-prefill-relay-tests PRIVATE include src)
    target_compile_features(strix-pair-prefill-relay-tests PRIVATE cxx_std_20)
    target_link_libraries(strix-pair-prefill-relay-tests PRIVATE strix_core Threads::Threads)
    strix_target_warnings(strix-pair-prefill-relay-tests)
    add_test(NAME strix-pair-prefill-relay-tests COMMAND strix-pair-prefill-relay-tests)
    # Exact tensor-parallel decode shares (strix/pair/column_split.hpp): units by rate, joined shares == one rank.
    add_executable(strix-pair-column-split-tests tests/pair_column_split_tests.cpp)
    target_include_directories(strix-pair-column-split-tests PRIVATE include)
    target_compile_features(strix-pair-column-split-tests PRIVATE cxx_std_20)
    strix_target_warnings(strix-pair-column-split-tests)
    add_test(NAME strix-pair-column-split-tests COMMAND strix-pair-column-split-tests)
    # One stage description, per-regime split plan (strix/pair/split_plan.hpp): dense binding == its hand model,
    # slot joins bitwise == one rank, regime -> form, bit-changing joins refused.
    add_executable(strix-pair-split-plan-tests tests/pair_split_plan_tests.cpp)
    target_include_directories(strix-pair-split-plan-tests PRIVATE include)
    target_compile_features(strix-pair-split-plan-tests PRIVATE cxx_std_20)
    strix_target_warnings(strix-pair-split-plan-tests)
    add_test(NAME strix-pair-split-plan-tests COMMAND strix-pair-split-plan-tests)
    # Split-weight expert residency by id (strix/pair/expert_residency.hpp) + resident slot pricing in split_plan:
    # split combine bitwise == one rank, hypergeometric slot counts, single form inadmissible with split weights.
    add_executable(strix-pair-expert-residency-tests tests/pair_expert_residency_tests.cpp)
    target_include_directories(strix-pair-expert-residency-tests PRIVATE include)
    target_compile_features(strix-pair-expert-residency-tests PRIVATE cxx_std_20)
    strix_target_warnings(strix-pair-expert-residency-tests)
    add_test(NAME strix-pair-expert-residency-tests COMMAND strix-pair-expert-residency-tests)
    add_executable(strix-pair-expert-dispatch-tests tests/pair_expert_dispatch_tests.cpp)
    target_include_directories(strix-pair-expert-dispatch-tests PRIVATE include)
    target_compile_features(strix-pair-expert-dispatch-tests PRIVATE cxx_std_20)
    target_link_libraries(strix-pair-expert-dispatch-tests PRIVATE Threads::Threads)
    strix_target_warnings(strix-pair-expert-dispatch-tests)
    add_test(NAME strix-pair-expert-dispatch-tests COMMAND strix-pair-expert-dispatch-tests)
    set_tests_properties(strix-pair-expert-dispatch-tests PROPERTIES TIMEOUT 20)
    # Rank-local head layouts + all-gather join + split argmax (strix/pair/tp_layout.hpp): joined == one rank.
    add_executable(strix-pair-tp-layout-tests tests/pair_tp_layout_tests.cpp)
    target_include_directories(strix-pair-tp-layout-tests PRIVATE include ${CMAKE_CURRENT_SOURCE_DIR}/src)
    target_compile_features(strix-pair-tp-layout-tests PRIVATE cxx_std_20)
    strix_target_warnings(strix-pair-tp-layout-tests)
    add_test(NAME strix-pair-tp-layout-tests COMMAND strix-pair-tp-layout-tests)
    add_executable(strix-tp-join-sum-tests tests/tp_join_sum_tests.cpp)
    target_include_directories(strix-tp-join-sum-tests PRIVATE src)
    target_compile_features(strix-tp-join-sum-tests PRIVATE cxx_std_20)
    strix_target_warnings(strix-tp-join-sum-tests)
    add_test(NAME strix-tp-join-sum-tests COMMAND strix-tp-join-sum-tests)
    add_executable(strix-pair-gather-fn-tests tests/pair_gather_fn_tests.cpp)
    target_include_directories(strix-pair-gather-fn-tests PRIVATE include)
    target_compile_features(strix-pair-gather-fn-tests PRIVATE cxx_std_20)
    strix_target_warnings(strix-pair-gather-fn-tests)
    add_test(NAME strix-pair-gather-fn-tests COMMAND strix-pair-gather-fn-tests)
    # Shared TP gather link (routes, slot swap, host waits, tag sequence) + placement inputs (rates, measured trip cost).
    add_executable(strix-pair-tp-gather-tests tests/pair_tp_gather_tests.cpp)
    target_include_directories(strix-pair-tp-gather-tests PRIVATE include)
    target_compile_features(strix-pair-tp-gather-tests PRIVATE cxx_std_20)
    strix_target_warnings(strix-pair-tp-gather-tests)
    add_test(NAME strix-pair-tp-gather-tests COMMAND strix-pair-tp-gather-tests)
    add_executable(strix-peer-set-tests tests/peer_set_tests.cpp)
    target_include_directories(strix-peer-set-tests PRIVATE include)
    target_link_libraries(strix-peer-set-tests PRIVATE Threads::Threads)
    target_compile_features(strix-peer-set-tests PRIVATE cxx_std_20)
    strix_target_warnings(strix-peer-set-tests)
    add_test(NAME strix-peer-set-tests COMMAND strix-peer-set-tests)
    # One resolved device / link view (device::Set): rates, sources, measured trip classes, digest.
    add_executable(strix-device-set-tests tests/device_set_tests.cpp)
    target_include_directories(strix-device-set-tests PRIVATE include)
    target_compile_features(strix-device-set-tests PRIVATE cxx_std_20)
    strix_target_warnings(strix-device-set-tests)
    add_test(NAME strix-device-set-tests COMMAND strix-device-set-tests)
    # Cost-table device key (device/cost_identity.hpp): HIP text equals the stored Qwen MTP key; every fact keyed.
    add_executable(strix-device-cost-identity-tests tests/device_cost_identity_tests.cpp)
    target_include_directories(strix-device-cost-identity-tests PRIVATE include)
    target_compile_features(strix-device-cost-identity-tests PRIVATE cxx_std_20)
    strix_target_warnings(strix-device-cost-identity-tests)
    add_test(NAME strix-device-cost-identity-tests COMMAND strix-device-cost-identity-tests)
    # One planner entry (pair::planner::plan): measured-cost rules, gain bar, refusal reasons, receipt line.
    add_executable(strix-pair-planner-tests tests/pair_planner_tests.cpp)
    target_include_directories(strix-pair-planner-tests PRIVATE include)
    target_compile_features(strix-pair-planner-tests PRIVATE cxx_std_20)
    strix_target_warnings(strix-pair-planner-tests)
    add_test(NAME strix-pair-planner-tests COMMAND strix-pair-planner-tests)
    # Partition of one declared model over 2 .. N ranks per phase and regime (strix/pair/partition.hpp).
    add_executable(strix-pair-partition-tests tests/pair_partition_tests.cpp)
    target_include_directories(strix-pair-partition-tests PRIVATE include)
    target_compile_features(strix-pair-partition-tests PRIVATE cxx_std_20)
    strix_target_warnings(strix-pair-partition-tests)
    add_test(NAME strix-pair-partition-tests COMMAND strix-pair-partition-tests)

    add_executable(strix-pair-tp-binding-tests tests/pair_tp_binding_tests.cpp)
    target_include_directories(strix-pair-tp-binding-tests PRIVATE include)
    target_compile_features(strix-pair-tp-binding-tests PRIVATE cxx_std_20)
    strix_target_warnings(strix-pair-tp-binding-tests)
    add_test(NAME strix-pair-tp-binding-tests COMMAND strix-pair-tp-binding-tests)
    # Interleaved virtual stages of the layer pipeline (StageMap on two ranks): prefill + decode bitwise == one rank.
    add_executable(strix-pair-layer-stages-tests tests/pair_layer_stages_tests.cpp)
    target_include_directories(strix-pair-layer-stages-tests PRIVATE include)
    target_compile_features(strix-pair-layer-stages-tests PRIVATE cxx_std_20)
    target_link_libraries(strix-pair-layer-stages-tests PRIVATE Threads::Threads)
    strix_target_warnings(strix-pair-layer-stages-tests)
    add_test(NAME strix-pair-layer-stages-tests COMMAND strix-pair-layer-stages-tests)
    set_tests_properties(strix-pair-layer-stages-tests PROPERTIES TIMEOUT 60)
    # Ordered logical channels over one pair transport (both stage-pipe directions on one link).
    add_executable(strix-pair-link-mux-tests tests/pair_link_mux_tests.cpp)
    target_include_directories(strix-pair-link-mux-tests PRIVATE include)
    target_compile_features(strix-pair-link-mux-tests PRIVATE cxx_std_20)
    target_link_libraries(strix-pair-link-mux-tests PRIVATE Threads::Threads)
    strix_target_warnings(strix-pair-link-mux-tests)
    add_test(NAME strix-pair-link-mux-tests COMMAND strix-pair-link-mux-tests)
    set_tests_properties(strix-pair-link-mux-tests PROPERTIES TIMEOUT 60)
    # Pair prefill wire-mode agreement before any pipe worker, and the serialized link abort.
    add_executable(strix-pair-wire-mode-tests tests/pair_wire_mode_tests.cpp)
    target_include_directories(strix-pair-wire-mode-tests PRIVATE include)
    target_compile_features(strix-pair-wire-mode-tests PRIVATE cxx_std_20)
    target_link_libraries(strix-pair-wire-mode-tests PRIVATE Threads::Threads)
    strix_target_warnings(strix-pair-wire-mode-tests)
    add_test(NAME strix-pair-wire-mode-tests COMMAND strix-pair-wire-mode-tests)
    set_tests_properties(strix-pair-wire-mode-tests PROPERTIES TIMEOUT 60)
    # Pair seam tags: one sequence per direction, forward tags unchanged (include/strix/pair/seam_tag.hpp).
    add_executable(strix-pair-piece-routes-tests tests/pair_piece_routes_tests.cpp)
    target_include_directories(strix-pair-piece-routes-tests PRIVATE include)
    target_compile_features(strix-pair-piece-routes-tests PRIVATE cxx_std_20)
    target_link_libraries(strix-pair-piece-routes-tests PRIVATE Threads::Threads)
    strix_target_warnings(strix-pair-piece-routes-tests)
    add_test(NAME strix-pair-piece-routes-tests COMMAND strix-pair-piece-routes-tests)
    add_executable(strix-pair-seam-tag-tests tests/pair_seam_tag_tests.cpp)
    target_include_directories(strix-pair-seam-tag-tests PRIVATE include)
    target_compile_features(strix-pair-seam-tag-tests PRIVATE cxx_std_20)
    target_link_libraries(strix-pair-seam-tag-tests PRIVATE Threads::Threads)
    strix_target_warnings(strix-pair-seam-tag-tests)
    add_test(NAME strix-pair-seam-tag-tests COMMAND strix-pair-seam-tag-tests)
    set_tests_properties(strix-pair-seam-tag-tests PROPERTIES TIMEOUT 60)
    # Pair startup boundary: both rank entries (handoff, prefill-only) exchange one admission record with a refusal status.
    add_executable(strix-pair-startup-tests tests/pair_startup_tests.cpp)
    target_include_directories(strix-pair-startup-tests PRIVATE include)
    target_compile_features(strix-pair-startup-tests PRIVATE cxx_std_20)
    target_link_libraries(strix-pair-startup-tests PRIVATE Threads::Threads)
    strix_target_warnings(strix-pair-startup-tests)
    add_test(NAME strix-pair-startup-tests COMMAND strix-pair-startup-tests)
    set_tests_properties(strix-pair-startup-tests PROPERTIES TIMEOUT 60)
    # Stage-prefill state re-laid out for a replicated-state (TP) decode: every layer on both ranks, owner's bytes.
    add_executable(strix-pair-relayout-tests tests/pair_relayout_tests.cpp)
    target_include_directories(strix-pair-relayout-tests PRIVATE include)
    target_compile_features(strix-pair-relayout-tests PRIVATE cxx_std_20)
    target_link_libraries(strix-pair-relayout-tests PRIVATE Threads::Threads)
    strix_target_warnings(strix-pair-relayout-tests)
    add_test(NAME strix-pair-relayout-tests COMMAND strix-pair-relayout-tests)
    set_tests_properties(strix-pair-relayout-tests PROPERTIES TIMEOUT 60)
    # Pair context-parallel window ring: both ranks end with the one-rank caches, odd / even windows, ring wrap.
    add_executable(strix-pair-window-ring-tests tests/pair_window_ring_tests.cpp)
    target_include_directories(strix-pair-window-ring-tests PRIVATE include)
    target_compile_features(strix-pair-window-ring-tests PRIVATE cxx_std_20)
    target_link_libraries(strix-pair-window-ring-tests PRIVATE Threads::Threads)
    strix_target_warnings(strix-pair-window-ring-tests)
    add_test(NAME strix-pair-window-ring-tests COMMAND strix-pair-window-ring-tests)
    set_tests_properties(strix-pair-window-ring-tests PROPERTIES TIMEOUT 60)
    if(TARGET strix-qwen-chain-plan)
        add_test(NAME strix-qwen-chain-plan-help COMMAND strix-qwen-chain-plan --help)
        add_test(NAME strix-qwen-chain-plan-1gbe COMMAND strix-qwen-chain-plan --rows 32768 --card-rate 4320
            --node-rate 1600 --link-mbps 118 --decoder card)
        set_tests_properties(strix-qwen-chain-plan-1gbe PROPERTIES
            PASS_REGULAR_EXPRESSION "chosen card[.][.]card decoder=card cuts=0/48")
        add_test(NAME strix-qwen-chain-plan-invalid-numbers COMMAND ${CMAKE_COMMAND}
            -DPLANNER=$<TARGET_FILE:strix-qwen-chain-plan> -P ${CMAKE_CURRENT_SOURCE_DIR}/tests/check_chain_cli.cmake)
    endif()
    # Shared placement over N ranks from the topology declaration: N-stage balance (balance_split = its N = 2 form,
    # bit-identical), chain planner topology binding (1-4 ranks, unequal memory / speed, slow link, lab plan unchanged),
    # Qwen MoE cut with rank speeds, host mesh collectives and facts exchange over N.
    if(TARGET strix_device)
        add_executable(strix-pair-topology-plan-tests tests/pair_topology_plan_tests.cpp)
        target_include_directories(strix-pair-topology-plan-tests PRIVATE include src)
        target_compile_features(strix-pair-topology-plan-tests PRIVATE cxx_std_20)
        target_link_libraries(strix-pair-topology-plan-tests PRIVATE strix_deploy strix_serve_json Threads::Threads)
        strix_target_warnings(strix-pair-topology-plan-tests)
        add_test(NAME strix-pair-topology-plan-tests COMMAND strix-pair-topology-plan-tests)
    endif()
    add_executable(strix-qwen-prefill-pair-tests tests/qwen_prefill_pair_tests.cpp)
    target_include_directories(strix-qwen-prefill-pair-tests PRIVATE include src)
    target_compile_features(strix-qwen-prefill-pair-tests PRIVATE cxx_std_20)
    target_link_libraries(strix-qwen-prefill-pair-tests PRIVATE Threads::Threads strix_serve_json strix_arithmetic_lineage)
    if(MSVC)
        target_compile_options(strix-qwen-prefill-pair-tests PRIVATE /W4 /WX /EHsc /wd4996)
    else()
        target_compile_options(strix-qwen-prefill-pair-tests PRIVATE -Wall -Wextra -Werror -Wshadow -Wsign-conversion)
    endif()
    add_test(NAME qwen-prefill-pair COMMAND strix-qwen-prefill-pair-tests)
    add_executable(strix-qwen-prefill-staging-crc-tests tests/qwen_prefill_staging_crc_tests.cpp)
    target_include_directories(strix-qwen-prefill-staging-crc-tests PRIVATE tests/qwen_prefill_staging_shim include src)
    target_compile_features(strix-qwen-prefill-staging-crc-tests PRIVATE cxx_std_20)
    target_link_libraries(strix-qwen-prefill-staging-crc-tests PRIVATE Threads::Threads)
    if(MSVC)
        target_compile_options(strix-qwen-prefill-staging-crc-tests PRIVATE /W4 /WX /EHsc /wd4996)
    else()
        target_compile_options(strix-qwen-prefill-staging-crc-tests PRIVATE -Wall -Wextra -Werror -Wshadow -Wsign-conversion -Wunused-function)
    endif()
    add_test(NAME qwen-prefill-staging-crc COMMAND strix-qwen-prefill-staging-crc-tests)
    add_executable(strix-qwen-prefill-pipe-dump-tests tests/qwen_prefill_pipe_dump_tests.cpp)
    target_include_directories(strix-qwen-prefill-pipe-dump-tests PRIVATE include)
    target_compile_features(strix-qwen-prefill-pipe-dump-tests PRIVATE cxx_std_20)
    target_link_libraries(strix-qwen-prefill-pipe-dump-tests PRIVATE Threads::Threads)
    if(MSVC)
        target_compile_options(strix-qwen-prefill-pipe-dump-tests PRIVATE /W4 /WX /EHsc /wd4996)
    else()
        target_compile_options(strix-qwen-prefill-pipe-dump-tests PRIVATE -Wall -Wextra -Werror -Wshadow -Wsign-conversion)
    endif()
    add_test(NAME qwen-prefill-pipe-dump COMMAND strix-qwen-prefill-pipe-dump-tests)
    set_tests_properties(qwen-prefill-pipe-dump PROPERTIES
        ENVIRONMENT "STRIX_QWEN_PF_PIPE_DUMP=${CMAKE_CURRENT_BINARY_DIR}/qwen-prefill-pipe-dump")
endif()

# Reuse the extracted host identity/cache provider in the existing Gemma model
# archive. Keep one owner of these production translation units per link graph.
function(strix_link_host_cache_adopters)
    if(TARGET strix_gemma4_model)
        get_target_property(cache_adopter_sources strix_gemma4_model SOURCES)
        list(FILTER cache_adopter_sources EXCLUDE REGEX "(^|/)(model_content_hash|model_runtime_binding)\\.cpp$")
        set_property(TARGET strix_gemma4_model PROPERTY SOURCES "${cache_adopter_sources}")
        target_link_libraries(strix_gemma4_model PUBLIC strix_state_cache)
    endif()
endfunction()
cmake_language(DEFER CALL strix_link_host_cache_adopters)
# Shared expert residency planner (host only, always built).
include("${CMAKE_CURRENT_LIST_DIR}/cmake/StrixResidency.cmake")
if(BUILD_TESTING)
    # serve == bench residency command line (strix/residency/residency_cli.hpp); host only
    add_executable(strix-expert-residency-parity-tests tests/expert_residency_parity_tests.cpp)
    target_link_libraries(strix-expert-residency-parity-tests PRIVATE strix_residency)
    strix_target_warnings(strix-expert-residency-parity-tests)
    add_test(NAME strix-expert-residency-parity-tests COMMAND strix-expert-residency-parity-tests)
endif()
# CPU backend (opt-in, docs/architecture/backends.md).
if(STRIX_BACKEND_CPU)
    include("${CMAKE_CURRENT_LIST_DIR}/cmake/StrixBackendCpu.cmake")
endif()

# Host fixtures consuming the onfly census also need its source-local core header.
set_property(SOURCE
    tests/hip_http_batch_session_tests.cpp
    tests/mtp_draft_projections_tests.cpp
    tests/onfly_i4_tests.cpp
    tests/ple_rolling_tests.cpp
    tests/qwen_effective_config_tests.cpp
    tests/qwen_mtp_bundle_tests.cpp
    tests/qwen_product_profile_tests.cpp
    tests/qwen_profile_resolution_tests.cpp
    tests/qwen_router_bf16_tests.cpp
    tests/qwen_startup_policy_tests.cpp
    tests/qwen_yarn_host_compile_tests.cpp
    tests/qwen_yarn_schedule_tests.cpp
    tests/rotary_descriptor_tests.cpp
    tests/serve_api_tests.cpp
    tests/turbo_profile_tests.cpp
    APPEND PROPERTY INCLUDE_DIRECTORIES "${CMAKE_CURRENT_SOURCE_DIR}/src")
# Shared CUDA core (opt-in).
if(STRIX_CUDA_CORE)
    include("${CMAKE_CURRENT_LIST_DIR}/cmake/CudaCore.cmake")
endif()
# Serving-spec fragments (cmake/servespec/*.cmake): shared serving sources and their host tests. Included after
# the optional HIP and CUDA targets exist, so a fragment can bind them (cmake/servespec/hook.cmake contract).
include("${CMAKE_CURRENT_LIST_DIR}/cmake/servespec/hook.cmake")
# Shared MoE router policy (include/strix/moe/route_policy.hpp, header-only): presets, ties, keys, and the family
# byte-compares against the DS41 / MiniMax / GLM-5 host routers when those families are built.
if(BUILD_TESTING)
    add_executable(strix-route-policy-tests tests/route_policy_tests.cpp)
    target_link_libraries(strix-route-policy-tests PRIVATE strix_ds41_formats)
    strix_target_warnings(strix-route-policy-tests)
    if(TARGET strix_minimax_msa)
        target_link_libraries(strix-route-policy-tests PRIVATE strix_minimax_msa)
        target_compile_definitions(strix-route-policy-tests PRIVATE STRIX_RP_MINIMAX=1)
    endif()
    if(TARGET strix_hy4_ref)
        target_link_libraries(strix-route-policy-tests PRIVATE strix_hy4_ref)
        target_compile_definitions(strix-route-policy-tests PRIVATE STRIX_RP_HY4=1)
    endif()
    if(TARGET strix_glm5_host)
        target_link_libraries(strix-route-policy-tests PRIVATE strix_glm5_host)
        target_compile_definitions(strix-route-policy-tests PRIVATE STRIX_RP_GLM5=1)
    endif()
    if(NOT MSVC)
        target_compile_options(strix-route-policy-tests PRIVATE -ffp-contract=off)
    endif()
    add_test(NAME strix-route-policy-tests COMMAND strix-route-policy-tests)
    # Shared route projection (include/strix/moe/router_logit_projection.hpp): unfused lane chain + per-row bias class against the
    # DS41 host router and the scalar form of its HIP score kernels.
    add_executable(strix-route-lane-dot-test tests/moe_core/route_lane_dot_test.cpp)
    target_link_libraries(strix-route-lane-dot-test PRIVATE strix_ds41_formats)
    strix_target_warnings(strix-route-lane-dot-test)
    if(NOT MSVC)
        target_compile_options(strix-route-lane-dot-test PRIVATE -ffp-contract=off)
    endif()
    add_test(NAME strix-route-lane-dot-test COMMAND strix-route-lane-dot-test)
    set_tests_properties(strix-route-lane-dot-test PROPERTIES LABELS "cpu;moe;exactness")
    if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
        add_executable(strix-route-unfused-contract-test tests/moe_core/route_unfused_contract_test.cpp)
        target_include_directories(strix-route-unfused-contract-test PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/include")
        strix_target_warnings(strix-route-unfused-contract-test)
        target_compile_features(strix-route-unfused-contract-test PRIVATE cxx_std_20)
        target_compile_options(strix-route-unfused-contract-test PRIVATE -O3 -ffp-contract=fast)
        add_test(NAME strix-route-unfused-contract-test COMMAND strix-route-unfused-contract-test)
        set_tests_properties(strix-route-unfused-contract-test PROPERTIES LABELS "cpu;moe;exactness")
    endif()
    # The unfused step must not depend on the host contraction flags: this TU keeps the compiler's default contraction
    # (GCC gnu++20: contract across expressions; Clang: within an expression, the literal acc + w * x) and enables FMA
    # where it can. No explicit contraction flag: nothing in the build asks for the mode that ignores the
    # contract(off) pragmas (tests/dense_decode_exact_form_tests.py).
    add_executable(strix-route-lane-dot-contract-test tests/moe_core/route_lane_dot_contract_test.cpp)
    target_link_libraries(strix-route-lane-dot-contract-test PRIVATE strix_ds41_formats)
    strix_target_warnings(strix-route-lane-dot-contract-test)
    if(NOT MSVC)
        if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64)$")
            target_compile_options(strix-route-lane-dot-contract-test PRIVATE -mfma)
        endif()
    endif()
    add_test(NAME strix-route-lane-dot-contract-test COMMAND strix-route-lane-dot-contract-test)
    set_tests_properties(strix-route-lane-dot-contract-test PROPERTIES LABELS "cpu;moe;exactness")
endif()

# Hy4-flash HIP forward (src/hy4/hip: the stage map of hy4_hip_plan.hpp on shared entries; no kernel of its own) and the
# one-node correctness runner strix-hy4-rank. Needs the HIP runtime and the A8 routed-expert kernels
# (-DSTRIX_BUILD_EXPERIMENTAL_Q4K_A8_PROBE=ON).
option(STRIX_FAMILY_HY4 "Build the Hy4-flash HIP forward and strix-hy4-rank" OFF)
if(STRIX_FAMILY_HY4)
    if(NOT STRIX_ENABLE_HIP_RUNTIME OR NOT TARGET strix_q4k_a8_hip_probe)
        message(FATAL_ERROR "STRIX_FAMILY_HY4 needs STRIX_ENABLE_HIP_RUNTIME=ON and STRIX_BUILD_EXPERIMENTAL_Q4K_A8_PROBE=ON")
    endif()
    add_library(strix_hy4_hip STATIC src/hy4/hip/hy4_hip_forward.hip)
    set_target_properties(strix_hy4_hip PROPERTIES HIP_STANDARD 20 HIP_STANDARD_REQUIRED ON HIP_ARCHITECTURES "${STRIX_HIP_ARCHS}")
    target_include_directories(strix_hy4_hip PUBLIC include src "${STRIX_HIP_INCLUDE_DIR}")
    target_compile_options(strix_hy4_hip PRIVATE ${STRIX_HIP_WAVE32_FLAG} -fno-fast-math -ffp-contract=off
        -fhip-fp32-correctly-rounded-divide-sqrt -fdenormal-fp-math=ieee)
    target_link_libraries(strix_hy4_hip PUBLIC strix_hy4_ref strix_hip_runtime strix_hip_rot_lut strix_q4k_a8_hip_probe strix_engram strix_ds41_hip)
    target_link_libraries(strix_hy4_hip PRIVATE strix_state_cache strix_tiled_core)  # state image files; head Q8_0 transcode
    target_link_libraries(strix_hy4_hip PRIVATE strix_hy4_dfly_ref strix_spec strix_hip_token_sampling)  # DFly2 drafter pack (host) + its block preset
    target_link_libraries(strix_hy4_hip PRIVATE strix-weight)  # decode_q6 ":gptq": calibration moments (calib provenance)
    strix_target_warnings(strix_hy4_hip)
    add_executable(strix-hy4-rank apps/hy4_rank_main.cpp)
    target_link_libraries(strix-hy4-rank PRIVATE strix_state_cache strix_hy4_hip strix_dist strix_device strix_spec strix_tp_xport strix_core)
    target_link_libraries(strix-hy4-rank PRIVATE strix_model_preset)
    target_compile_definitions(strix-hy4-rank PRIVATE STRIX_HY4_MODEL_DESCRIPTION="${CMAKE_CURRENT_SOURCE_DIR}/models/hy4-flash.toml")
    strix_target_warnings(strix-hy4-rank)
    add_executable(strix-hy4-rows apps/hy4_rows_main.cpp)  # verify rows bench + speculative decode (hy4_hip_rows)
    target_link_libraries(strix-hy4-rows PRIVATE strix_hy4_hip strix_spec strix_dist strix_tp_xport strix_core)
    strix_target_warnings(strix-hy4-rows)
    # N concurrent requests through the shared slot cohort (strix/serve/packed_slot_cohort.hpp): ids vs solo, tok/s.
    add_executable(strix-hip-hy4-cohort apps/hip_hy4_cohort_main.cpp)
    target_link_libraries(strix-hip-hy4-cohort PRIVATE strix_hy4_hip strix_spec strix_serve)
    strix_target_warnings(strix-hip-hy4-cohort)
endif()

# --- core packages (CORE-SPEC 17.4) ---
include(cmake/packages/P0-03.cmake)
include(cmake/packages/SCHEMA.cmake)
include(cmake/packages/B2.cmake)
include(cmake/packages/B8.cmake)
include(cmake/packages/P1-01.cmake)
include(cmake/packages/P1-02.cmake)
include(cmake/packages/K1.cmake)
include(cmake/packages/K1c.cmake)
include(cmake/packages/MMIDX.cmake)
include(cmake/packages/K2c.cmake)
include(cmake/packages/B4.cmake)
include(cmake/packages/W6PostScale.cmake)
include(cmake/packages/X1.cmake)
include(cmake/packages/D4.cmake)
include(cmake/packages/D3.cmake)
include(cmake/packages/B3Segments.cmake)
include(cmake/packages/B3.cmake)
include(cmake/packages/D1.cmake)
include(cmake/packages/TOMLEXEC.cmake)
include(cmake/packages/D3o.cmake)
include(cmake/packages/K3c.cmake)
include(cmake/packages/R1Tail.cmake)
include(cmake/packages/K4c.cmake)
include(cmake/packages/MMATTN.cmake)
include(cmake/packages/K5c.cmake)
include(cmake/packages/K5A.cmake)
include(cmake/packages/K5B.cmake)
include(cmake/packages/S1.cmake)
include(cmake/packages/X2c.cmake)
include(cmake/packages/K6c.cmake)
include(cmake/packages/MMPREP.cmake)
include(cmake/packages/E5c.cmake)
include(cmake/packages/X3.cmake)
include(cmake/packages/W1.cmake)
include(cmake/packages/W2.cmake)
include(cmake/packages/D2.cmake)
include(cmake/packages/K11c.cmake)
include(cmake/packages/X2r.cmake)
include(cmake/packages/T1.cmake)
include(cmake/packages/K9c.cmake)
include(cmake/packages/K9G.cmake)
if(BUILD_TESTING)
    add_executable(strix-qwen-gdn-replay-host-test tests/cuda/qwen_gdn_replay_host_test.cpp)
    target_include_directories(strix-qwen-gdn-replay-host-test PRIVATE include src src/cuda/models/qwen)
    target_compile_features(strix-qwen-gdn-replay-host-test PRIVATE cxx_std_20)
    strix_target_warnings(strix-qwen-gdn-replay-host-test)
    add_test(NAME strix-qwen-gdn-replay-host-test COMMAND strix-qwen-gdn-replay-host-test)
endif()
include(cmake/packages/K1bind.cmake)
include(cmake/packages/PreparedGqaFold.cmake)
include(cmake/packages/K8c.cmake)
include(cmake/packages/R12.cmake)
include(cmake/packages/X5.cmake)
include(cmake/packages/P1.cmake)
include(cmake/packages/E1x.cmake)
include(cmake/packages/TRANSITION.cmake)
include(cmake/packages/E2i.cmake)
include(cmake/packages/E2x.cmake)
include(cmake/packages/L2.cmake)
include(cmake/packages/K10c.cmake)
include(cmake/packages/X6.cmake)
include(cmake/packages/EPI.cmake)
include(cmake/packages/MIXLAT.cmake)
include(cmake/packages/HIPBB.cmake)
include(cmake/packages/HIPTRO.cmake)
include(cmake/packages/HIPTR.cmake)
include(cmake/packages/LANESHIP.cmake)
include(cmake/packages/MOER.cmake)
include(cmake/packages/X6R.cmake)
include(cmake/packages/N1.cmake)
include(cmake/packages/X2W.cmake)
include(cmake/packages/F3G.cmake)
include(cmake/packages/WR1.cmake)
include(cmake/packages/WR2.cmake)
include(cmake/packages/MOEDIMS.cmake)
include(cmake/packages/K3R.cmake)
include(cmake/packages/MMSEL.cmake)
include(cmake/packages/QSA.cmake)
include(cmake/packages/RING.cmake)
include(cmake/packages/CHANCE.cmake)
include(cmake/packages/PDL.cmake)
include(cmake/packages/B1.cmake)
include(cmake/packages/DTAP.cmake)
include(cmake/packages/LCOST.cmake)
include(cmake/packages/B6.cmake)


if(STRIX_ENABLE_HIP_RUNTIME AND BUILD_TESTING AND STRIX_FAMILY_QWEN35_HIP
        AND STRIX_BUILD_EXPERIMENTAL_Q4K_A8_PROBE)
    add_custom_target(strix-hip-matrix)
    add_dependencies(strix-hip-matrix
        strix-hip-decode-token
        strix-serve
        strix-inkling2-mini-hip
        strix-hip-grouped-iu4-g64-test
        strix-hip-moe-wmma-prefill-tests
        strix-hip-shared-router-gate-tests
        strix-hip-prompt-projection-tests
        strix-hip-moe-f16x-kquant-prefill-tests
        strix-hip-dense-f16-tiled-tests)
endif()

if(BUILD_TESTING AND TARGET strix_spec)
    add_executable(hybrid_proposer_tests tests/hybrid_proposer_tests.cpp)
    target_link_libraries(hybrid_proposer_tests PRIVATE strix_spec)
    strix_target_warnings(hybrid_proposer_tests)
    add_test(NAME hybrid_proposer_tests COMMAND hybrid_proposer_tests)
    set_tests_properties(hybrid_proposer_tests PROPERTIES LABELS "cpu")
endif()

if(BUILD_TESTING AND TARGET strix_ds41_dspark)
    add_executable(strix-ds41-dspark-tests tests/ds41_dspark_tests.cpp)
    target_link_libraries(strix-ds41-dspark-tests PRIVATE strix_ds41_dspark strix_core)
    strix_target_warnings(strix-ds41-dspark-tests)
    if(NOT MSVC)
        target_compile_options(strix-ds41-dspark-tests PRIVATE -ffp-contract=off)
    endif()
    add_test(NAME strix-ds41-dspark-tests COMMAND strix-ds41-dspark-tests)
    add_executable(ds41_native_controller_tests tests/ds41_native_controller_tests.cpp)
    target_link_libraries(ds41_native_controller_tests PRIVATE strix_ds41_dspark)
    strix_target_warnings(ds41_native_controller_tests)
    add_test(NAME ds41_native_controller_tests COMMAND ds41_native_controller_tests)
endif()

# After every target exists.
strix_check_kernel_scratch_manifest()
