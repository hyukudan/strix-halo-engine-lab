cmake_minimum_required(VERSION 3.24)
project(strix_profile_host_checks LANGUAGES CXX)

# Isolated host gate: no device language, model assets or platform transport library.
# The full repository build and original engine gates remain separate requirements.
include(CTest)
get_filename_component(STRIX_ROOT "${CMAKE_CURRENT_LIST_DIR}/../.." ABSOLUTE)
include("${STRIX_ROOT}/cmake/StrixHostFp.cmake")
cmake_language(DEFER CALL strix_host_reference_fp)
include("${STRIX_ROOT}/cmake/StrixDevice.cmake")

function(profile_host_test target)
    add_executable(${target} ${ARGN})
    target_include_directories(${target} PRIVATE "${STRIX_ROOT}/include" "${STRIX_ROOT}/src" "${STRIX_ROOT}/apps")
    target_compile_features(${target} PRIVATE cxx_std_20)
    if(MSVC)
        target_compile_options(${target} PRIVATE /W4 /WX /utf-8)
        target_compile_definitions(${target} PRIVATE _CRT_SECURE_NO_WARNINGS=)
    else()
        target_compile_options(${target} PRIVATE -Wall -Wextra -Wpedantic -Wconversion -Wshadow -Werror)
    endif()
    add_test(NAME ${target} COMMAND ${target} ${ARG_TEST_ARGS})
    set_tests_properties(${target} PROPERTIES LABELS "cpu;profile" TIMEOUT 60)
endfunction()

profile_host_test(strix-engine-profile-common-tests "${STRIX_ROOT}/tests/engine_profile_common_tests.cpp")
profile_host_test(strix-qwen-allon-tests "${STRIX_ROOT}/tests/qwen_allon_tests.cpp")
profile_host_test(strix-glm5-rank-defaults-common-cpu-tests "${STRIX_ROOT}/tests/glm_rank_defaults_common_cpu_tests.cpp")

set(ARG_TEST_ARGS "${STRIX_ROOT}/tests/fixtures/minimax_production_receipt.txt")
profile_host_test(strix-minimax-defaults-tests "${STRIX_ROOT}/tests/minimax_defaults_tests.cpp"
    "${STRIX_ROOT}/src/minimax/engine/mm_defaults.cpp")
unset(ARG_TEST_ARGS)
profile_host_test(strix-minimax-route-identity-tests "${STRIX_ROOT}/tests/minimax_route_identity_tests.cpp"
    "${STRIX_ROOT}/src/minimax/engine/mm_defaults.cpp")
add_test(NAME strix-minimax-route-source-audit COMMAND strix-minimax-route-identity-tests --audit-sources)
set_tests_properties(strix-minimax-route-source-audit PROPERTIES LABELS "cpu;profile" TIMEOUT 60)
add_test(NAME strix-inkling2-cli-grouped-binder
    COMMAND "${CMAKE_COMMAND}" "-DSTRIX_ROOT=${STRIX_ROOT}" -P "${CMAKE_CURRENT_LIST_DIR}/inkling2_cli_grouped_binder.cmake")
set_tests_properties(strix-inkling2-cli-grouped-binder PROPERTIES LABELS "cpu;profile" TIMEOUT 60)
target_compile_definitions(strix-minimax-route-identity-tests PRIVATE STRIX_ROUTE_SOURCE_DIR="${STRIX_ROOT}")
profile_host_test(strix-minimax-sp4-attn-tests "${STRIX_ROOT}/tests/minimax_sp4_attn_tests.cpp"
    "${STRIX_ROOT}/src/minimax/engine/mm_defaults.cpp" "${STRIX_ROOT}/src/weight/calib_provenance.cpp"
    "${STRIX_ROOT}/src/core/sha256.cpp")

profile_host_test(strix-deepseek41-pair-defaults-tests "${STRIX_ROOT}/tests/deepseek41_pair_defaults_tests.cpp"
    "${STRIX_ROOT}/src/deepseek41_pair_defaults.cpp")
add_test(NAME strix-deepseek41-dspark-inspection
    COMMAND "${CMAKE_COMMAND}" "-DTEST_EXE=$<TARGET_FILE:strix-deepseek41-pair-defaults-tests>"
        -P "${CMAKE_CURRENT_LIST_DIR}/dspark_inspection.cmake")
profile_host_test(strix-ds41-rtx-profile-tests "${STRIX_ROOT}/tests/ds41_rtx_profile_tests.cpp"
    "${STRIX_ROOT}/src/ds41_rtx_profile.cpp")
profile_host_test(strix-gemma4-profile-tests "${STRIX_ROOT}/tests/gemma4_profile/profile_tests.cpp"
    "${STRIX_ROOT}/src/gemma4/engine/profile.cpp")
profile_host_test(strix-gemma4-profile-migration-tests "${STRIX_ROOT}/tests/gemma4_profile/migration_tests.cpp"
    "${STRIX_ROOT}/src/gemma4/engine/profile.cpp")

add_executable(strix-optimization-table "${STRIX_ROOT}/tools/models/optimization_table.cpp"
    "${STRIX_ROOT}/src/minimax/engine/mm_defaults.cpp" "${STRIX_ROOT}/src/deepseek41_pair_defaults.cpp")
target_include_directories(strix-optimization-table PRIVATE "${STRIX_ROOT}/include" "${STRIX_ROOT}/src" "${STRIX_ROOT}/apps")
target_compile_features(strix-optimization-table PRIVATE cxx_std_20)
if(MSVC)
    target_compile_options(strix-optimization-table PRIVATE /W4 /WX /utf-8)
    target_compile_definitions(strix-optimization-table PRIVATE _CRT_SECURE_NO_WARNINGS=)
else()
    target_compile_options(strix-optimization-table PRIVATE -Wall -Wextra -Wpedantic -Wconversion -Wshadow -Werror)
endif()
add_test(NAME strix-optimization-table-current COMMAND strix-optimization-table --check "${STRIX_ROOT}/docs/engine/optimization-table.md")
set_tests_properties(strix-optimization-table-current PROPERTIES LABELS "cpu;profile" TIMEOUT 60)

# Exercise the real shared cluster resolvers together without device toolchains.
set(ARG_TEST_ARGS --expect-family=glm --expect-family=minimax --expect-family=ds41)
profile_host_test(strix-cluster-serve-cli-parity-tests "${STRIX_ROOT}/tests/serve_cli_parity_tests.cpp"
    "${STRIX_ROOT}/src/minimax/engine/mm_defaults.cpp" "${STRIX_ROOT}/src/deepseek41_pair_defaults.cpp"
    "${STRIX_ROOT}/src/ds41_prefill.cpp" "${STRIX_ROOT}/src/deepseek41_prefix_cache.cpp")
unset(ARG_TEST_ARGS)
# The DeepSeek prefix-cache piece plan lives with the host state cache closure (standalone adopter module).
include("${STRIX_ROOT}/cmake/StrixStateCache.cmake")
# The Qwen HIP spec defaults it resolves call the shared context cost switch (spec::set_context_cost).
include("${STRIX_ROOT}/cmake/StrixSpec.cmake")
include("${STRIX_ROOT}/tests/ds41_prefix_readers.cmake")
target_link_libraries(strix-cluster-serve-cli-parity-tests PRIVATE strix_state_cache ds41_prefix_readers strix_spec strix_device)
target_link_libraries(strix-deepseek41-pair-defaults-tests PRIVATE strix_device)
target_link_libraries(strix-optimization-table PRIVATE strix_device)
target_compile_definitions(strix-cluster-serve-cli-parity-tests PRIVATE
    STRIX_PARITY_GLM=1 STRIX_PARITY_MINIMAX=1 STRIX_PARITY_DS41=1)
set_tests_properties(strix-cluster-serve-cli-parity-tests PROPERTIES
    FAIL_REGULAR_EXPRESSION "skipped: (glm|minimax|ds41)")

profile_host_test(strix-job-sampling-tests "${STRIX_ROOT}/tests/job_sampling_tests.cpp"
    "${STRIX_ROOT}/src/token_sampling.cpp" "${STRIX_ROOT}/src/spec/verify/speculation_rng.cpp")
set_tests_properties(strix-job-sampling-tests PROPERTIES ENVIRONMENT "STRIX_SAMPLING_REQUEST_IDENTITY=single")

profile_host_test(strix-selected-row-split-tests "${STRIX_ROOT}/tests/selected_row_split_cpu_tests.cpp")
