# Small standalone host fixture: no engine/library build or device dependencies.
cmake_minimum_required(VERSION 3.20)
project(dspark_plan_host_tests LANGUAGES CXX)
enable_testing()
include("${CMAKE_CURRENT_LIST_DIR}/../../cmake/StrixPython.cmake")
strix_find_python_interpreter(REQUIRED)
get_filename_component(STRIX_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../.." ABSOLUTE)
# An existing build may still have the default from before the source moved.
if(PLAN_SOURCE STREQUAL "${STRIX_ROOT}/src/hip_deepseek41_batch_dspark.hip" AND NOT EXISTS "${PLAN_SOURCE}")
    unset(PLAN_SOURCE CACHE)
endif()
set(PLAN_SOURCE "${STRIX_ROOT}/src/deepseek41/dspark/hip_deepseek41_batch_dspark.hip" CACHE FILEPATH "Production plan source")
add_custom_command(OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/dspark_plan_host_tests.cpp"
    COMMAND "${Python3_EXECUTABLE}" "${STRIX_ROOT}/tests/dspark_plan_host_extract.py"
        --source "${PLAN_SOURCE}" --template "${STRIX_ROOT}/tests/dspark_plan_host_tests.cpp.in"
        --output "${CMAKE_CURRENT_BINARY_DIR}/dspark_plan_host_tests.cpp"
    DEPENDS "${PLAN_SOURCE}" "${STRIX_ROOT}/tests/dspark_plan_host_extract.py"
        "${STRIX_ROOT}/tests/dspark_plan_host_tests.cpp.in" VERBATIM)
add_executable(dspark-plan-host-tests "${CMAKE_CURRENT_BINARY_DIR}/dspark_plan_host_tests.cpp")
if(TARGET strix_spec)
    target_link_libraries(dspark-plan-host-tests PRIVATE strix_spec)
else()
    target_sources(dspark-plan-host-tests PRIVATE
        "${STRIX_ROOT}/src/spec/lookup/suffix_automaton.cpp"
        "${STRIX_ROOT}/src/spec/lookup/consensus_copy.cpp"
        "${STRIX_ROOT}/src/spec/lookup/mtp_context_draft.cpp"
        "${STRIX_ROOT}/src/spec/selector/drafting.cpp" "${STRIX_ROOT}/src/spec/selector/arm_selector.cpp" "${STRIX_ROOT}/src/spec/block/block_drafter.cpp" "${STRIX_ROOT}/src/spec/verify/row_rule.cpp" "${STRIX_ROOT}/src/spec/verify/speculation_rng.cpp" "${STRIX_ROOT}/src/spec/verify/speculation_sampling.cpp" "${STRIX_ROOT}/src/spec/selector/speculation_multi_draft.cpp" "${STRIX_ROOT}/src/token_sampling.cpp" "${STRIX_ROOT}/src/spec/lookup/context_proposer.cpp" "${STRIX_ROOT}/src/spec/lookup/index.cpp")
endif()
target_include_directories(dspark-plan-host-tests PRIVATE "${STRIX_ROOT}/include")
target_compile_features(dspark-plan-host-tests PRIVATE cxx_std_20)
if(MSVC)
    target_compile_options(dspark-plan-host-tests PRIVATE /W4 /WX /permissive-)
else()
    target_compile_options(dspark-plan-host-tests PRIVATE -Wall -Wextra -Wpedantic -Werror)
endif()
add_test(NAME dspark-select-model COMMAND dspark-plan-host-tests model)
add_test(NAME dspark-select-copy COMMAND dspark-plan-host-tests copy)
add_test(NAME dspark-select-none COMMAND dspark-plan-host-tests none)
add_test(NAME dspark-select-stale COMMAND dspark-plan-host-tests stale)
add_test(NAME dspark-select-off COMMAND dspark-plan-host-tests off)
add_test(NAME dspark-parked-lone-first COMMAND dspark-plan-host-tests lone-first)
add_test(NAME dspark-parked-multi-first COMMAND dspark-plan-host-tests multi-first)
