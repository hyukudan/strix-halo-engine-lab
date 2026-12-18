cmake_minimum_required(VERSION 3.20)
project(qwen35_host_guards LANGUAGES CXX)
enable_testing()
include("${CMAKE_CURRENT_LIST_DIR}/../../cmake/StrixPython.cmake")
strix_find_python_interpreter(REQUIRED)
get_filename_component(ROOT "${CMAKE_CURRENT_LIST_DIR}/../.." ABSOLUTE)
if(NOT TARGET strix-weight)
    find_package(Threads REQUIRED)
    include("${ROOT}/cmake/StrixWeight.cmake")
endif()
include("${CMAKE_CURRENT_LIST_DIR}/../cmake/ExtractFixture.cmake")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
    "${ROOT}/apps/cuda_qwen35_decode_main.cu"
    "${ROOT}/apps/hip_qwen35_spec_main.hip"
    "${ROOT}/src/cuda/core/attn_flash.cu"
    "${ROOT}/src/cuda/core/dense/dense.cu"
    "${ROOT}/src/cuda/core/dense/dense_big.cu"
    "${ROOT}/src/cuda/core/dense/dense_mma.cu"
    "${ROOT}/src/cuda/core/dense/nvfp4.cu"
    "${ROOT}/src/cuda/core/launch_context_table.hpp"
    "${ROOT}/src/cuda/core/lowprec/bound_fp8.cuh"
    "${ROOT}/src/qwen35/cuda/engine_decode.cu"
    "${ROOT}/src/qwen35/cuda/engine_impl.cuh"
    "${ROOT}/src/qwen35/cuda/engine_prefill.cu"
    "${ROOT}/src/qwen35/cuda/engine_verify.cu"
    "${ROOT}/src/qwen35/hip/engine.hip"
    "${ROOT}/tests/cuda_core/cuda_core_test.cu")
strix_extract_fixture("${CMAKE_CURRENT_BINARY_DIR}/generated" "${CMAKE_CURRENT_LIST_DIR}/prepare.py")
add_executable(qwen35-guard-host host_tests.cpp)
target_include_directories(qwen35-guard-host PRIVATE "${CMAKE_CURRENT_LIST_DIR}" "${ROOT}/include" "${ROOT}/src"
                           "${CMAKE_CURRENT_BINARY_DIR}/generated")
add_executable(qwen35-guard-admission "${ROOT}/tests/qwen35_config_tests.cpp" "${ROOT}/src/qwen35/config.cpp" "${ROOT}/src/qwen35/family.cpp" "${ROOT}/src/gguf_reader.cpp" "${ROOT}/src/model_family_registry.cpp")
target_include_directories(qwen35-guard-admission PRIVATE "${ROOT}/include")
target_link_libraries(qwen35-guard-admission PRIVATE strix-weight)
foreach(t qwen35-guard-host qwen35-guard-admission)
    target_compile_features(${t} PRIVATE cxx_std_20)
    if(MSVC)
        target_compile_options(${t} PRIVATE /W4 /WX /EHsc /utf-8)
        target_compile_definitions(${t} PRIVATE NOMINMAX _CRT_SECURE_NO_WARNINGS)
    else()
        target_compile_options(${t} PRIVATE -Wall -Wextra -Werror)
    endif()
    add_test(NAME ${t} COMMAND ${t})
endforeach()
add_test(NAME qwen35-guard-runner COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_LIST_DIR}/runner_test.py" "${CMAKE_CURRENT_BINARY_DIR}/runner")
add_test(NAME qwen35-guard-cmake-duplicates COMMAND "${CMAKE_COMMAND}" -S "${CMAKE_CURRENT_LIST_DIR}/cmake_duplicates" -B "${CMAKE_CURRENT_BINARY_DIR}/duplicates" -G "${CMAKE_GENERATOR}" "-DROOT=${ROOT}")

foreach(t qwen35-audit-host qwen35-audit-sm120a qwen35-audit-sm121a)
    add_executable(${t} audit_tests.cpp)
    target_compile_features(${t} PRIVATE cxx_std_20)
    target_include_directories(${t} PRIVATE "${CMAKE_CURRENT_LIST_DIR}/audit_runtime" "${ROOT}/include" "${CMAKE_CURRENT_BINARY_DIR}/generated")
    if(MSVC)
        # Exercise the extracted branches even where the mock runtime always refuses a producer.
        target_compile_options(${t} PRIVATE /W4 /WX /EHsc /utf-8 /Od)
        target_compile_definitions(${t} PRIVATE NOMINMAX _CRT_SECURE_NO_WARNINGS)
    else()
        target_compile_options(${t} PRIVATE -Wall -Wextra -Werror)
    endif()
    add_test(NAME ${t} COMMAND ${t})
endforeach()
target_compile_definitions(qwen35-audit-sm120a PRIVATE STRIX_CUDA_FAST8_SM120A=1)
target_compile_definitions(qwen35-audit-sm121a PRIVATE STRIX_CUDA_FAST8_SM121A=1)
# CUDA Qwen window entries (forward / forward_fed) share one input prologue (decode_attn8 shadow catch-up).
add_executable(qwen35-guard-window window_tests.cpp)
target_compile_features(qwen35-guard-window PRIVATE cxx_std_20)
target_include_directories(qwen35-guard-window PRIVATE "${CMAKE_CURRENT_LIST_DIR}/audit_runtime" "${ROOT}/include" "${CMAKE_CURRENT_BINARY_DIR}/generated")
if(MSVC)
    target_compile_options(qwen35-guard-window PRIVATE /W4 /WX /EHsc /utf-8)
    target_compile_definitions(qwen35-guard-window PRIVATE NOMINMAX _CRT_SECURE_NO_WARNINGS)
else()
    target_compile_options(qwen35-guard-window PRIVATE -Wall -Wextra -Wpedantic -Wconversion -Wshadow -Werror)
endif()
add_test(NAME qwen35-guard-window COMMAND qwen35-guard-window)
add_test(NAME qwen35-audit-source COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_LIST_DIR}/source_contract_test.py")
