cmake_minimum_required(VERSION 3.20)
project(kv_virtual_runtime LANGUAGES CXX)
find_package(CUDAToolkit REQUIRED)
find_package(Threads REQUIRED)
get_filename_component(root "${CMAKE_CURRENT_SOURCE_DIR}/../../.." ABSOLUTE)
add_executable(kv_virtual_runtime_bench
    ../kv_virtual_runtime_bench.cpp
    ${root}/src/serve/kv_virtual_runtime.cpp
    ${root}/src/core/extent_io.cpp
    ${root}/src/core/io_arbiter.cpp)
target_link_libraries(kv_virtual_runtime_bench PRIVATE CUDA::cudart Threads::Threads)
add_executable(kv_virtual_exact_tests ${root}/tests/kv_virtual_exact_tests.cpp)
enable_testing()
foreach(target kv_virtual_exact_tests kv_virtual_runtime_bench)
    target_sources(${target} PRIVATE ${root}/src/serve/kv_virtual_pool.cpp)
    target_include_directories(${target} PRIVATE ${root}/include)
    target_compile_features(${target} PRIVATE cxx_std_20)
endforeach()
add_test(NAME kv_virtual_exact_tests COMMAND kv_virtual_exact_tests)
add_test(NAME runtime_smoke COMMAND kv_virtual_runtime_bench --kv-ram-gib 1
    --kv-disk-dir ${CMAKE_CURRENT_BINARY_DIR} --smoke)
