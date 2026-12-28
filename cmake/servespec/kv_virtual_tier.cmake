# Virtualized Sparse KV Layer A (ExtentIo + IoArbiter) and Layer B (EXACT KvBlockDirectory + KvResidentView).
find_package(Threads REQUIRED)
if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    find_path(STRIX_KV_LIBURING_INCLUDE liburing.h)
    find_library(STRIX_KV_LIBURING_LIB uring)
endif()
strix_servespec_host_test(
    NAME kv_tier_extent_io_tests
    SOURCES
        src/core/extent_io.cpp
        src/core/io_arbiter.cpp
        tests/kv_tier_extent_io_tests.cpp
    LIBS Threads::Threads
)
strix_servespec_host_test(
    NAME kv_virtual_exact_tests
    SOURCES
        src/serve/kv_virtual_pool.cpp
        tests/kv_virtual_exact_tests.cpp
)
if(TARGET kv_tier_extent_io_tests AND CMAKE_SYSTEM_NAME STREQUAL "Linux" AND STRIX_KV_LIBURING_INCLUDE AND STRIX_KV_LIBURING_LIB)
    target_compile_definitions(kv_tier_extent_io_tests PRIVATE STRIX_HAVE_LIBURING=1)
    target_include_directories(kv_tier_extent_io_tests PRIVATE "${STRIX_KV_LIBURING_INCLUDE}")
    target_link_libraries(kv_tier_extent_io_tests PRIVATE "${STRIX_KV_LIBURING_LIB}")
endif()
if(NOT TARGET strix-kv-tier-trace-bench)
    add_executable(strix-kv-tier-trace-bench
        "${CMAKE_SOURCE_DIR}/src/core/extent_io.cpp"
        "${CMAKE_SOURCE_DIR}/src/core/io_arbiter.cpp"
        "${CMAKE_SOURCE_DIR}/tools/bench/kv_tier_trace_bench.cpp"
    )
    target_include_directories(strix-kv-tier-trace-bench PRIVATE "${CMAKE_SOURCE_DIR}/include")
    target_compile_features(strix-kv-tier-trace-bench PRIVATE cxx_std_20)
    target_link_libraries(strix-kv-tier-trace-bench PRIVATE Threads::Threads)
    if(COMMAND strix_target_warnings)
        strix_target_warnings(strix-kv-tier-trace-bench)
    endif()
    if(CMAKE_SYSTEM_NAME STREQUAL "Linux" AND STRIX_KV_LIBURING_INCLUDE AND STRIX_KV_LIBURING_LIB)
        target_compile_definitions(strix-kv-tier-trace-bench PRIVATE STRIX_HAVE_LIBURING=1)
        target_include_directories(strix-kv-tier-trace-bench PRIVATE "${STRIX_KV_LIBURING_INCLUDE}")
        target_link_libraries(strix-kv-tier-trace-bench PRIVATE "${STRIX_KV_LIBURING_LIB}")
    endif()
endif()
