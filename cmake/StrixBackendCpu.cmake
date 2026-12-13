# CPU backend (src/cpu): layer-2 backend of the device rule with ISA specialisations under
# src/cpu/arch/<isa>. Opt-in; nothing else in the build depends on it.
if(TARGET strix_backend_cpu)
    return()
endif()
get_filename_component(_strix_cpu_root "${CMAKE_CURRENT_LIST_DIR}/.." ABSOLUTE)
set(STRIX_CPU_LINEAR_REQUIRED ON)  # strix_backend_cpu links strix_cpu_linear (standalone projects set no family option)
include(${CMAKE_CURRENT_LIST_DIR}/StrixCpuLinear.cmake)
include(${CMAKE_CURRENT_LIST_DIR}/StrixWeight.cmake)
add_library(strix_backend_cpu STATIC
    ${_strix_cpu_root}/src/cpu/core/reference.cpp
    ${_strix_cpu_root}/src/cpu/core/select.cpp
    ${_strix_cpu_root}/src/cpu/core/routed_expert.cpp
    ${_strix_cpu_root}/src/cpu/weight/registry.cpp
    ${_strix_cpu_root}/src/cpu/weight/packed_a8.cpp
    ${_strix_cpu_root}/src/cpu/arch/neon/quant.cpp
    ${_strix_cpu_root}/src/cpu/arch/neon/dotprod.cpp
    ${_strix_cpu_root}/src/cpu/arch/avx2/q8.cpp
    ${_strix_cpu_root}/src/cpu/arch/avx2/rmsnorm.cpp
    ${_strix_cpu_root}/src/cpu/arch/avx512/q8.cpp
    ${_strix_cpu_root}/src/cpu/arch/avx512/rmsnorm.cpp
    ${_strix_cpu_root}/src/cpu/arch/avx2/routed_expert_avx2.cpp
    ${_strix_cpu_root}/src/cpu/arch/avx2/routed_expert_avx_vnni.cpp
    ${_strix_cpu_root}/src/cpu/arch/avx512/routed_expert_avx512.cpp)
target_include_directories(strix_backend_cpu PUBLIC ${_strix_cpu_root}/src ${_strix_cpu_root}/include)
target_link_libraries(strix_backend_cpu PUBLIC strix-weight strix_cpu_linear)
target_compile_features(strix_backend_cpu PUBLIC cxx_std_20)
if(STRIX_WFMT_CAPTURE)
    target_compile_definitions(strix_backend_cpu PUBLIC STRIX_WFMT_CAPTURE=1)
endif()
strix_target_warnings(strix_backend_cpu)
if(MSVC)
    target_compile_options(strix_backend_cpu PRIVATE /fp:precise)
else()
    target_compile_options(strix_backend_cpu PRIVATE -ffp-contract=off)
endif()
# Isolate ISA-specific row bodies from the dispatcher. MSVC emits explicit intrinsics even at baseline.
if(CMAKE_SYSTEM_PROCESSOR MATCHES "AMD64|x86_64|X86_64|x64")
    if(MSVC)
        target_compile_options(strix_backend_cpu PRIVATE /arch:SSE2)
    else()
        target_compile_options(strix_backend_cpu PRIVATE -march=x86-64)
        set_source_files_properties(${_strix_cpu_root}/src/cpu/arch/avx2/q8.cpp PROPERTIES COMPILE_OPTIONS "-mavx2")
        set_source_files_properties(${_strix_cpu_root}/src/cpu/arch/avx2/rmsnorm.cpp PROPERTIES COMPILE_OPTIONS "-mavx2;-mfma")
        set_source_files_properties(${_strix_cpu_root}/src/cpu/arch/avx512/q8.cpp PROPERTIES COMPILE_OPTIONS "-mavx512f;-mavx512bw")
        set_source_files_properties(${_strix_cpu_root}/src/cpu/arch/avx512/rmsnorm.cpp PROPERTIES COMPILE_OPTIONS "-mavx512f;-mfma")
        set_source_files_properties(${_strix_cpu_root}/src/cpu/arch/avx2/routed_expert_avx2.cpp PROPERTIES COMPILE_OPTIONS "-mavx2;-mf16c")
        include(CheckCXXCompilerFlag)
        check_cxx_compiler_flag("-mavxvnni" STRIX_CPU_HAS_AVX_VNNI)
        if(STRIX_CPU_HAS_AVX_VNNI)
            set_source_files_properties(${_strix_cpu_root}/src/cpu/arch/avx2/routed_expert_avx_vnni.cpp
                PROPERTIES COMPILE_OPTIONS "-mavx2;-mf16c;-mavxvnni")
        endif()
        check_cxx_compiler_flag("-mavx512vnni" STRIX_CPU_HAS_AVX512_VNNI)
        if(STRIX_CPU_HAS_AVX512_VNNI)
            set_source_files_properties(${_strix_cpu_root}/src/cpu/arch/avx512/routed_expert_avx512.cpp
                PROPERTIES COMPILE_OPTIONS "-mavx2;-mf16c;-mavx512f;-mavx512bw;-mavx512vnni")
        endif()
    endif()
elseif(CMAKE_SYSTEM_PROCESSOR MATCHES "^(ARM64|arm64|aarch64|AARCH64)$")
    # Keep optional instructions out of the baseline decoder and dispatcher.
    include(CheckCXXSourceCompiles)
    include(CMakePushCheckState)
    cmake_push_check_state(RESET)
    if(MSVC)
        set(_strix_arm_header arm64_neon.h)
    else()
        set(_strix_arm_header arm_neon.h)
        set(CMAKE_REQUIRED_FLAGS "-march=armv8-a+i8mm")
    endif()
    check_cxx_source_compiles("#include <${_strix_arm_header}>
        int main() { auto x = vdupq_n_s8(1);
            return vgetq_lane_s32(vmmlaq_s32(vdupq_n_s32(0), x, x), 0); }" STRIX_CPU_HAS_I8MM)
    if(STRIX_CPU_HAS_I8MM)
        target_sources(strix_backend_cpu PRIVATE ${_strix_cpu_root}/src/cpu/arch/neon/i8mm.cpp)
        target_compile_definitions(strix_backend_cpu PRIVATE STRIX_CPU_ARM_I8MM=1)
        if(NOT MSVC)
            set_source_files_properties(${_strix_cpu_root}/src/cpu/arch/neon/i8mm.cpp
                PROPERTIES COMPILE_OPTIONS "-march=armv8-a+i8mm")
        endif()
    endif()
    if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
        set(CMAKE_REQUIRED_FLAGS "-march=armv8-a+sve")
        check_cxx_source_compiles("#include <arm_sve.h>
            int main() { auto x = svdup_s8(1);
                return int(svaddv_s32(svptrue_b32(), svdot_s32(svdup_s32(0), x, x))); }" STRIX_CPU_HAS_SVE)
        if(STRIX_CPU_HAS_SVE)
            target_sources(strix_backend_cpu PRIVATE ${_strix_cpu_root}/src/cpu/arch/sve/q8.cpp)
            target_compile_definitions(strix_backend_cpu PRIVATE STRIX_CPU_ARM_SVE=1)
            set_source_files_properties(${_strix_cpu_root}/src/cpu/arch/sve/q8.cpp
                PROPERTIES COMPILE_OPTIONS "-march=armv8-a+sve")
        endif()
    endif()
    cmake_pop_check_state()
    unset(_strix_arm_header)
    if(MSVC)
        target_compile_definitions(strix_backend_cpu PRIVATE STRIX_CPU_ARM_DOTPROD=1)
    else()
        include(CheckCXXCompilerFlag)
        check_cxx_compiler_flag("-march=armv8-a+dotprod" STRIX_CPU_HAS_DOTPROD)
        if(STRIX_CPU_HAS_DOTPROD)
            target_compile_definitions(strix_backend_cpu PRIVATE STRIX_CPU_ARM_DOTPROD=1)
            set_source_files_properties(${_strix_cpu_root}/src/cpu/arch/neon/dotprod.cpp
                PROPERTIES COMPILE_OPTIONS "-march=armv8-a+dotprod")
        endif()
    endif()
endif()
if(BUILD_TESTING)
    find_package(Threads REQUIRED)
    # The ds41 Q8_0 / A8 host reference TU only (the rest of strix_ds41_formats is not needed).
    add_executable(strix-cpu-backend-host-tests ${_strix_cpu_root}/tests/cpu_backend_host_tests.cpp ${_strix_cpu_root}/src/ds41_formats.cpp)
    target_link_libraries(strix-cpu-backend-host-tests PRIVATE strix_backend_cpu Threads::Threads)
    target_include_directories(strix-cpu-backend-host-tests PRIVATE ${_strix_cpu_root}/include)
    if(NOT MSVC)
        target_compile_options(strix-cpu-backend-host-tests PRIVATE -ffp-contract=off)
    endif()
    strix_target_warnings(strix-cpu-backend-host-tests)
    add_test(NAME strix-cpu-backend-host-tests COMMAND strix-cpu-backend-host-tests)

    add_executable(strix-cpu-packed-a8-tests ${_strix_cpu_root}/tests/cpu/packed_a8_tests.cpp)
    target_link_libraries(strix-cpu-packed-a8-tests PRIVATE strix_backend_cpu Threads::Threads)
    if(TARGET strix_q4k_a8_contract)
        target_link_libraries(strix-cpu-packed-a8-tests PRIVATE strix_q4k_a8_contract)
    else()
        target_sources(strix-cpu-packed-a8-tests PRIVATE
            ${_strix_cpu_root}/src/moe_q4k_a8_contract.cpp ${_strix_cpu_root}/src/moe_a8_down_contract.cpp)
    endif()
    if(MSVC)
        target_compile_options(strix-cpu-packed-a8-tests PRIVATE /fp:strict)
    else()
        target_compile_options(strix-cpu-packed-a8-tests PRIVATE -ffp-contract=off -fno-fast-math)
    endif()
    strix_target_warnings(strix-cpu-packed-a8-tests)
    add_test(NAME strix-cpu-packed-a8-tests COMMAND strix-cpu-packed-a8-tests)

    add_executable(strix-cpu-routed-kernel-tests ${_strix_cpu_root}/tests/cpu/routed_expert_kernel_tests.cpp)
    target_link_libraries(strix-cpu-routed-kernel-tests PRIVATE strix_backend_cpu Threads::Threads)
    strix_target_warnings(strix-cpu-routed-kernel-tests)
    add_test(NAME strix-cpu-routed-kernel-tests COMMAND strix-cpu-routed-kernel-tests)

    # Host routed expert executor: bitwise vs the scalar reference and the verbatim CUDA-test oracle.
    # STRIX_EXP_TABLES=<dir> selects the real gfx1151 probe tables; otherwise synthetic tables are generated.
    add_executable(strix-cpu-routed-expert-tests ${_strix_cpu_root}/tests/cpu/routed_expert_host_tests.cpp)
    target_link_libraries(strix-cpu-routed-expert-tests PRIVATE strix_backend_cpu Threads::Threads)
    # The oracle in this TU is a bitwise specification: it must round every product like the library does. A compiler
    # whose default target has FMA (x86-64-v3 and later) contracts d * i - dm * j and similar forms otherwise.
    if(NOT MSVC)
        target_compile_options(strix-cpu-routed-expert-tests PRIVATE -ffp-contract=off -fno-fast-math)
    endif()
    strix_target_warnings(strix-cpu-routed-expert-tests)
    add_test(NAME strix-cpu-routed-expert-tests COMMAND strix-cpu-routed-expert-tests)
    add_test(NAME strix-cpu-routed-expert-doorbell-tests COMMAND strix-cpu-routed-expert-tests)
    set_tests_properties(strix-cpu-routed-expert-doorbell-tests PROPERTIES
                         ENVIRONMENT "STRIX_CPU_EXPERT_ATOMIC_DOORBELL=1")
    set_tests_properties(strix-cpu-routed-expert-tests strix-cpu-routed-expert-doorbell-tests
                         PROPERTIES RESOURCE_LOCK cpu-expert-synthetic-tables)
endif()

# Microbench of the executor (not a test): scripts/bench/residency/cpu_expert_bench.cpp
add_executable(strix-cpu-expert-bench ${_strix_cpu_root}/scripts/bench/residency/cpu_expert_bench.cpp)
target_link_libraries(strix-cpu-expert-bench PRIVATE strix_backend_cpu)
find_package(Threads REQUIRED)
target_link_libraries(strix-cpu-expert-bench PRIVATE Threads::Threads)
strix_target_warnings(strix-cpu-expert-bench)
