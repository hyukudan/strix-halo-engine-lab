# Opt-in modular CMake fragment for Telegram TinyASR (Zipformer2 Transducer).
#
# Integration: add `include("${CMAKE_CURRENT_SOURCE_DIR}/cmake/tinyasr.cmake")`
# to the root CMakeLists.txt once parallel tracks are merged.
include_guard(GLOBAL)

option(STRIX_BUILD_TINYASR "Build TinyASR CLI, HTTP server, and available backends" ON)

if(STRIX_BUILD_TINYASR)
    get_filename_component(_strix_tinyasr_root "${CMAKE_CURRENT_LIST_DIR}/.." ABSOLUTE)

    # Auto-detect HIP/CUDA backends when enabled in the parent build.
    set(_tinyasr_hip_auto OFF)
    if((DEFINED STRIX_ENABLE_HIP_RUNTIME AND STRIX_ENABLE_HIP_RUNTIME) OR (DEFINED CMAKE_HIP_COMPILER AND CMAKE_HIP_COMPILER))
        set(_tinyasr_hip_auto ON)
    endif()
    set(_tinyasr_cuda_auto OFF)
    if((DEFINED STRIX_ENABLE_CUDA AND STRIX_ENABLE_CUDA) OR (DEFINED CMAKE_CUDA_COMPILER AND CMAKE_CUDA_COMPILER))
        set(_tinyasr_cuda_auto ON)
    endif()

    option(STRIX_TINYASR_ENABLE_HIP "Enable TinyASR HIP backend" ${_tinyasr_hip_auto})
    option(STRIX_TINYASR_ENABLE_CUDA "Enable TinyASR CUDA backend" ${_tinyasr_cuda_auto})

    find_package(Threads REQUIRED)

    # Core library (picks up sibling track sources automatically when merged).
    file(GLOB _tinyasr_core_sources CONFIGURE_DEPENDS
        "${_strix_tinyasr_root}/src/tinyasr/*.cpp")
    set(_tinyasr_has_core 0)
    if(_tinyasr_core_sources)
        add_library(strix_tinyasr_core STATIC ${_tinyasr_core_sources})
        target_include_directories(strix_tinyasr_core PUBLIC "${_strix_tinyasr_root}/include")
        target_compile_features(strix_tinyasr_core PUBLIC cxx_std_20)
        target_link_libraries(strix_tinyasr_core PUBLIC Threads::Threads)
        if(EXISTS "${_strix_tinyasr_root}/src/tinyasr/engine.cpp")
            set(_tinyasr_has_core 1)
        endif()
    else()
        add_library(strix_tinyasr_core INTERFACE)
        target_include_directories(strix_tinyasr_core INTERFACE "${_strix_tinyasr_root}/include")
        target_compile_features(strix_tinyasr_core INTERFACE cxx_std_20)
        target_link_libraries(strix_tinyasr_core INTERFACE Threads::Threads)
    endif()

    # Optional HIP backend.
    set(_tinyasr_has_hip 0)
    if(STRIX_TINYASR_ENABLE_HIP)
        file(GLOB _tinyasr_hip_sources CONFIGURE_DEPENDS
            "${_strix_tinyasr_root}/src/tinyasr/hip/*.hip"
            "${_strix_tinyasr_root}/src/tinyasr/hip/*.cpp")
        if(_tinyasr_hip_sources)
            add_library(strix_tinyasr_hip STATIC ${_tinyasr_hip_sources})
            target_include_directories(strix_tinyasr_hip PUBLIC "${_strix_tinyasr_root}/include")
            target_link_libraries(strix_tinyasr_hip PUBLIC strix_tinyasr_core)
            target_compile_features(strix_tinyasr_hip PUBLIC cxx_std_20)
            set_target_properties(strix_tinyasr_hip PROPERTIES
                HIP_STANDARD 20
                HIP_STANDARD_REQUIRED ON
                HIP_ARCHITECTURES "${STRIX_HIP_ARCHS}")
            set(_tinyasr_has_hip 1)
        endif()
    endif()

    # Optional CUDA backend.
    set(_tinyasr_has_cuda 0)
    if(STRIX_TINYASR_ENABLE_CUDA)
        file(GLOB _tinyasr_cuda_sources CONFIGURE_DEPENDS
            "${_strix_tinyasr_root}/src/tinyasr/cuda/*.cu"
            "${_strix_tinyasr_root}/src/tinyasr/cuda/*.cpp")
        if(_tinyasr_cuda_sources)
            add_library(strix_tinyasr_cuda STATIC ${_tinyasr_cuda_sources})
            target_include_directories(strix_tinyasr_cuda PUBLIC "${_strix_tinyasr_root}/include")
            target_link_libraries(strix_tinyasr_cuda PUBLIC strix_tinyasr_core)
            target_compile_features(strix_tinyasr_cuda PUBLIC cxx_std_20 cuda_std_20)
            set(_tinyasr_has_cuda 1)
        endif()
    endif()

    # Propagate backend availability macros consistently across core library and apps.
    if(_tinyasr_core_sources)
        target_compile_definitions(strix_tinyasr_core PUBLIC
            STRIX_TINYASR_HAS_CPU=1
            STRIX_TINYASR_HAS_HIP=${_tinyasr_has_hip}
            STRIX_TINYASR_HAS_CUDA=${_tinyasr_has_cuda})
    else()
        target_compile_definitions(strix_tinyasr_core INTERFACE
            STRIX_TINYASR_HAS_CPU=1
            STRIX_TINYASR_HAS_HIP=${_tinyasr_has_hip}
            STRIX_TINYASR_HAS_CUDA=${_tinyasr_has_cuda})
    endif()

    # Reuse existing serving HTTP/JSON targets if already defined, else build locally.
    if(NOT TARGET strix_serve_json)
        add_library(strix_serve_json STATIC "${_strix_tinyasr_root}/src/serve/json.cpp")
        target_include_directories(strix_serve_json PUBLIC "${_strix_tinyasr_root}/include")
        target_compile_features(strix_serve_json PUBLIC cxx_std_20)
    endif()
    if(NOT TARGET strix_serve_http_minimal)
        add_library(strix_serve_http_minimal STATIC "${_strix_tinyasr_root}/src/serve/http_server.cpp")
        target_include_directories(strix_serve_http_minimal PUBLIC "${_strix_tinyasr_root}/include")
        target_compile_features(strix_serve_http_minimal PUBLIC cxx_std_20)
        find_package(Threads REQUIRED)
        target_link_libraries(strix_serve_http_minimal PUBLIC strix_serve_json Threads::Threads)
        if(WIN32)
            target_compile_definitions(strix_serve_http_minimal PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN)
            target_link_libraries(strix_serve_http_minimal PUBLIC ws2_32)
        endif()
    endif()

    # CLI executable: strix-tinyasr-run
    add_executable(strix-tinyasr-run "${_strix_tinyasr_root}/apps/tinyasr_run_main.cpp")
    target_link_libraries(strix-tinyasr-run PRIVATE strix_tinyasr_core)
    target_compile_features(strix-tinyasr-run PRIVATE cxx_std_20)
    target_compile_definitions(strix-tinyasr-run PRIVATE
        STRIX_TINYASR_HAS_CORE=${_tinyasr_has_core}
        STRIX_TINYASR_HAS_HIP=${_tinyasr_has_hip}
        STRIX_TINYASR_HAS_CUDA=${_tinyasr_has_cuda})
    if(_tinyasr_has_hip)
        target_link_libraries(strix-tinyasr-run PRIVATE strix_tinyasr_hip)
    endif()
    if(_tinyasr_has_cuda)
        target_link_libraries(strix-tinyasr-run PRIVATE strix_tinyasr_cuda)
    endif()
    if(COMMAND strix_target_warnings)
        strix_target_warnings(strix-tinyasr-run)
    endif()

    # HTTP server executable: strix-tinyasr-serve
    add_executable(strix-tinyasr-serve "${_strix_tinyasr_root}/apps/tinyasr_serve_main.cpp")
    target_link_libraries(strix-tinyasr-serve PRIVATE strix_tinyasr_core strix_serve_http_minimal strix_serve_json)
    target_compile_features(strix-tinyasr-serve PRIVATE cxx_std_20)
    target_compile_definitions(strix-tinyasr-serve PRIVATE
        STRIX_TINYASR_HAS_CORE=${_tinyasr_has_core}
        STRIX_TINYASR_HAS_HIP=${_tinyasr_has_hip}
        STRIX_TINYASR_HAS_CUDA=${_tinyasr_has_cuda})
    if(_tinyasr_has_hip)
        target_link_libraries(strix-tinyasr-serve PRIVATE strix_tinyasr_hip)
    endif()
    if(_tinyasr_has_cuda)
        target_link_libraries(strix-tinyasr-serve PRIVATE strix_tinyasr_cuda)
    endif()
    if(WIN32)
        target_compile_definitions(strix-tinyasr-serve PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN)
    endif()
    if(COMMAND strix_target_warnings)
        strix_target_warnings(strix-tinyasr-serve)
    endif()

    # CTest targets
    if(BUILD_TESTING)
        add_test(NAME strix-tinyasr-run-self-test COMMAND strix-tinyasr-run --self-test --format json --timestamps)
        add_test(NAME strix-tinyasr-serve-self-test COMMAND strix-tinyasr-serve --self-test)
        file(GLOB _tinyasr_test_sources CONFIGURE_DEPENDS
            "${_strix_tinyasr_root}/tests/tinyasr_*_tests.cpp")
        foreach(_t_src IN LISTS _tinyasr_test_sources)
            get_filename_component(_t_name "${_t_src}" NAME_WE)
            add_executable("strix-${_t_name}" "${_t_src}")
            target_link_libraries("strix-${_t_name}" PRIVATE strix_tinyasr_core)
            target_compile_features("strix-${_t_name}" PRIVATE cxx_std_20)
            add_test(NAME "strix-${_t_name}" COMMAND "strix-${_t_name}")
        endforeach()
    endif()
endif()
