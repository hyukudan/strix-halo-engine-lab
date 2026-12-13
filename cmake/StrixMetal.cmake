option(STRIX_BACKEND_METAL "Build the macOS Metal reference operators" OFF)
include("${CMAKE_CURRENT_LIST_DIR}/StrixGpuPort.cmake")
if(STRIX_BACKEND_METAL AND NOT CMAKE_SYSTEM_NAME STREQUAL "Darwin")
    message(FATAL_ERROR "The Metal reference scaffold requires macOS")
endif()
if(NOT STRIX_BACKEND_METAL AND NOT BUILD_TESTING)
    return()
endif()

set(_metal_dir "${PROJECT_SOURCE_DIR}/src/metal/core")
set(_metal_embed "${CMAKE_CURRENT_LIST_DIR}/StrixGpuPortShader.cmake")
set(_metal_rms "${_metal_dir}/rms_norm.metal")
set(_metal_dense "${_metal_dir}/dense.metal")
set(_metal_headers "")
foreach(_op rms dense)
    set(_header "${CMAKE_CURRENT_BINARY_DIR}/strix_metal_${_op}_shader.hpp")
    set(_mode msl)
    if(_op STREQUAL "dense")
        set(_mode msl_dense)
    endif()
    add_custom_command(OUTPUT "${_header}"
        COMMAND "${CMAKE_COMMAND}" "-DMODE=${_mode}" "-DINPUT=${_metal_${_op}}" "-DOUTPUT=${_header}"
            -P "${_metal_embed}"
        DEPENDS "${_metal_${_op}}" "${_metal_embed}" VERBATIM)
    list(APPEND _metal_headers "${_header}")
endforeach()
add_custom_target(strix-metal-sources DEPENDS ${_metal_headers})

# The same admission, resource ownership and dispatch planner run on any host.
add_library(strix_metal_runtime STATIC src/metal/core/runtime.cpp src/metal/core/bindings.cpp)
target_link_libraries(strix_metal_runtime PUBLIC strix_gpu_port)
strix_target_warnings(strix_metal_runtime)

function(strix_metal_test_flags target)
    strix_target_warnings(${target})
    if(MSVC)
        target_compile_options(${target} PRIVATE /fp:strict)
    else()
        target_compile_options(${target} PRIVATE -fno-fast-math -ffp-contract=off)
    endif()
endfunction()

if(BUILD_TESTING)
    set(_host_kernels "${CMAKE_CURRENT_BINARY_DIR}/strix_metal_test_kernels.inc")
    add_custom_command(OUTPUT "${_host_kernels}"
        COMMAND "${CMAKE_COMMAND}" "-DSOURCE=${_metal_dir}" "-DOUTPUT=${_host_kernels}"
            -P "${PROJECT_SOURCE_DIR}/tests/metal_shader_cpp.cmake"
        DEPENDS "${_metal_rms}" "${_metal_dense}" tests/metal_shader_cpp.cmake VERBATIM)
    add_executable(strix-metal-host-tests tests/metal_host_tests.cpp src/metal/core/backend.cpp "${_host_kernels}")
    target_link_libraries(strix-metal-host-tests PRIVATE strix_metal_runtime)
    target_include_directories(strix-metal-host-tests PRIVATE "${CMAKE_CURRENT_BINARY_DIR}")
    add_dependencies(strix-metal-host-tests strix-metal-sources)
    strix_metal_test_flags(strix-metal-host-tests)
    foreach(_case device bindings resources batch numerics)
        add_test(NAME strix-metal-host-${_case} COMMAND strix-metal-host-tests ${_case})
        set_tests_properties(strix-metal-host-${_case} PROPERTIES LABELS "cpu;backend;metal")
    endforeach()
    add_test(NAME strix-metal-shader-contract
        COMMAND "${CMAKE_COMMAND}" "-DSOURCE=${_metal_dir}" "-DEMBED=${_metal_embed}"
            "-DWORK=${CMAKE_CURRENT_BINARY_DIR}/metal-contract" -P "${PROJECT_SOURCE_DIR}/tests/metal_shader_contract.cmake")
    set_tests_properties(strix-metal-shader-contract PROPERTIES LABELS "cpu;backend;metal")
endif()

if(NOT STRIX_BACKEND_METAL)
    return()
endif()
enable_language(OBJCXX)
find_library(STRIX_METAL_FRAMEWORK Metal REQUIRED)
find_library(STRIX_FOUNDATION_FRAMEWORK Foundation REQUIRED)
add_library(strix_metal_core STATIC src/metal/core/backend.cpp src/metal/core/backend_metal.mm)
add_dependencies(strix_metal_core strix-metal-sources)
set_target_properties(strix_metal_core PROPERTIES OBJCXX_STANDARD 20 OBJCXX_STANDARD_REQUIRED ON OBJCXX_EXTENSIONS OFF)
target_link_libraries(strix_metal_core PUBLIC strix_metal_runtime
    PRIVATE "${STRIX_METAL_FRAMEWORK}" "${STRIX_FOUNDATION_FRAMEWORK}")
target_include_directories(strix_metal_core PRIVATE "${CMAKE_CURRENT_BINARY_DIR}")
target_compile_options(strix_metal_core PRIVATE $<$<COMPILE_LANGUAGE:OBJCXX>:-fobjc-arc>)
target_compile_definitions(strix_metal_core PRIVATE STRIX_HAVE_METAL=1)
strix_target_warnings(strix_metal_core)

option(STRIX_METAL_BUILD_METALLIB "Also compile and bundle the offline Metal operator library" OFF)
if(STRIX_METAL_BUILD_METALLIB)
    find_program(STRIX_XCRUN xcrun REQUIRED)
    set(_library "${CMAKE_CURRENT_BINARY_DIR}/strix-metal-v1.metallib")
    set(_binary_header "${CMAKE_CURRENT_BINARY_DIR}/strix_metal_library.hpp")
    set(_airs "")
    foreach(_op rms dense)
        set(_air "${CMAKE_CURRENT_BINARY_DIR}/strix_${_op}.air")
        add_custom_command(OUTPUT "${_air}"
            COMMAND "${STRIX_XCRUN}" -sdk macosx metal -std=macos-metal2.3 -fno-fast-math -ffp-contract=off
                -Werror -c "${_metal_${_op}}" -o "${_air}"
            DEPENDS "${_metal_${_op}}" VERBATIM)
        list(APPEND _airs "${_air}")
    endforeach()
    add_custom_command(OUTPUT "${_library}"
        COMMAND "${STRIX_XCRUN}" -sdk macosx metallib ${_airs} -o "${_library}"
        DEPENDS ${_airs} VERBATIM)
    set(_checksum "${_library}.sha256")
    add_custom_command(OUTPUT "${_binary_header}" "${_checksum}"
        COMMAND "${CMAKE_COMMAND}" -DMODE=metallib "-DINPUT=${_library}" "-DOUTPUT=${_binary_header}"
            "-DCHECKSUM=${_checksum}" -P "${_metal_embed}"
        DEPENDS "${_library}" "${_metal_embed}" VERBATIM)
    target_sources(strix_metal_core PRIVATE "${_binary_header}")
    target_compile_definitions(strix_metal_core PRIVATE STRIX_HAVE_METALLIB=1)
    install(FILES "${_library}" "${_checksum}" DESTINATION share/strix/metal COMPONENT metal)
endif()

if(BUILD_TESTING)
    option(STRIX_METAL_REQUIRE_DEVICE "Require a native Metal dispatch in CTest" OFF)
    add_executable(strix-metal-native-tests tests/metal_native_tests.cpp)
    target_link_libraries(strix-metal-native-tests PRIVATE strix_metal_core)
    strix_metal_test_flags(strix-metal-native-tests)
    if(STRIX_METAL_BUILD_METALLIB)
        target_compile_definitions(strix-metal-native-tests PRIVATE STRIX_TEST_METALLIB=1)
    endif()
    add_test(NAME strix-metal-native COMMAND strix-metal-native-tests)
    set_tests_properties(strix-metal-native PROPERTIES LABELS "backend;metal;device")
    if(NOT STRIX_METAL_REQUIRE_DEVICE)
        set_tests_properties(strix-metal-native PROPERTIES SKIP_RETURN_CODE 77)
    endif()
endif()
