include_guard(GLOBAL)

# Call after enable_language(HIP), which also imports an environment-provided
# compiler launcher. The node preset supplies ccache directly.
function(strix_guard_hip_ccache)
    set(launcher ${CMAKE_HIP_COMPILER_LAUNCHER})
    list(LENGTH launcher count)
    if(NOT count EQUAL 1)
        return()
    endif()
    cmake_path(GET launcher FILENAME name)
    if(NOT name MATCHES "^ccache([.]exe)?$")
        return()
    endif()
    execute_process(COMMAND "${launcher}" --version OUTPUT_VARIABLE version
        RESULT_VARIABLE status ERROR_QUIET)
    string(REGEX MATCH "ccache version ([0-9]+[.][0-9]+([.][0-9]+)?)" version_match "${version}")
    if(NOT status STREQUAL "0" OR version_match STREQUAL "" OR CMAKE_MATCH_1 VERSION_LESS "4.4")
        message(STATUS "HIP compiler caching requires ccache 4.4 or newer for cache namespaces")
        set(CMAKE_HIP_COMPILER_LAUNCHER "" PARENT_SCOPE)
        return()
    endif()
    find_package(Python3 3.9 REQUIRED COMPONENTS Interpreter)
    set(CMAKE_HIP_COMPILER_LAUNCHER
        "${Python3_EXECUTABLE};${CMAKE_CURRENT_FUNCTION_LIST_DIR}/../tools/build/hip_ccache.py;${launcher}"
        PARENT_SCOPE)
endfunction()
