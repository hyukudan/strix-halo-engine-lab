include_guard(DIRECTORY)

# Only unversioned Interpreter requests use this shortcut. Keep this a normal
# directory variable: each configure, including one in a new venv, starts fresh.
function(_strix_python_search_key output)
    string(CONCAT context
        "${Python3_ROOT_DIR}|$ENV{Python3_ROOT_DIR}|${Python3_DIR}|${CMAKE_MODULE_PATH}|"
        "${CMAKE_PREFIX_PATH}|$ENV{CMAKE_PREFIX_PATH}|${CMAKE_PROGRAM_PATH}|${CMAKE_FIND_ROOT_PATH}|"
        "${CMAKE_FIND_ROOT_PATH_MODE_PROGRAM}|${CMAKE_FIND_PACKAGE_PREFER_CONFIG}|${CMAKE_SYSROOT}|"
        "${Python3_FIND_STRATEGY}|${Python3_FIND_REGISTRY}|${Python3_FIND_FRAMEWORK}|${Python3_FIND_ABI}|"
        "${Python3_FIND_IMPLEMENTATIONS}|${Python3_FIND_VIRTUALENV}|${Python3_FIND_UNVERSIONED_NAMES}|"
        "$ENV{VIRTUAL_ENV}|$ENV{CONDA_PREFIX}|$ENV{PATH}")
    string(SHA256 key "${context}")
    set(${output} "${key}" PARENT_SCOPE)
endfunction()

# A macro keeps FindPython3's result variables and imported target in the
# caller's scope. A failed optional lookup must never satisfy a required one.
macro(strix_find_python_interpreter)
    _strix_python_search_key(_strix_python_key)
    set(_strix_python_location "")
    if(Python3_FOUND AND Python3_Interpreter_FOUND AND TARGET Python3::Interpreter)
        get_target_property(_strix_python_location Python3::Interpreter IMPORTED_LOCATION)
    endif()
    if(CMAKE_DISABLE_FIND_PACKAGE_Python3 OR NOT _strix_python_location
       OR NOT _strix_python_location STREQUAL Python3_EXECUTABLE
       OR NOT EXISTS "${Python3_EXECUTABLE}" OR NOT _strix_python_key STREQUAL _strix_python_found_key)
        find_package(Python3 ${ARGN} COMPONENTS Interpreter)
        if(Python3_FOUND AND Python3_Interpreter_FOUND)
            _strix_python_search_key(_strix_python_found_key)
        else()
            unset(_strix_python_found_key)
        endif()
    endif()
    unset(_strix_python_location)
    unset(_strix_python_key)
endmacro()
