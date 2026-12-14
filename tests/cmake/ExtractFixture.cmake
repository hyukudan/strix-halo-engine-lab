# Extract the production slices on every configure, including all validation
# in the original script. Publish only changed bytes. The Python scripts take
# an output directory last. The exact-byte owner probes use -DOUTPUT instead.
function(strix_extract_fixture output script)
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${script}")
    set(stage "${CMAKE_CURRENT_BINARY_DIR}/CMakeFiles/strix-fixture")
    file(MAKE_DIRECTORY "${stage}")
    # A previous interrupted extraction may have left unvalidated output.
    file(GLOB_RECURSE partial "${stage}/*")
    if(partial)
        file(REMOVE ${partial})
    endif()
    if(script MATCHES "\\.cmake$")
        execute_process(COMMAND "${CMAKE_COMMAND}" "-DPYTHON=${Python3_EXECUTABLE}"
            ${ARGN} "-DOUTPUT=${stage}" -P "${script}" COMMAND_ERROR_IS_FATAL ANY)
    else()
        execute_process(COMMAND "${Python3_EXECUTABLE}" "${script}" ${ARGN} "${stage}"
            COMMAND_ERROR_IS_FATAL ANY)
    endif()
    file(GLOB_RECURSE files RELATIVE "${stage}" "${stage}/*")
    if(NOT files)
        message(FATAL_ERROR "${script} produced no fixture files")
    endif()
    foreach(file IN LISTS files)
        get_filename_component(dir "${output}/${file}" DIRECTORY)
        file(MAKE_DIRECTORY "${dir}")
        if(CMAKE_VERSION VERSION_LESS 3.21)
            execute_process(COMMAND "${CMAKE_COMMAND}" -E copy_if_different
                "${stage}/${file}" "${output}/${file}" COMMAND_ERROR_IS_FATAL ANY)
        else()
            file(COPY_FILE "${stage}/${file}" "${output}/${file}" ONLY_IF_DIFFERENT)
        endif()
        file(REMOVE "${stage}/${file}")
    endforeach()
endfunction()
