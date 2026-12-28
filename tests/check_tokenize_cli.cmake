# Verify strix-tokenize CLI argument parsing (exit codes and diagnostics).
execute_process(COMMAND "${TOKENIZE}" --help
    RESULT_VARIABLE status OUTPUT_VARIABLE output ERROR_VARIABLE error)
if(NOT "${status}" STREQUAL "0" OR NOT output MATCHES "--sep comma\\|space")
    message(FATAL_ERROR "--help: expected status 0 with usage, got ${status}: ${output} / ${error}")
endif()

function(expect_bad_sep)
    execute_process(COMMAND "${TOKENIZE}" ${ARGN}
        RESULT_VARIABLE status OUTPUT_VARIABLE output ERROR_VARIABLE error)
    if(NOT "${status}" STREQUAL "2" OR NOT error MATCHES "strix-tokenize: --sep expects comma or space")
        message(FATAL_ERROR "${ARGN}: expected exit 2 with '--sep expects comma or space', got ${status}: ${error}")
    endif()
endfunction()

expect_bad_sep(dummy.gguf encode dummy.txt --sep)
expect_bad_sep(dummy.gguf plain dummy.txt --sep)
expect_bad_sep(dummy.gguf encode dummy.txt --sep tab)
expect_bad_sep(dummy.gguf encode dummy.txt --sep=)
expect_bad_sep(dummy.gguf encode dummy.txt --sep=tab)
