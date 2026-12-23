# Cross-adapter high-resolution and extreme-aspect-ratio size-table host test.
strix_servespec_host_test(NAME vision-size-table
    SOURCES tests/vision_size_table_tests.cpp
    LIBS strix_hy4_vision strix_qwen_vision strix_glm5_vision strix_minimax_vision strix_inkling2_vision)
if(TARGET vision-size-table)
    target_include_directories(vision-size-table PRIVATE "${CMAKE_SOURCE_DIR}/src")
    set_tests_properties(vision-size-table PROPERTIES LABELS "cpu;vision")
endif()
