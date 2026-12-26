# Hy4-flash image tower adapter on the shared vision stack (zero model weight edits, text-only path untouched).
if(TARGET strix_vision_encoder AND TARGET strix_vision_preprocess AND TARGET strix_serve AND TARGET strix-weight)
    add_library(strix_hy4_vision STATIC "${CMAKE_SOURCE_DIR}/src/hy4/vision/hy4_vision.cpp")
    target_include_directories(strix_hy4_vision PUBLIC "${CMAKE_SOURCE_DIR}/src")
    target_link_libraries(strix_hy4_vision PUBLIC strix_vision_encoder strix_vision_preprocess strix_serve strix-weight)
    if(NOT MSVC)
        # Rows are cache content: no fused multiply-add in the projector or RMSNorm.
        target_compile_options(strix_hy4_vision PRIVATE -ffp-contract=off -fno-fast-math)
    endif()
    strix_target_warnings(strix_hy4_vision)
endif()

strix_servespec_host_test(NAME hy4-vision
    SOURCES tests/hy4_vision_tests.cpp
    LIBS strix_hy4_vision)
if(TARGET hy4-vision)
    if(NOT MSVC)
        target_compile_options(hy4-vision PRIVATE -ffp-contract=off -fno-fast-math)
    endif()
    set_tests_properties(hy4-vision PROPERTIES LABELS "cpu;hy4;vision")
endif()
