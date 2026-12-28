# Included after vise2e_media.cmake (name order), which defines strix_vision_api_media.
strix_servespec_host_test(NAME minimax-vision
    SOURCES tests/minimax_vision_tests.cpp src/session/embed_rows.cpp
    LIBS strix_minimax_vision strix_vision_api_media)
if(TARGET minimax-vision)
    target_include_directories(minimax-vision PRIVATE "${CMAKE_SOURCE_DIR}/src")
    target_compile_definitions(minimax-vision PRIVATE
        "STRIX_VISION_FIXTURE_DIR=\"${CMAKE_SOURCE_DIR}/tests/vision/fixtures\"")
    if(NOT MSVC)
        target_compile_options(minimax-vision PRIVATE -ffp-contract=off -fno-fast-math)
    endif()
    set_tests_properties(minimax-vision PROPERTIES LABELS "cpu;minimax;vision")
endif()
