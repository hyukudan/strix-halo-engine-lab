# DeepSeek V4.1 served through the shared multi-request decoder (strix-deepseek41-serve --cohort,
# src/deepseek41/serve/ds41_cohort.hpp): the serve binary binds the shared HTTP session owner of the cohort and its
# shared KV home; the host test runs the adapter over a fake engine (each request's ids == its solo run, mixed verify
# windows commit through the engine's rollback, restored follow-ups prefill only their new rows).
if(TARGET strix_ds41_serve_entry AND TARGET strix_cohort_session)
    target_link_libraries(strix_ds41_serve_entry PRIVATE strix_cohort_session)
endif()
strix_servespec_host_test(NAME strix-deepseek41-cohort-tests
    SOURCES tests/deepseek41_cohort_tests.cpp
    LIBS strix_cohort_session strix_serve strix_ds41_dspark)
if(TARGET strix-deepseek41-cohort-tests)
    target_include_directories(strix-deepseek41-cohort-tests PRIVATE "${CMAKE_SOURCE_DIR}/src")
endif()
if(TARGET strix-deepseek41-cohort-tests AND CMAKE_SYSTEM_NAME STREQUAL "Linux")
    target_sources(strix-deepseek41-cohort-tests PRIVATE src/dist_host_transport.cpp src/dist_communicator.cpp)
    target_include_directories(strix-deepseek41-cohort-tests PRIVATE tests/stubs/dist_communicator src)
    target_compile_definitions(strix-deepseek41-cohort-tests PRIVATE STRIX_DS41_TEST_PAIR)
endif()

strix_servespec_host_test(NAME strix-deepseek41-copy15-tests
    SOURCES tests/deepseek41_copy15_tests.cpp
    LIBS strix_spec)
if(TARGET strix-deepseek41-copy15-tests)
    target_include_directories(strix-deepseek41-copy15-tests PRIVATE "${CMAKE_SOURCE_DIR}/src")
endif()
