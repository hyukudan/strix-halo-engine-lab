# MiniMax served decode on the shared multi-request decoder (opt-in route, STRIX_MM_SERVE_COHORT=1 on both ranks):
# the serve library binds the shared cohort session, and the adapter's host test runs the pair over an in-process
# exchange (every request's ids == its solo run; rank 1's engine makes rank 0's calls in order).
if(TARGET strix_minimax_session_service AND TARGET strix_cohort_session)
    target_link_libraries(strix_minimax_session_service PUBLIC strix_cohort_session)
endif()
strix_servespec_host_test(NAME strix-minimax-cohort-tests
    SOURCES tests/minimax_cohort_tests.cpp
    LIBS strix_cohort_session strix_serve Threads::Threads)
if(TARGET strix-minimax-cohort-tests)
    target_include_directories(strix-minimax-cohort-tests PRIVATE "${CMAKE_SOURCE_DIR}/src")
    set_tests_properties(strix-minimax-cohort-tests PROPERTIES LABELS "cpu;minimax;serve")
endif()
