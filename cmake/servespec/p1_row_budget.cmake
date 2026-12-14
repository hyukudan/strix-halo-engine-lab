# The MTP controller needs the planner in the core archive. Share its object
# with the host fixture without pulling the serving graph into the test.
if(TARGET strix_core OR TARGET strix_serve)
    add_library(strix_row_budget OBJECT "${CMAKE_SOURCE_DIR}/src/serve/row_budget.cpp")
    target_include_directories(strix_row_budget PRIVATE "${CMAKE_SOURCE_DIR}/include")
    target_compile_features(strix_row_budget PRIVATE cxx_std_20)
    strix_target_warnings(strix_row_budget)
    if(TARGET strix_core)
        target_sources(strix_core PRIVATE $<TARGET_OBJECTS:strix_row_budget>)
    else()
        target_sources(strix_serve PRIVATE $<TARGET_OBJECTS:strix_row_budget>)
    endif()
endif()
if(TARGET strix_serve)
    strix_servespec_host_test(NAME strix-row-budget-tests
        SOURCES tests/row_budget_tests.cpp
        LIBS strix_row_budget)
endif()

strix_servespec_host_test(NAME strix-resident-lane-pool-tests
    SOURCES tests/serve/resident_lane_pool_tests.cpp
    LIBS strix_serve Threads::Threads)
