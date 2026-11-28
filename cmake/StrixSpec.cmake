# Shared lookup, drafting, verification and per-regime arm selection for host and device front ends.
include("${CMAKE_CURRENT_LIST_DIR}/StrixTokenSampling.cmake")
if(TARGET strix_spec)
    return()
endif()

add_library(strix_lookup STATIC "${CMAKE_CURRENT_LIST_DIR}/../src/lookup/index.cpp")
target_include_directories(strix_lookup PUBLIC "${CMAKE_CURRENT_LIST_DIR}/../include")
target_compile_features(strix_lookup PUBLIC cxx_std_20)

add_library(strix_spec STATIC
    "${CMAKE_CURRENT_LIST_DIR}/../src/spec/drafting.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/../src/spec/block_drafter.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/../src/spec/draft_rows.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/../src/spec/block_parallel.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/../src/spec/row_rule.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/../src/spec/draft_reference.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/../src/spec/arm_selector.cpp")
target_include_directories(strix_spec PRIVATE "${CMAKE_CURRENT_LIST_DIR}/../src")
target_link_libraries(strix_spec PUBLIC strix_lookup strix_token_sampling)
if(COMMAND strix_target_warnings)
    strix_target_warnings(strix_lookup)
    strix_target_warnings(strix_spec)
endif()
