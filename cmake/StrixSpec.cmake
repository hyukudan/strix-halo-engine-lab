# Shared lookup, drafting, verification and per-regime arm selection for host and device front ends.
include("${CMAKE_CURRENT_LIST_DIR}/StrixTokenSampling.cmake")
if(TARGET strix_spec)
    return()
endif()

add_library(strix_lookup STATIC "${CMAKE_CURRENT_LIST_DIR}/../src/spec/lookup/index.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/../src/spec/lookup/suffix_automaton.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/../src/spec/lookup/consensus_copy.cpp")
target_include_directories(strix_lookup PUBLIC "${CMAKE_CURRENT_LIST_DIR}/../include")
target_compile_features(strix_lookup PUBLIC cxx_std_20)

add_library(strix_spec STATIC
    "${CMAKE_CURRENT_LIST_DIR}/../src/spec/hybrid_arbiter.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/../src/spec/marginal_miss_cutter.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/../src/spec/selector/drafting.cpp" "${CMAKE_CURRENT_LIST_DIR}/../src/spec/lookup/context_proposer.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/../src/spec/block/block_drafter.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/../src/spec/lookup/mtp_context_draft.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/../src/spec/draft/draft_rows.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/../src/spec/block/block_chain.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/../src/spec/block/block_parallel.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/../src/spec/verify/row_rule.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/../src/spec/draft/draft_reference.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/../src/spec/selector/arm_selector.cpp")
target_include_directories(strix_spec PRIVATE "${CMAKE_CURRENT_LIST_DIR}/../src")
target_link_libraries(strix_spec PUBLIC strix_lookup strix_token_sampling)
if(COMMAND strix_target_warnings)
    strix_target_warnings(strix_lookup)
    strix_target_warnings(strix_spec)
endif()
