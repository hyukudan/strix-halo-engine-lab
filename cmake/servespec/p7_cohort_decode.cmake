# Shared multi-request decoder (join / leave at step boundaries, plan_rows + StepPlanner, context drafts) and its
# host test over a fake engine (each request's ids == its solo run).
strix_servespec_serve_sources(src/serve/cohort_decode.cpp src/spec/lane/lane_speculation.cpp)
if(TARGET strix_core)
    add_library(strix_cohort_passes STATIC "${CMAKE_SOURCE_DIR}/src/serve/cohort_passes.cpp")
    target_include_directories(strix_cohort_passes PUBLIC "${CMAKE_SOURCE_DIR}/include")
    target_compile_features(strix_cohort_passes PUBLIC cxx_std_20)
    strix_target_warnings(strix_cohort_passes)
    target_link_libraries(strix_core PUBLIC strix_cohort_passes)
endif()
if(TARGET strix_session_runtime)
    add_library(strix_cohort_session STATIC src/serve/cohort_session.cpp src/serve/cohort_lane_store.cpp
        src/serve/cohort_session_cli.cpp)
    target_link_libraries(strix_cohort_session PUBLIC strix_session_runtime)
    if(TARGET strix_state_cache)  # session/checkpoint_io (the home's disk tier)
        target_link_libraries(strix_cohort_session PUBLIC strix_state_cache)
    endif()
    strix_target_warnings(strix_cohort_session)
    strix_servespec_host_test(NAME strix-cohort-session-tests
        SOURCES tests/cohort_session_tests.cpp
        LIBS strix_cohort_session)
    strix_servespec_host_test(NAME strix-cohort-selection-tests
        SOURCES tests/cohort_selection_tests.cpp
        LIBS strix_cohort_session)
    # Shared KV home (CohortLaneStore) over a fake lane-state engine: restored / checkpointed / named-turn requests emit
    # the ids of their cold solo run, declined and throwing restores, no home = the round-1 backend calls.
    strix_servespec_host_test(NAME strix-cohort-lane-store-tests
        SOURCES tests/cohort_lane_store_tests.cpp
        LIBS strix_cohort_session strix_serve)
    if(WIN32 AND TARGET strix-cohort-lane-store-tests)
        target_link_libraries(strix-cohort-lane-store-tests PRIVATE ws2_32)
    endif()
endif()
strix_servespec_host_test(NAME strix-cohort-decode-tests
    SOURCES tests/cohort_decode_tests.cpp
    LIBS strix_serve)
# Round class price (post-draft priced rounds): the depth class is priced before drafting, every drafted row is
# verified, prose keeps one draft per lane without probes, code takes the joint class, ids == solo.
strix_servespec_host_test(NAME strix-cohort-round-class-tests
    SOURCES tests/cohort_round_class_tests.cpp
    LIBS strix_serve)
# Stepped prompts: bounded pieces over a whole-prompt prefill task run the whole call's units in order.
strix_servespec_host_test(NAME strix-stepped-prompt-tests
    SOURCES tests/stepped_prompt_tests.cpp
    LIBS strix_serve)
# Prompt windows (one token budget per step: running rows first, waiting prompts fill the same verify forward as
# kept windows): pure policy plus a fake engine, ids == solo, running lanes advance on every step.
strix_servespec_host_test(NAME strix-mixed-prompt-windows-tests
    SOURCES tests/mixed_prompt_windows_tests.cpp
    LIBS strix_serve)
strix_servespec_host_test(NAME strix-cohort-allocation-tests
    SOURCES tests/cohort_allocation_tests.cpp
    LIBS strix_serve)
# Cohort pass plan (balanced passes of at most a backend row cap): coverage, order, cap and no one-row pass.
strix_servespec_host_test(NAME strix-cohort-passes-tests
    SOURCES tests/cohort_passes_tests.cpp
    LIBS strix_cohort_passes)
strix_servespec_host_test(NAME strix-fixed-kv-cohort-tests
    SOURCES tests/fixed_kv_cohort_tests.cpp
    LIBS strix_serve)
# Lagged staging (STRIX_SPEC_LAGGED_COMMIT): round N+1 on the lag slot over round N, committed rows == synchronous.
strix_servespec_host_test(NAME strix-fixed-kv-cohort-lag-tests
    SOURCES tests/fixed_kv_cohort_lag_tests.cpp
    LIBS strix_serve)
# Drafter input ring (STRIX_SPEC_LAGGED_COMMIT): device-ring inputs == the host's finish_resident_inputs, bitwise.
strix_servespec_host_test(NAME strix-draft-input-ring-tests
    SOURCES tests/draft_input_ring_tests.cpp)
# Device-planned lagged round (STRIX_SPEC_LAGGED_COMMIT): ApplyDraftRingRows' table == the host-built N+1 inputs.
strix_servespec_host_test(NAME strix-draft-ring-apply-tests
    SOURCES tests/draft_ring_apply_tests.cpp)
# Shared slot-window contract of the FixedKvCohort decoders (DeepSeek, GLM, MiniMax): one copy of the checks.
strix_servespec_host_test(NAME strix-slot-windows-tests
    SOURCES tests/slot_windows_tests.cpp)
# Optional CohortBackend hooks (device drafts, retained prefixes, grouped prompts, per-lane selection) over a fake
# engine: every request's ids == its solo run under its selection policy.
strix_servespec_host_test(NAME strix-cohort-lane-hooks-tests
    SOURCES tests/cohort_lane_hooks_tests.cpp
    LIBS strix_serve)
# Conversation lane home (lane checkpoints and the paged prefix home): a failed capture stores nothing and evicts
# nothing (capture first, room second).
strix_servespec_host_test(NAME strix-conversation-lane-cache-tests
    SOURCES tests/conversation_lane_cache_tests.cpp
    LIBS strix_serve)
# Prompt rows inside the decode forward (CohortBackend::forward_prompt_rows / verify_with_prompts) over a fake engine:
# ids == solo with the hook on or off, rows within the backend's limits, short prompts take no pass of their own.
strix_servespec_host_test(NAME strix-cohort-forward-prompts-tests
    SOURCES tests/cohort_forward_prompts_tests.cpp
    LIBS strix_serve)
if(TARGET strix-cohort-forward-prompts-tests)
    add_test(NAME strix-cohort-phase-receipt-tests COMMAND strix-cohort-forward-prompts-tests --phase-receipt)
    set_tests_properties(strix-cohort-phase-receipt-tests PROPERTIES
        TIMEOUT 60
        ENVIRONMENT "STRIX_SERVE_RECEIPT=1"
        FAIL_REGULAR_EXPRESSION "FAIL:"
        PASS_REGULAR_EXPRESSION "verify_ms=10[.]000000 host_ms=3[0-9][0-9][0-9][.][0-9]+ ms=3[0-9][0-9][0-9][.][0-9]+ prompt=1")
endif()
if(TARGET strix_backend_cpu)
    strix_servespec_host_test(NAME strix-mixed-forward-reference-tests
        SOURCES tests/mixed_forward_reference_tests.cpp
        LIBS strix_serve strix_backend_cpu)
endif()
# Lone-lane speculation (CohortConfig::lane_speculation) over a fake engine, a fake model drafter and a virtual clock:
# the lane's decisions and ids == the command line's block continuation; hand-over at step boundaries, ids == solo.
strix_servespec_host_test(NAME strix-cohort-lane-speculation-tests
    SOURCES tests/cohort_lane_speculation_tests.cpp
    LIBS strix_serve)
if(TARGET strix-cohort-lane-speculation-tests)
    add_test(NAME strix-adaptive-draft-cohort-tests COMMAND strix-cohort-lane-speculation-tests --adaptive-draft)
    add_test(NAME strix-adaptive-table-cohort-tests COMMAND strix-cohort-lane-speculation-tests --adaptive-table)
endif()
# Composed full-depth speculative round switch (STRIX_SERVE_FIXED_ROUND): resolution, receipt, implied defaults.
strix_servespec_host_test(NAME strix-fixed-spec-round-tests
    SOURCES tests/serve/fixed_spec_round_tests.cpp
    LIBS strix_serve)
# Fixed served depth switch (STRIX_SERVE_FIXED_DEPTH): K for every live lane, structural caps only, receipt.
strix_servespec_host_test(NAME strix-fixed-serve-depth-tests
    SOURCES tests/serve/fixed_serve_depth_tests.cpp
    LIBS strix_serve)
# Tail rounds of the fixed depth (STRIX_SERVE_TAIL_DEPTH): one depth per round from lane acceptance and measured walls;
# busy-window steady / tail / wall receipt fields.
strix_servespec_host_test(NAME strix-tail-round-depth-tests
    SOURCES tests/serve/tail_round_depth_tests.cpp
    LIBS strix_serve)
# Chained served round (STRIX_SERVE_ROUND_CHAIN, default off): the settled fixed-depth round carries its successor draft.
strix_servespec_host_test(NAME strix-round-chain-tests
    SOURCES tests/serve/round_chain_tests.cpp
    LIBS strix_serve)
# Wide mixed verify graphs (STRIX_SERVE_WIDE_MIXED_GRAPHS, default off): verify-kind passes above the verify rows get a
# padded class up to the pass budget; off keeps the incumbent clamp.
strix_servespec_host_test(NAME strix-wide-mixed-graph-tests
    SOURCES tests/serve/wide_mixed_graph_tests.cpp
    LIBS strix_serve)
