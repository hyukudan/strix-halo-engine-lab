# Dynamic Coordinator PR-4a: shared-core prefill/decode disaggregation handoff binding
# strix::pair::prefill_decode::{send, receive} (Order::layers, pre-prefill landing lease,
# non-blocking retry -> local fallback, Request::id deduplication, fail-closed numeric_identity).
strix_servespec_serve_sources(src/serve/prefill_decode_handoff.cpp)
strix_servespec_host_test(NAME strix-prefill-decode-handoff-tests
    SOURCES tests/prefill_decode_handoff_tests.cpp
    LIBS strix_serve Threads::Threads
    TIMEOUT 60)
