#include "strix/models/nemochonk/nano_launch_defaults.hpp"

#include <cassert>

using namespace strix::nemochonk::nano_launch;

template<class F>
void rejects(F fn) {
    try {
        fn();
    } catch (const std::invalid_argument&) {
        return;
    }
    throw std::logic_error("expected invalid_argument");
}

int main() {
    constexpr auto hip = Backend::hip;
    constexpr auto cuda = Backend::cuda;
    constexpr auto gib = 1ULL << 30;
    static_assert(prefill_chunk(hip, 1, 8192, 5*gib-1, false, 0) == 2048);
    static_assert(prefill_chunk(hip, 1, 8192, 5*gib, false, 0) == 4096);
    static_assert(prefill_chunk(hip, 2, 8192, 16*gib, false, 0) == 2048);
    static_assert(prefill_chunk(cuda, 1, 8192, 12*gib-1, false, 0) == 2048);
    static_assert(prefill_chunk(cuda, 1, 8192, 12*gib, false, 0) == 8192);
    static_assert(prefill_chunk(cuda, 1, 3000, 12*gib, false, 0) == 3000);
    static_assert(prefill_chunk(hip, 1, 0, 0, false, 0) == 1);
    static_assert(prefill_chunk(hip, 1, 128, 0, true, 512) == 512);
    static_assert(prefill_chunk(hip, 1, 128, 5*gib, true, 0) == 1);

    for (auto tier : {"exact", "fast", "turbo"}) {
        const auto defaults = mtp_defaults(tier, 1, false, false, 0);
        assert(defaults.discover && defaults.depth_if_loaded == 1);
        assert(!mtp_defaults(tier, 2, false, false, 0).discover);
        assert(!mtp_defaults(tier, 1, true, false, 0).discover);
        assert(!mtp_defaults(tier, 1, false, true, 0).discover);
        assert(mtp_defaults(tier, 1, false, true, 3).depth_if_loaded == 3);
    }
    validate_drafts("fast", 1, 5);
    validate_drafts("exact", 8, 0);
    validate_drafts("exact", 4, 1);
    rejects([] { validate_drafts("exact", 9, 0); });
    rejects([] { validate_drafts("exact", 5, 1); });
    rejects([] { validate_drafts("fast", 2, 2); });
    rejects([] { validate_drafts("turbo", 1, 6); });

    assert(split_kv("fast", nullptr, false));
    assert(split_kv("turbo", "", true));
    assert(!split_kv("exact", nullptr, false));
    for (auto flag : {"off", "0", "false"}) assert(!split_kv("fast", flag, false));
    for (auto flag : {"on", "1", "true"}) rejects([=] { split_kv("exact", flag, false); });
    rejects([] { split_kv("exact", "off", true); });
    rejects([] { split_kv("fast", "yes", false); });
}
