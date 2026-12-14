#pragma once

#include <cstdint>

namespace strix::serve {

enum class CacheRetention : std::uint8_t { server_policy, retain, no_store };

struct CacheCapture {
    bool scheduled;
    bool publish;
};

// The scheduling decision may affect arithmetic. Keep it separate from
// permission to expose the resulting state to another request.
class CacheWrites {
public:
    explicit constexpr CacheWrites(CacheRetention policy) : allowed_(policy != CacheRetention::no_store) {}
    [[nodiscard]] constexpr bool allowed() const noexcept { return allowed_; }
    [[nodiscard]] constexpr CacheCapture capture(bool admitted) const noexcept {
        return {admitted, admitted && allowed_};
    }
    [[nodiscard]] constexpr std::uint64_t bit(std::uint32_t index) const noexcept {
        return allowed_ && index < 64U ? std::uint64_t{1} << index : 0U;
    }
    [[nodiscard]] static constexpr std::uint32_t boundaries(std::uint32_t pending, std::uint32_t permitted,
                                                              std::uint32_t sampled) noexcept {
        return pending & permitted & ~sampled;
    }
    [[nodiscard]] static constexpr CacheWrites from_mask(std::uint64_t mask, std::uint32_t index) noexcept {
        return CacheWrites{index < 64U && ((mask >> index) & 1U) != 0U ? CacheRetention::retain : CacheRetention::no_store};
    }
private:
    bool allowed_;
};

// A named session can be read from either tier. A disk restore normally
// promotes the checkpoint. A no-store request may only read the parent.
template<class Store, class Key, class Exchange>
[[nodiscard]] auto restore_cached_session(Store& store, const Key& id, bool disk,
                                          const Exchange& exchange, CacheWrites writes) {
    auto state = store.resume(id, disk, exchange);
    if (disk && writes.allowed()) store.capture(state, exchange);
    return state;
}

// A lane home without per-entry producer tags can only hold the default
// route. A long request may be cut at a shorter, route-changing boundary.
struct PrefixCompatibility {
    std::uint64_t first_variable_row = 0;  // 0 means no length-dependent route

    [[nodiscard]] constexpr bool accepts(std::uint64_t rows, std::uint32_t route) const noexcept {
        return route == 0U && (first_variable_row == 0U || rows < first_variable_row);
    }
    template<class Request>
    void constrain(Request& request, std::uint32_t route) const noexcept {
        if (!accepts(request.prompt.size(), route))
            request.reuse = request.retain = request.retain_resident_reply = false;
    }
};

}  // namespace strix::serve
