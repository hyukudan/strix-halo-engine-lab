#pragma once
// DSpark draft domain driven by the shared shortlist head (strix/spec/dflash/shortlist_head.hpp: hot-rare table, miss
// window, fallback decision). Backend-neutral host code; DeepSeek V4.1 binds it today (DeviceDrafter,
// STRIX_DS41_DSPARK_SHORTLIST), any DSpark drafter whose head reads a domain of [core ids | packed extra rows] reuses it.
//
// Domain of a shortlist pass: core = ids [0, static_rows) read in place from the target's head, then the extras, a packed
// image of gathered head rows: [control ids (the declared ranges, always scored) | dynamic slot ids]. Extra index of
// dynamic slot s = control_rows + s. The table fills its slots in order, so the occupied slots are always [0, size) and
// the extras list is contiguous; a full table rewrites a slot in place (second chance) and the device image rewrites
// that one extra row.
//
// Feed (one stream per domain): ids reported before the first decided pass are prompt context (observed, no miss
// counted); after it they are the target's committed ids, each scored against the head as it stood, then observed.
// Every feed is drained at once into domain edits (append at index == size, or rewrite at index < size) the caller applies
// to its device image before the next pass, so the table is always synced when a pass is decided.
// Decision (per pass, before it): the shared rule - the full vocabulary when the anchor was a miss or is not covered, or
// the lane's miss window triggered (the next pass after a miss therefore never uses the shortlist).
//
// The head only proposes: the target verifies every drafted row and emits its own greedy ids, so neither the domain nor
// the decision can change served output (they change acceptance and head cost only).
#include "strix/spec/dflash/shortlist_head.hpp"

#include <cstdint>
#include <span>
#include <stdexcept>
#include <vector>

namespace strix::spec::dspark::shortlist_domain {

namespace sl = ::strix::spec::dflash::shortlist;

struct Config {
    sl::Geometry geometry{};
    sl::PressureConfig pressure{};
};

// One edit of the packed extras: extras[index] = id (index == the current extra count: append).
struct Edit {
    std::uint32_t index = 0, id = 0;
};

class Domain {
public:
    explicit Domain(const Config& config) : head_(config.geometry, 1U, config.pressure) {
        const auto& g = head_.table().geometry();
        extras_.reserve(g.tail_rows());
        for (std::uint32_t i = 0; i < g.control_rows(); ++i) extras_.push_back(g.control_id(i));
    }

    // Domain of a shortlist pass.
    [[nodiscard]] std::uint32_t core() const noexcept { return head_.table().geometry().static_rows; }
    [[nodiscard]] std::span<const std::uint32_t> extras() const noexcept { return extras_; }
    [[nodiscard]] std::uint32_t size() const noexcept { return core() + static_cast<std::uint32_t>(extras_.size()); }
    // The head of a shortlist pass scores the id.
    [[nodiscard]] bool covers(std::uint32_t id) const noexcept { return head_.table().covers(id); }
    [[nodiscard]] const sl::Stats& stats() const noexcept { return head_.stats(); }
    [[nodiscard]] std::uint64_t evictions() const noexcept { return head_.table().evictions(); }
    [[nodiscard]] bool decided() const noexcept { return decided_; }

    // Prompt or committed ids (see the header). Appends the edits of the device image to `out` (in order) and returns
    // how many it appended.
    std::size_t feed(std::span<const std::uint32_t> ids, std::vector<Edit>& out) {
        if (decided_) head_.commit(0U, ids);
        else head_.observe_prompt(0U, ids);
        updates_.clear();
        (void)head_.table().drain_updates(updates_);
        const auto control = head_.table().geometry().control_rows();
        const std::size_t before = out.size();
        for (const auto& u : updates_) {
            if (u.token == sl::kNoToken) throw std::logic_error("shortlist domain: an emptied slot inside the domain");
            const std::uint32_t index = control + u.slot;
            if (index < extras_.size()) extras_[index] = u.token;
            else if (index == extras_.size()) extras_.push_back(u.token);
            else throw std::logic_error("shortlist domain: a slot past the packed extras");
            out.push_back({index, u.token});
        }
        return out.size() - before;
    }

    // The head of the next pass, whose anchor is the last committed id (ids fed from here on are committed ids).
    [[nodiscard]] sl::Decision decide(std::uint32_t anchor) {
        decided_ = true;
        return head_.decide(0U, anchor);
    }

private:
    sl::Head head_;
    std::vector<std::uint32_t> extras_;
    std::vector<sl::SlotUpdate> updates_;
    bool decided_ = false;
};

}  // namespace strix::spec::dspark::shortlist_domain
