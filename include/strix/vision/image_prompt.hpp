#pragma once
// Image prompt plan: what an engine needs to run a prompt that carries image rows, on any backend and for any family.
// Shared by the CLIs (embed rows files) and the servers (virtual ids of the API layer, session::EmbedTable). Names no
// family: a family binds only its image token, its hidden width and its position scheme (multi-axis sections or the
// plain prompt index) from its spec.
//
//   tokens     the vocabulary ids of the prompt (every image row carries the family's image token);
//   rows/spans the provided BF16 rows, one span per contiguous image run (prompt index, count, first row in `rows`);
//   positions  per KV index, (t, h, w) KV-aligned positions (vision::mrope_kv_aligned) for the prompt, extended with
//              native 1D positions up to `context` so decode rotates natively; empty for a 1D family (the prompt index is
//              the position: the native rotary is used unchanged).
// A prompt without image rows gives no spans and no positions: callers then open no override and text runs are
// unchanged bit for bit.
#include "strix/session/embed_rows.hpp"
#include "strix/session/embed_splice.hpp"
#include "strix/vision/adapter.hpp"
#include "strix/vision/mrope.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace strix::vision {

struct ImagePromptBinding {
    std::uint32_t width = 0;        // LM hidden width
    std::uint32_t image_token = 0;  // the vocabulary id of an image row
    bool multi_axis = false;        // (t, h, w) positions (M-RoPE); false: the prompt index
};

struct ImagePromptPlan {
    struct Span {
        std::uint64_t first = 0;   // prompt index of the span's first row
        std::uint32_t count = 0;   // rows
        std::uint64_t row = 0;     // first row in `rows`
    };
    std::vector<std::uint32_t> tokens;
    std::uint32_t width = 0, token = 0;
    std::vector<std::uint16_t> rows;  // [sum(count)][width] BF16
    std::vector<Span> spans;
    std::vector<std::array<std::int64_t, 3>> positions;  // multi-axis only: [context] KV-aligned
    std::int64_t delta = 0;                               // multi-axis only: next - prompt tokens
    [[nodiscard]] bool empty() const noexcept { return spans.empty(); }
    [[nodiscard]] std::uint32_t image_rows() const noexcept { return width ? static_cast<std::uint32_t>(rows.size() / width) : 0U; }
    // First KV index from which the plan changes nothing: no spliced row at or past it and every per-row position
    // equals the native one (KV-aligned positions: the text after the last image). 0 for an empty plan.
    [[nodiscard]] std::uint64_t native_from() const noexcept {
        std::uint64_t k = 0;
        for (const auto& s : spans) k = std::max<std::uint64_t>(k, s.first + s.count);
        for (std::uint64_t p = positions.size(); p > k; --p) {
            const auto& q = positions[p - 1];
            const auto v = static_cast<std::int64_t>(p - 1);
            if (q[0] != v || q[1] != v || q[2] != v) return p;
        }
        return k;
    }
    // KV rows a backend runs under the image overrides (eager): native_from() rounded up to `group`, the rows of a
    // pooled key group (a group rotates at its first row, so a group that starts before native_from() is pooled under
    // the per-row table). From this row on the native path (graphs, cohort windows) is bitwise the overridden one.
    [[nodiscard]] std::uint64_t override_until(std::uint64_t group) const noexcept {
        const auto k = native_from();
        if (k == 0 || group <= 1) return k;
        return (k + group - 1) / group * group;
    }
};

// Prefix cache key of a prompt with image rows: the vocabulary ids, except every KV row before native_from() (its
// state depends on the image rows and, through the KV-aligned shift, on every image of the prompt) maps to an id
// outside the vocabulary (bit 31 set) mixed from the plan's digest (rows, spans, positions), the row index and the
// token. Text-only keys never meet an image key; two prompts share a cached prefix only with the same images at the
// same positions. An empty plan returns the tokens unchanged.
[[nodiscard]] inline std::uint64_t image_plan_digest(const ImagePromptPlan& plan, std::span<const std::uint16_t> rows) noexcept {
    // One step per 64-bit word (xor, rotate, odd multiply: a bijection of the state, so two plans that differ in one
    // word never meet), and the BF16 rows go in four samples per word: one step per four samples, where a byte-wise
    // hash took eight steps per sample on every image request.
    std::uint64_t h = 14695981039346656037ULL;
    const auto mix = [&h](std::uint64_t v) {
        h ^= v;
        h = (h << 27U) | (h >> 37U);
        h *= 0x9e3779b97f4a7c15ULL;
    };
    mix(plan.width); mix(plan.token); mix(static_cast<std::uint64_t>(plan.delta)); mix(plan.spans.size());
    for (const auto& s : plan.spans) { mix(s.first); mix(s.count); mix(s.row); }
    mix(rows.size());
    const std::uint16_t* const r = rows.data();
    const std::size_t n = rows.size();
    std::size_t i = 0;
    for (; i + 4U <= n; i += 4U)
        mix(std::uint64_t{r[i]} | (std::uint64_t{r[i + 1U]} << 16U) | (std::uint64_t{r[i + 2U]} << 32U) | (std::uint64_t{r[i + 3U]} << 48U));
    for (; i < n; ++i) mix(r[i]);
    const auto k = std::min<std::uint64_t>(plan.native_from(), plan.positions.size());
    for (std::uint64_t p = 0; p < k; ++p) for (const auto v : plan.positions[p]) mix(static_cast<std::uint64_t>(v));
    return h;
}
[[nodiscard]] inline std::uint64_t image_plan_digest(const ImagePromptPlan& plan) noexcept {
    return image_plan_digest(plan, plan.rows);
}
[[nodiscard]] inline std::uint32_t image_key_row(std::uint64_t digest, std::uint64_t p, std::uint32_t token) noexcept {
    std::uint64_t h = digest ^ (p * 0x9e3779b97f4a7c15ULL) ^ (std::uint64_t{token} << 32U);
    h ^= h >> 33U; h *= 0xff51afd7ed558ccdULL; h ^= h >> 33U; h *= 0xc4ceb9fe1a85ec53ULL; h ^= h >> 33U;
    return 0x80000000U | static_cast<std::uint32_t>(h & 0x7fffffffU);
}
[[nodiscard]] inline std::vector<std::uint32_t> image_cache_key(const ImagePromptPlan& plan) {
    std::vector<std::uint32_t> key = plan.tokens;
    if (plan.empty()) return key;
    const std::uint64_t digest = image_plan_digest(plan);
    const auto k = std::min<std::uint64_t>(plan.native_from(), key.size());
    for (std::uint64_t p = 0; p < k; ++p) {
        key[p] = image_key_row(digest, p, key[p]);
    }
    return key;
}

// Single-axis serving: each image depends only on its own projected rows. A later
// image must not change the key of a previous turn. Handles are local to an epoch
// and never enter the key. Keep text intact, including text between images.
[[nodiscard]] inline std::vector<std::uint32_t> image_cache_key(
    std::span<const std::uint32_t> ids, const std::shared_ptr<const session::EmbedTable>& table) {
    std::vector<std::uint32_t> key(ids.begin(), ids.end());
    for (std::size_t i = 0; i < ids.size();) {
        const auto id = ids[i];
        if (!session::is_embed_id(id)) { ++i; continue; }
        const auto* item = table ? table->find(session::embed_handle(id)) : nullptr;
        if (!item || session::embed_row(id) >= item->rows || item->axes > 1 || !item->deep.empty())
            throw std::invalid_argument("image cache: invalid single-axis span");
        ImagePromptPlan plan;
        plan.width = item->width;
        plan.token = item->real_token_id;
        plan.spans.push_back({0, item->rows, 0});
        const auto digest = image_plan_digest(plan, item->data);
        do {
            const auto row = session::embed_row(ids[i]);
            if (row >= item->rows) throw std::invalid_argument("image cache: invalid row");
            key[i] = image_key_row(digest, row, plan.token);
            ++i;
        } while (i < ids.size() && session::is_embed_id(ids[i]) && session::embed_handle(ids[i]) == session::embed_handle(id));
    }
    return key;
}

namespace image_prompt_detail {
inline void finish_positions(ImagePromptPlan& plan, std::span<const SpanLayout> layouts, const ImagePromptBinding& b,
                             std::uint64_t context) {
    if (!b.multi_axis || plan.spans.empty()) return;
    if (context < plan.tokens.size() || context > (std::uint64_t{1} << 24)) throw std::invalid_argument("image prompt: context");
    std::vector<MropeSpan> spans;
    for (std::size_t i = 0; i < plan.spans.size(); ++i) spans.push_back({static_cast<std::size_t>(plan.spans[i].first), &layouts[i]});
    const MropePositions m = mrope_positions(plan.tokens.size(), spans);
    plan.positions = mrope_kv_aligned(m);
    plan.delta = m.delta;
    for (std::uint64_t p = plan.positions.size(); p < context; ++p) {
        const auto v = static_cast<std::int64_t>(p);
        plan.positions.push_back({v, v, v});
    }
}
inline SpanLayout grid_layout(std::uint32_t rows, std::uint32_t grid_w) {
    SpanLayout l;
    l.role.assign(rows, SpanLayout::Role::image);
    for (std::uint32_t r = 0; r < rows; ++r) l.lm_pos.push_back({0U, r / grid_w, r % grid_w});
    return l;
}
}  // namespace image_prompt_detail

// Server form: the prompt's virtual ids resolved through the request's table (rows in prompt order; one span per
// contiguous run of one item). Multi-axis positions come from each item's lm_pos (EmbedRows::axes == 3) or, for
// a 1-axis item, its row index. Throws std::invalid_argument.
[[nodiscard]] inline ImagePromptPlan plan_image_prompt(std::span<const std::uint32_t> ids,
                                                       const std::shared_ptr<const session::EmbedTable>& table,
                                                       const ImagePromptBinding& b, std::uint64_t context) {
    session::EmbedResolveRules rules;
    rules.width = b.width;
    rules.prompt_index_positions = !b.multi_axis;
    session::ResolvedEmbedRun run = session::resolve_embed_run(ids, table, rules);
    ImagePromptPlan plan;
    plan.tokens = std::move(run.tokens);
    plan.width = b.width;
    plan.token = b.image_token;
    std::vector<SpanLayout> layouts;
    for (const auto& s : run.splice.segments) {
        for (std::uint32_t i = 0; i < s.rows; ++i)
            if (plan.tokens[std::size_t{s.run_row} + i] != b.image_token)
                throw std::invalid_argument("image prompt: a provided row does not stand for the image token");
        plan.spans.push_back({s.run_row, s.rows, plan.rows.size() / b.width});
        plan.rows.insert(plan.rows.end(), s.data, s.data + std::size_t{s.rows} * b.width);
        if (b.multi_axis) {
            // The item and first row of this segment: positions relative to the item's first row.
            const std::uint32_t id = ids[s.run_row];
            const session::EmbedRows* item = table->find(session::embed_handle(id));
            const std::uint32_t r0 = session::embed_row(id);
            SpanLayout l;
            l.role.assign(s.rows, SpanLayout::Role::image);
            for (std::uint32_t i = 0; i < s.rows; ++i) {
                std::array<std::uint32_t, 3> p{};
                for (unsigned a = 0; a < 3U; ++a) {
                    const std::uint32_t axis = item->axes == 3U ? a : 0U;
                    const std::int32_t v = item->axes ? item->lm_pos.at(std::size_t{r0 + i} * item->axes + axis)
                                                      : static_cast<std::int32_t>(r0 + i);
                    if (v < 0) throw std::invalid_argument("image prompt: negative row position");
                    p[a] = static_cast<std::uint32_t>(v);
                }
                // A run that starts inside an item (prompt continuation) keeps the item's relative layout.
                l.lm_pos.push_back(p);
            }
            layouts.push_back(std::move(l));
        }
    }
    image_prompt_detail::finish_positions(plan, layouts, b, context);
    return plan;
}

// CLI form: vocabulary ids with one image-token run per rows file (in prompt order), each file's merged grid (rows,
// columns; row i sits at (0, i / columns, i % columns)). Throws std::invalid_argument.
struct ImageRowsInput {
    const session::EmbedRows* rows = nullptr;
    std::uint32_t grid_h = 0, grid_w = 0;
};
[[nodiscard]] inline ImagePromptPlan plan_image_prompt(std::span<const std::uint32_t> tokens, std::span<const ImageRowsInput> images,
                                                       const ImagePromptBinding& b, std::uint64_t context) {
    ImagePromptPlan plan;
    plan.tokens.assign(tokens.begin(), tokens.end());
    plan.width = b.width;
    plan.token = b.image_token;
    std::vector<SpanLayout> layouts;
    std::size_t i = 0;
    for (const ImageRowsInput& in : images) {
        if (in.rows == nullptr || in.rows->width != b.width || in.rows->real_token_id != b.image_token)
            throw std::invalid_argument("image prompt: rows file of another width or token");
        if (in.grid_h == 0 || in.grid_w == 0 || std::uint64_t{in.grid_h} * in.grid_w != in.rows->rows)
            throw std::invalid_argument("image prompt: grid and rows disagree");
        while (i < tokens.size() && tokens[i] != b.image_token) ++i;
        std::size_t n = 0;
        while (i + n < tokens.size() && tokens[i + n] == b.image_token) ++n;
        if (n != in.rows->rows)
            throw std::invalid_argument("image prompt: an image run holds " + std::to_string(n) + " tokens, its file " +
                                        std::to_string(in.rows->rows) + " rows");
        plan.spans.push_back({i, in.rows->rows, plan.rows.size() / b.width});
        plan.rows.insert(plan.rows.end(), in.rows->data.begin(), in.rows->data.end());
        layouts.push_back(image_prompt_detail::grid_layout(in.rows->rows, in.grid_w));
        i += n;
    }
    for (; i < tokens.size(); ++i)
        if (tokens[i] == b.image_token) throw std::invalid_argument("image prompt: more image runs than rows files");
    image_prompt_detail::finish_positions(plan, layouts, b, context);
    return plan;
}

}  // namespace strix::vision
