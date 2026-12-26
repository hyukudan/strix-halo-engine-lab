#include "strix/spec/suffix_automaton.hpp"

#include <algorithm>
#include <bit>
#include <limits>
#include <stdexcept>
#include <vector>

namespace strix::spec {
namespace {

using Id = std::uint32_t;
constexpr Id root = 0U, none = std::numeric_limits<Id>::max();

Id token_budget(Id states) {
    // Both the edge pool (<= 3n) and the bucket count have 32-bit indices.
    if (states < 3U || states > (1U << 30))
        throw std::invalid_argument("suffix automaton state budget outside 3..2^30");
    return (states - 1U) / 2U;
}

template<class T>
std::size_t storage(const std::vector<T>& v) noexcept { return v.capacity() * sizeof(T); }

struct Cursor {
    Id state = root, length = 0;
};

struct Occurrences {
    Id hits = 0, end = 0;
    void merge(Occurrences other) noexcept {
        hits += other.hits;
        end = std::max(end, other.end);
    }
};

// Each extension creates one prefix state and at most one split. The new
// edges form a contiguous tail of the pool. All other modified transitions
// are a single suffix-link walk on one symbol, recoverable from its start.
struct Extension {
    Id last = root, repeated = root, edge_mark = 0, split = 0, redirect = 0;
};

class Graph {
public:
    explicit Graph(Id capacity) : buckets_(std::bit_ceil(std::max(1U, capacity * 2U))) {
        states_.reserve(2U * capacity + 1U);
        edges_.reserve(3U * capacity + 1U);
        clear();
    }

    void clear() {
        states_.assign(1, State{0, none, 0});
        edges_.assign(1, Edge{});  // null edge
        std::ranges::fill(buckets_, 0U);
    }

    [[nodiscard]] Id length(Id state) const noexcept { return states_[state].length; }
    [[nodiscard]] Id link(Id state) const noexcept { return states_[state].link; }
    [[nodiscard]] std::size_t size() const noexcept { return states_.size(); }
    [[nodiscard]] std::size_t bytes() const noexcept {
        return storage(states_) + storage(edges_) + storage(buckets_);
    }

    [[nodiscard]] Cursor advance(Cursor cursor, Id token) const noexcept {
        for (;;) {
            if (const auto edge = find(cursor.state, token))
                return {edges_[edge].to, cursor.length + 1U};
            if (cursor.state == root) return {};
            cursor.state = link(cursor.state);
            cursor.length = length(cursor.state);
        }
    }

    [[nodiscard]] Extension extend(Id previous, Id token) {
        Extension edit;
        edit.edge_mark = static_cast<Id>(edges_.size());
        edit.last = add_state(length(previous) + 1U, root);
        Id p = previous, edge = 0;
        while (p != none && (edge = find(p, token)) == 0U) {
            add_edge(p, token, edit.last);
            p = link(p);
        }
        if (p == none) return edit;
        const auto dest = edges_[edge].to;
        edit.repeated = dest;
        if (length(p) + 1U < length(dest)) {
            const auto clone = add_state(length(p) + 1U, link(dest));
            for (Id i = states_[dest].first; i; i = edges_[i].next)
                add_edge(clone, edges_[i].token, edges_[i].to);
            edit.split = dest;
            edit.redirect = p;
            redirect(p, token, dest, clone);
            states_[dest].link = clone;
            edit.repeated = clone;
        }
        states_[edit.last].link = edit.repeated;
        return edit;
    }

    void undo(const Extension& edit, Id token) noexcept {
        if (edit.split) {
            states_[edit.split].link = link(edit.repeated);
            redirect(edit.redirect, token, edit.repeated, edit.split);
        }
        while (edges_.size() > edit.edge_mark) {
            const auto& edge = edges_.back();
            buckets_[bucket(edge.from, edge.token)] = edge.collision;
            states_[edge.from].first = edge.next;
            edges_.pop_back();
        }
        states_.resize(edit.last);
    }

private:
    struct State { Id length, link, first; };
    struct Edge { Id from, token, to, next, collision; };
    std::vector<State> states_;
    std::vector<Edge> edges_;
    std::vector<Id> buckets_;

    // A flat separate-chaining table for the (state, token) dictionary.
    // Hashes only choose a bucket. Both fields are compared on every hit.
    [[nodiscard]] std::size_t bucket(Id state, Id token) const noexcept {
        std::uint64_t x = (std::uint64_t{state} << 32U) | token;
        x ^= x >> 30U;
        x *= 0xbf58476d1ce4e5b9ULL;
        x ^= x >> 27U;
        x *= 0x94d049bb133111ebULL;
        return static_cast<std::size_t>(x ^ (x >> 31U)) & (buckets_.size() - 1U);
    }
    [[nodiscard]] Id find(Id state, Id token) const noexcept {
        for (auto i = buckets_[bucket(state, token)]; i; i = edges_[i].collision)
            if (edges_[i].from == state && edges_[i].token == token) return i;
        return 0;
    }
    Id add_state(Id length, Id link) {
        states_.push_back({length, link, 0});
        return static_cast<Id>(states_.size() - 1U);
    }
    void add_edge(Id from, Id token, Id to) {
        auto& head = buckets_[bucket(from, token)];
        edges_.push_back({from, token, to, states_[from].first, head});
        states_[from].first = head = static_cast<Id>(edges_.size() - 1U);
    }
    void redirect(Id p, Id token, Id from, Id to) noexcept {
        while (p != none) {
            const auto i = find(p, token);
            if (!i || edges_[i].to != from) return;
            edges_[i].to = to;
            p = link(p);
        }
    }
};

}  // namespace

class SamPrompt {
public:
    explicit SamPrompt(std::span<const Id> tail, std::size_t skipped)
        : offset(skipped), tokens(tail.begin(), tail.end()), graph(static_cast<Id>(tail.size())) {
        if (tokens.empty()) return;
        // Excluding the last token from the corpus gives every end position
        // a real successor. The query cursor still sees the entire prompt.
        Id last = root;
        occurrences.reserve(tokens.size() * 2U + 1U);
        occurrences.emplace_back();
        for (Id i = 0; i + 1U < tokens.size(); ++i) {
            last = graph.extend(last, tokens[i]).last;
            occurrences.resize(graph.size());
            occurrences[last] = {1U, i};
        }
        initial = graph.advance({last, graph.length(last)}, tokens.back());
        // Counting sort by length, then propagate each end once to its
        // suffix-link parent. Clones have no end of their own.
        std::vector<Id> heads(tokens.size()), next(graph.size());
        for (Id i = 1U; i < graph.size(); ++i) {
            auto& head = heads[graph.length(i)];
            next[i] = head;
            head = i;
        }
        for (auto i = heads.size(); i-- > 1U;)
            for (auto s = heads[i]; s; s = next[s]) occurrences[graph.link(s)].merge(occurrences[s]);
    }

    std::size_t offset;
    std::vector<Id> tokens;
    Graph graph;
    std::vector<Occurrences> occurrences;
    Cursor initial;
};

SamPromptPtr make_sam_prompt(std::span<const Id> prompt, Id max_states) {
    const auto kept = std::min<std::size_t>(prompt.size(), token_budget(max_states));
    return std::make_shared<const SamPrompt>(prompt.last(kept), prompt.size() - kept);
}

std::size_t sam_prefix_size(const SamPromptPtr& prefix, std::span<const Id> tokens, Id max_states) {
    if (!prefix || prefix->tokens.size() > token_budget(max_states)) return 0;
    const auto size = prefix->offset + prefix->tokens.size();
    if (tokens.size() < size) return 0;
    return std::ranges::equal(prefix->tokens, tokens.subspan(prefix->offset, prefix->tokens.size())) ? size : 0U;
}

struct DualSam::Impl {
    struct Frame {
        Id token = 0;
        Cursor prompt;
        Extension edit;
    };
    // Inverse suffix links. No occurrence update walks all suffixes of a
    // committed token. Only a winning match needs its end-position set.
    struct Family {
        Id child = 0, prev = 0, next = 0;
        Id queried = 0;
        Occurrences prior{};
    };

    SamPromptPtr prompt;
    Id capacity;
    Graph graph;
    std::vector<Family> family;
    std::vector<Frame> frames;
    std::uint64_t base = 0;
    Id cursor = 0, built = 0;

    Impl(SamPromptPtr source, Id states)
        : prompt(std::move(source)), capacity(token_budget(states)), graph(capacity),
          family(2U * capacity + 1U), frames(capacity + 1U) {
        if (!prompt) throw std::invalid_argument("missing suffix automaton prompt");
        frames.front().prompt = prompt->initial;
    }

    void replace_child(Id parent, Id from, Id to) noexcept {
        auto& a = family[from];
        auto& b = family[to];
        b.prev = a.prev;
        b.next = a.next;
        if (a.prev) family[a.prev].next = to;
        else family[parent].child = to;
        if (a.next) family[a.next].prev = to;
        a.prev = a.next = 0;
    }

    void extend(Id token, Cursor match) {
        auto& entry = frames[built + 1U];
        entry = {token, match, graph.extend(frames[built].edit.last, token)};
        const auto& edit = entry.edit;
        const Id parent = edit.repeated;
        if (edit.split) {
            family[parent] = {edit.split, 0, 0};
            replace_child(graph.link(parent), edit.split, parent);
        }
        auto& head = family[parent].child;
        family[edit.last] = {0, 0, head};
        if (head) family[head].prev = edit.last;
        head = edit.last;
        cursor = ++built;
    }

    void pop() noexcept {
        const auto& entry = frames[built];
        const auto& edit = entry.edit;
        auto& parent = family[edit.repeated];
        if (parent.queried == built) parent.queried = 0;
        --built;
        auto& head = parent.child;
        head = family[edit.last].next;
        if (head) family[head].prev = 0;
        if (edit.split) replace_child(graph.link(edit.repeated), edit.repeated, edit.split);
        graph.undo(edit, entry.token);
    }

    void slide() {
        const auto drop = capacity - capacity / 2U;
        base += drop;
        graph.clear();
        family[root] = {};
        frames.front().prompt = frames[drop].prompt;
        built = cursor = 0;
        // The saved prompt cursor includes the evicted generation prefix.
        for (Id i = drop + 1U; i <= capacity; ++i) extend(frames[i].token, frames[i].prompt);
    }

    void append(Id token) {
        if (cursor < built && frames[cursor + 1U].token == token) {
            ++cursor;
            return;
        }
        while (built > cursor) pop();
        if (built == capacity) slide();
        extend(token, prompt->graph.advance(frames[cursor].prompt, token));
    }

    [[nodiscard]] Occurrences earlier(Id state, Id limit) const noexcept {
        Occurrences result;
        // A later split can insert a parent but never removes an old
        // descendant. Filtering prefix ends by cursor therefore works even
        // after a rewind, without materialising the edits of a new branch.
        Id at = state;
        for (;;) {
            const auto length = graph.length(at);
            if (length < limit && frames[length].edit.last == at) result.merge({1U, length - 1U});
            if (family[at].child) {
                at = family[at].child;
                continue;
            }
            while (at != state && !family[at].next) at = graph.link(at);
            if (at == state) return result;
            at = family[at].next;
        }
    }

    // A frequent field separator may have thousands of earlier ends.
    // Cache the exact result for the last prefix that queried this state.
    // That prefix itself is a known hit. Check only the intervening ends
    // when comparing their tokens costs less than visiting the old hits.
    // A split preserves old ends and pop() invalidates abandoned prefixes.
    [[nodiscard]] Occurrences current_ends(Id state) noexcept {
        auto& memo = family[state];
        if (memo.queried == cursor) return memo.prior;
        const auto length = graph.length(state);
        if (memo.queried && memo.queried < cursor &&
            std::uint64_t{cursor - memo.queried - 1U} * length <= memo.prior.hits) {
            memo.prior.merge({1U, memo.queried - 1U});
            for (Id i = memo.queried + 1U; i < cursor; ++i) {
                Id j = 0;
                while (j < length && frames[i - j].token == frames[cursor - j].token) ++j;
                if (j == length) memo.prior.merge({1U, i - 1U});
            }
        } else {
            memo.prior = earlier(state, cursor);
        }
        memo.queried = cursor;
        return memo.prior;
    }

    [[nodiscard]] SamProposal evaluate(Cursor gen, Cursor stat, bool has_extra, bool include_prompt) noexcept {
        SamProposal out;
        if (gen.length && (!include_prompt || gen.length >= stat.length)) {
            const auto prior = !has_extra ? current_ends(gen.state) : earlier(gen.state, cursor + 1U);
            out.source = SamSource::gen;
            out.match_len = gen.length;
            out.hit_count = prior.hits;
            out.source_end = prompt->offset + prompt->tokens.size() + base + prior.end;
        } else if (include_prompt && stat.length) {
            const auto prior = prompt->occurrences[stat.state];
            out.source = SamSource::prompt;
            out.match_len = stat.length;
            out.hit_count = prior.hits;
            out.source_end = prompt->offset + prior.end;
        }
        return out;
    }

    [[nodiscard]] SamProposal best(std::span<const Id> extra, bool include_prompt,
                                   DualSam::ProbeState* probe_out = nullptr) noexcept {
        const auto& frame = frames[cursor];
        auto stat = frame.prompt;
        auto gen = Cursor{frame.edit.repeated, graph.length(frame.edit.repeated)};
        const bool has_extra = !extra.empty();
        if (has_extra) {
            // A hypothetical suffix may use the last committed end. It must
            // never traverse a transition from a discarded generation branch.
            while (built > cursor) pop();
            gen = {frame.edit.last, cursor};
            for (const auto token : extra) {
                gen = graph.advance(gen, token);
                stat = prompt->graph.advance(stat, token);
            }
        }
        if (probe_out != nullptr) {
            probe_out->gen_state = has_extra ? gen.state : 0U;
            probe_out->gen_length = has_extra ? gen.length : 0U;
            probe_out->prompt_state = stat.state;
            probe_out->prompt_length = stat.length;
            probe_out->has_extra = has_extra;
        }
        return evaluate(gen, stat, has_extra, include_prompt);
    }

    [[nodiscard]] DualSam::ProbeMatch advance_probe(DualSam::ProbeState& state, Id token) noexcept {
        Cursor gen{state.gen_state, state.gen_length};
        Cursor stat{state.prompt_state, state.prompt_length};
        if (!state.has_extra) {
            while (built > cursor) pop();
            const auto& frame = frames[cursor];
            gen = {frame.edit.last, cursor};
            stat = frame.prompt;
            state.has_extra = true;
        }
        gen = graph.advance(gen, token);
        stat = prompt->graph.advance(stat, token);
        state.gen_state = gen.state;
        state.gen_length = gen.length;
        state.prompt_state = stat.state;
        state.prompt_length = stat.length;
        const auto found = evaluate(gen, stat, true, true);
        return {found.source, found.match_len, found.hit_count, found.source_end};
    }
};

DualSam::DualSam(SamPromptPtr prompt, Id generation_states)
    : impl_(std::make_unique<Impl>(std::move(prompt), generation_states)) {}
DualSam::DualSam(std::span<const Id> prompt, SamLimits limits)
    : DualSam(make_sam_prompt(prompt, limits.prompt_states), limits.generation_states) {}
DualSam::~DualSam() = default;
DualSam::DualSam(DualSam&&) noexcept = default;
DualSam& DualSam::operator=(DualSam&&) noexcept = default;

const SamPromptPtr& DualSam::prompt() const noexcept { return impl_->prompt; }
void DualSam::append(Id token) { impl_->append(token); }
void DualSam::commit(std::span<const Id> tokens) {
    for (const auto token : tokens) append(token);
}
bool DualSam::rewind(std::uint64_t length) noexcept {
    if (length < oldest_generation() || length > generated()) return false;
    impl_->cursor = static_cast<Id>(length - oldest_generation());
    return true;
}
std::uint64_t DualSam::oldest_generation() const noexcept { return impl_->base; }
std::uint64_t DualSam::generated() const noexcept { return oldest_generation() + impl_->cursor; }
Id DualSam::match_length() const noexcept {
    const auto& frame = impl_->frames[impl_->cursor];
    return std::max(frame.prompt.length, impl_->graph.length(frame.edit.repeated));
}
std::size_t DualSam::prompt_bytes() const noexcept {
    return sizeof(SamPrompt) + storage(prompt()->tokens) + prompt()->graph.bytes() + storage(prompt()->occurrences);
}
std::size_t DualSam::generation_bytes() const noexcept {
    return sizeof(Impl) + impl_->graph.bytes() + storage(impl_->family) + storage(impl_->frames);
}
std::size_t DualSam::prompt_states() const noexcept { return prompt()->graph.size(); }
std::size_t DualSam::generation_states() const noexcept { return impl_->graph.size(); }

std::uint64_t DualSam::tokens() const noexcept { return prompt()->offset + prompt()->tokens.size() + generated(); }
std::uint64_t DualSam::oldest() const noexcept {
    return impl_->base == 0U ? prompt()->offset : tokens() - impl_->cursor;
}
Id DualSam::at(std::uint64_t position) const {
    if (position < oldest() || position >= tokens()) throw std::out_of_range("suffix index position outside history");
    const auto first = tokens() - impl_->cursor;
    if (position < first) return prompt()->tokens[static_cast<std::size_t>(position - prompt()->offset)];
    return impl_->frames[static_cast<std::size_t>(position - first + 1U)].token;
}
std::size_t DualSam::continuation(std::uint64_t source_end, std::span<const Id> extra,
                                  std::span<Id> out) const {
    const auto n = tokens();
    if (source_end < oldest() || source_end >= n) return 0;
    std::size_t j = 0;
    for (auto i = source_end + 1U; j < out.size() && i < n + extra.size(); ++i)
        out[j++] = i < n ? at(i) : extra[static_cast<std::size_t>(i - n)];
    return j;
}
lookup::Match DualSam::longest(std::span<const Id> extra, Id min_length, Id want) const {
    const auto found = impl_->best(extra, impl_->base == 0U);
    if (found.match_len < std::max(1U, min_length)) return {};
    return match(found.match_len, found.source_end, extra, want);
}

SamProposal DualSam::propose(Id gamma, std::span<const Id> extra) const noexcept {
    ProbeState unused{};
    return begin_probe(gamma, extra, unused);
}

SamProposal DualSam::begin_probe(Id gamma, std::span<const Id> extra, ProbeState& state) const noexcept {
    state = {};
    if (!gamma) return {};
    auto out = impl_->best(extra, true, &state);
    gamma = std::min(gamma, kSamMaxDraft);
    if (out.source == SamSource::gen) {
        const auto period = continuation(out.source_end, extra, std::span(out.tokens).first(gamma));
        for (auto j = period; j < gamma; ++j) out.tokens[j] = out.tokens[j - period];
        out.count = gamma;
    } else if (out.source == SamSource::prompt) {
        const auto pos = static_cast<std::size_t>(out.source_end - prompt()->offset + 1U);
        const auto tail = std::span(prompt()->tokens).subspan(pos);
        out.count = std::min(gamma, static_cast<Id>(tail.size()));
        std::ranges::copy(tail.first(out.count), out.tokens.begin());
    }
    return out;
}

DualSam::ProbeMatch DualSam::advance_probe(ProbeState& state, Id token) const noexcept {
    return impl_->advance_probe(state, token);
}

}  // namespace strix::spec
