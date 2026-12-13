#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace strix::serve::detail {

// Merge symbols are not necessarily tokens. A missing intermediate is legal
// if it merges again before the final vocabulary lookup.
class BpeMerges {
    using Id = std::uint32_t;
    struct Rule { Id rank, result; };
    static std::uint64_t pair(Id left, Id right) noexcept {
        return (static_cast<std::uint64_t>(left) << 32U) | right;
    }
    std::array<Id, 256> bytes_{};
    std::unordered_map<std::uint64_t, Rule> rules_;

public:
    void compile(const std::array<std::string, 256>& alphabet,
                 const std::unordered_map<std::string, Id>& vocabulary, std::size_t count,
                 std::span<const std::string> merges) {
        std::unordered_map<std::string, Id> intermediate;
        const auto symbol = [&](const std::string& text) {
            if (const auto it = vocabulary.find(text); it != vocabulary.end()) return it->second;
            if (count + intermediate.size() >= UINT32_MAX) throw std::length_error("tokenizer: too many BPE symbols");
            return intermediate.emplace(text, static_cast<Id>(count + intermediate.size())).first->second;
        };
        for (std::size_t b = 0; b < bytes_.size(); ++b) bytes_[b] = symbol(alphabet[b]);
        rules_.reserve(merges.size());
        for (std::size_t r = 0; r < merges.size(); ++r) {
            // The byte alphabet contains no literal space. Only two
            // nonempty symbols separated by one space can ever match.
            const auto& text = merges[r];
            const auto cut = text.find(' ');
            if (cut == 0 || cut == std::string::npos || cut + 1 == text.size() || text.find(' ', cut + 1) != std::string::npos)
                continue;
            const auto left = text.substr(0, cut), right = text.substr(cut + 1);
            const auto key = pair(symbol(left), symbol(right));
            rules_.emplace(key, Rule{static_cast<Id>(r), symbol(left + right)}); // first rank wins
        }
    }

    struct Scratch {
        std::string whole;
        std::vector<Id> symbols;
        struct Links { Id prev, next; };
        std::vector<Links> links;
        std::vector<std::pair<Id, Id>> heap; // (rank, original left index)
        std::vector<Id> changed;
    };

    void apply(std::string_view piece, Scratch& scratch) const {
        auto& ids = scratch.symbols;
        ids.resize(piece.size());
        for (std::size_t i = 0; i < piece.size(); ++i) ids[i] = bytes_[static_cast<unsigned char>(piece[i])];
        while (ids.size() > 1) {
            // Compact short or repetitive pieces in place. A rank names
            // exactly one pair, so the second pass never hashes the pair.
            Rule best{UINT32_MAX, 0};
            std::uint64_t key = 0;
            for (std::size_t i = 1; i < ids.size(); ++i) {
                const auto k = pair(ids[i - 1], ids[i]);
                const auto it = rules_.find(k);
                if (it != rules_.end() && it->second.rank < best.rank) {
                    best = it->second;
                    key = k;
                }
            }
            if (best.rank == UINT32_MAX) break;
            const auto before = ids.size();
            std::size_t dst = 0;
            for (std::size_t i = 0; i < before;) {
                if (i + 1 < before && pair(ids[i], ids[i + 1]) == key) {
                    ids[dst++] = best.result;
                    i += 2;
                } else {
                    ids[dst++] = ids[i++];
                }
            }
            ids.resize(dst);
            if (dst >= 64 && dst < UINT32_MAX && before - dst < before / 4) {
                local_merges(scratch);
                break;
            }
        }
    }

private:
    // Long pieces with sparse merges: only edges touching a changed
    // symbol can acquire a new rank. Do not admit them until the complete
    // old rank has merged left to right, even if a new rank is lower.
    void local_merges(Scratch& scratch) const {
        auto& [whole, ids, links, heap, changed] = scratch;
        const Id end = static_cast<Id>(ids.size());
        links.resize(end);
        heap.clear();
        const auto order = std::greater<>{};
        const auto edge = [&](Id i) -> const Rule* {
            const Id j = links[i].next;
            if (j == end) return nullptr;
            const auto it = rules_.find(pair(ids[i], ids[j]));
            return it == rules_.end() ? nullptr : &it->second;
        };
        for (Id i = 0; i < end; ++i) {
            links[i] = {i == 0 ? end : i - 1, i + 1};
            if (const auto* rule = edge(i)) heap.emplace_back(rule->rank, i);
        }
        std::make_heap(heap.begin(), heap.end(), order);
        while (!heap.empty()) {
            const Id rank = heap.front().first;
            changed.clear();
            do {
                const Id i = heap.front().second;
                std::pop_heap(heap.begin(), heap.end(), order);
                heap.pop_back();
                const auto* rule = edge(i);
                if (!rule || rule->rank != rank) continue; // stale or overlapping
                const Id j = links[i].next;
                ids[i] = rule->result;
                links[i].next = links[j].next;
                if (links[j].next != end) links[links[j].next].prev = i;
                links[j].next = end;
                changed.push_back(i);
            } while (!heap.empty() && heap.front().first == rank);
            Id last = end;
            for (const Id i : changed) {
                for (const Id start : {links[i].prev, i}) {
                    if (start == end || start == last) continue;
                    if (const auto* rule = edge(start)) {
                        heap.emplace_back(rule->rank, start);
                        std::push_heap(heap.begin(), heap.end(), order);
                    }
                }
                last = i;
            }
        }
        std::size_t dst = 0;
        for (Id i = 0; i != end; i = links[i].next) ids[dst++] = ids[i];
        ids.resize(dst);
    }
};

}  // namespace strix::serve::detail
