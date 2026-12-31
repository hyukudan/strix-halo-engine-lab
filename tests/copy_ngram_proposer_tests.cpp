#include "strix/spec/copy_ngram_proposer.hpp"

#include <algorithm>
#include <cstdio>
#include <random>
#include <string_view>

using History = strix::spec::CopyNgramProposer;
using Token = History::Token;
using strix::spec::merge_interleaved_shortlist;

#define CHECK(expr) do { if (!(expr)) throw std::runtime_error(#expr); } while (false)

template<class Error, class F>
void rejects(F action) {
    try { action(); } catch (const Error&) { return; }
    throw std::runtime_error("expected rejection");
}

void feed(History& history, std::string_view text) {
    for (char c : text) history.append(static_cast<unsigned char>(c));
}

void edits() {
    History h(32768);
    feed(h, "if (ready) return data;");
    for (Token i = 0; i < 20000; ++i) h.append(1000U + i);
    feed(h, "else return junk; if (ready) return ");
    for (std::size_t k = 1; k <= 4; ++k) {
        const auto d = h.propose(k);
        CHECK(d.count == k && d.match == 18 && d.distance > 20000);
        for (std::size_t i = 0; i < k; ++i) CHECK(d.tokens[i] == static_cast<Token>("data"[i]));
        h.resolve(0);
    }
    History prose(80);
    feed(prose, "A swift fox ran up the hill.");
    CHECK(!prose.propose(4).count);

    History ties(16);
    feed(ties, "abcXabcYabc");
    CHECK(!ties.propose(1, 4).count);
    CHECK(ties.propose(1).tokens[0] == 'Y');
    ties.resolve(1);
    CHECK(ties.cursor() == 12);
}

void rollback() {
    History h(11);
    feed(h, "!abc1234abc");
    CHECK(h.propose(4).count == 4);
    rejects<std::out_of_range>([&] { h.resolve(5); });
    rejects<std::logic_error>([&] { h.append(9); });
    rejects<std::logic_error>([&] { (void)h.propose(1); });
    h.resolve(0);
    CHECK(h.cursor() == 11 && h.propose(4).tokens[3] == '4');
    h.resolve(2);
    CHECK(h.cursor() == 13);
    feed(h, "Xabc12");
    const auto d = h.propose(4);
    CHECK(d.match == 5 && d.tokens[0] == 'X');
    h.resolve(0);
    rejects<std::invalid_argument>([] { History small(3); });
    for (std::size_t k : {0U, 5U})
        rejects<std::invalid_argument>([&] { (void)h.propose(k); });
    for (std::size_t m : {2U, 33U})
        rejects<std::invalid_argument>([&] { (void)h.propose(1, m); });
}

// Exhaustive reference over the retained window, independent of the index.
void wrap() {
    std::mt19937 rng(42);
    for (std::size_t capacity : {4U, 7U, 16U, 65U}) {
        History h(capacity);
        std::vector<Token> log;
        for (std::size_t step = 0; step < 3000; ++step) {
            log.push_back(step < 100 ? 0U : static_cast<Token>(rng() % 3U));
            h.append(log.back());
            const auto n = log.size();
            const auto size = std::min(n, capacity);
            std::size_t match = 0;
            std::size_t distance = 0;
            for (std::size_t gap = 1; gap < size; ++gap) {
                std::size_t len = 0;
                while (len + gap < size && len < 32 && log[n-1-len] == log[n-1-len-gap]) ++len;
                if (len >= 3 && len > match) {
                    match = len;
                    distance = gap;
                }
            }
            const auto d = h.propose(4);
            CHECK(d.match == match && d.distance == distance && d.count == (match ? 4U : 0U));
            const auto accepted = step % (d.count + 1);
            for (std::size_t i = 0; i < d.count; ++i)
                CHECK(d.tokens[i] == log[n - distance + i % distance]);
            h.resolve(accepted);
            for (std::size_t i = 0; i < accepted; ++i) log.push_back(d.tokens[i]);
            CHECK(h.cursor() == log.size());
        }
    }
}

void recall() {
    const Token a[]{1, 2, 3, 4}, b[]{1, 8, 9}, c[]{15, 15};
    const std::span<const Token> chunks[]{a, {}, b, c};
    const auto top = merge_interleaved_shortlist(chunks, 16, 3);
    CHECK(top.valid() && top.shortlist_to_vocab == std::vector<Token>({1, 8, 15}));
    CHECK(top.vocab_to_shortlist[15] == 2 && top.vocab_to_shortlist[2] == -1);
    CHECK(merge_interleaved_shortlist(chunks, 16, 16).shortlist_to_vocab ==
          std::vector<Token>({1, 8, 15, 2, 9, 3, 4}));
    rejects<std::out_of_range>([&] { (void)merge_interleaved_shortlist(chunks, 15, 3); });
    rejects<std::invalid_argument>([&] { (void)merge_interleaved_shortlist(chunks, 16, 0); });
    rejects<std::invalid_argument>([] { (void)merge_interleaved_shortlist({}, 16, 2); });
}

int main() {
    edits();
    rollback();
    wrap();
    recall();
    std::puts("copy ngram tests passed");
}
