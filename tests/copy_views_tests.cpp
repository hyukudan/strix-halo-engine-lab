#include "strix/spec/lookup/copy_views.hpp"

#include <cstdio>
#include <cstdlib>
#include <source_location>
#include <vector>

namespace {
using namespace strix::lookup;
using Ids = std::vector<std::uint32_t>;

Ids encode(std::string_view text) {
    Ids ids;
    for (char c : text) ids.push_back(100000U + static_cast<unsigned char>(c));
    return ids;
}

void expect(const CopyChain& chain, const Ids& query, const Ids& expected,
            std::uint32_t room = max_draft, std::source_location loc = std::source_location::current()) {
    const auto out = chain.propose(query, room);
    if (out.count != expected.size() || !std::equal(expected.begin(), expected.end(), out.tokens)) {
        std::fprintf(stderr, "incorrect continuation at line %u (got %u ids)\n", loc.line(), out.count);
        std::exit(1);
    }
}

CopyViews views(std::string_view text) {
    CopyViews result;
    result.add_block(encode(text), text, encode);
    return result;
}

void lines() {
    for (auto text : {"  123: alpha\n124:   beta\n125: gamma",
                      "7|alpha\n8|   beta\n9|gamma",
                      "099\talpha\n100\t  beta\n101\tgamma"}) {
        const auto v = views(text);
        expect(v.plain, encode("456: alpha\n"), encode("  beta\n"));
        expect(v.plain, encode("beta\n"), encode("gamma"));
        expect(v.escaped, encode("beta\\n"), encode("gamma"));
    }
    const auto mixed = views("before!\n1→ alpha\n2→ beta\n3→ gamma\nafter!");
    expect(mixed.plain, encode("befo"), encode("re!\n"));
    expect(mixed.plain, encode("alpha\n"), encode("beta\nga"));
    expect(mixed.plain, encode("mma\n"), {});
    expect(mixed.escaped, encode("afte"), encode("r!"));
    const auto crlf = views("8 | alpha\r\n9 | beta\r\n10 | gamma");
    expect(crlf.plain, encode("alpha"), encode("\r\nbeta\r"));
    for (auto text : {"1: aaaa\n2: bbbb", "1: aaaa\n3: bbbb\n4: cccc",
                      "18446744073709551615: aaaa\n0: bbbb\n1: cccc",
                      "18446744073709551616: aaaa\n1: bbbb\n2: cccc"}) {
        const auto v = views(text);
        const std::string_view input(text);
        expect(v.plain, encode("aaaa\n"), encode(input.substr(input.find('\n') + 1, 1)), 1);
    }
    const auto split = views("1: aaa\n2: bbb\n3: ccc\n8: ddd\n9: eee\n10: fff");
    expect(split.plain, encode("ccc\n"), {});
    expect(split.plain, encode("ddd\n"), encode("eee"), 3);
}

void json() {
    CopyViews literal;
    const auto source = R"({"name":"file"})";
    literal.add_block(encode(source), source, encode, CopyViews::Input::literal);
    expect(literal.escaped, encode("name"), encode(R"(\":\"fi)"));
    expect(views(R"({head\nbody})").plain, encode("{head"), encode("\nbody}"));
    const auto raw = views("code\"x\"\n\tpath\\end");
    expect(raw.escaped, encode("code"), encode("\\\"x\\\"\\n"));
    expect(raw.escaped, encode("path"), encode("\\\\end"));
    const auto tool = views(R"({"args":[{"edit":"code\"x\"\n\tpath\\end","next":"other"}]})");
    expect(tool.plain, encode("code"), encode("\"x\"\n\tpa"));
    expect(tool.plain, encode("path"), encode("\\end"));
    expect(tool.plain, encode("doth"), {});
    expect(views(R"(head\nbody)").plain, encode("head"), encode("\nbody"));
    expect(views(R"("head\u0000\uD83D\uDE00")").plain, encode("head"),
           encode(std::string_view("\0\xf0\x9f\x98\x80", 5)));
    expect(views(R"({"edit":"1: aaaa\n2: bbbb\n3: cccc"})").plain, encode("aaaa\n"), encode("bbbb"), 4);
    for (auto bad : {R"(head\q)", R"(head\uD800)", R"(head\u00)"})
        expect(views(bad).plain, encode("head"), encode("\\"), 1);
}

void chains() {
    CopyChain chain;
    chain.add_block(Ids{1,2,3,4,5});
    chain.add_block(Ids{6,7,8,9,10});
    expect(chain, {1,2,3,4}, {5});
    expect(chain, {3,4,5,6}, {});
    expect(chain, {2,3,4,5}, {});
    expect(chain, {2,3,4}, {});
    chain.add_block(Ids{2,3,4,5,6,7,8,9});
    expect(chain, {99,1,2,3,4}, {5,6,7,8,9,10});
    expect(chain, {1,2,3,4}, {}, 0);
    chain.add_block(Ids{1,2,3,4,0});
    expect(chain, {1,2,3,4}, {0});
    chain.add_block(Ids{8,8,8,8,8});
    expect(chain, {8,8,8,8}, Ids(max_draft, 8), 100);
    CopyViews v;
    const Ids ids{0, UINT32_MAX, 42, 900000, UINT32_MAX, 0, 123456789};
    v.add_block(ids, "noncanonical", encode);
    expect(v.original, {0,UINT32_MAX,42,900000}, {UINT32_MAX,0,123456789});
    expect(v.original, encode("nonc"), {});
}
} // namespace

int main() {
    lines();
    json();
    chains();
}
