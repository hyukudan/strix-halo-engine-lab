#include "strix/serve/skeleton_plan.hpp"

#include <iostream>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

using namespace strix::serve;

namespace {

void check(bool ok, const char* msg) {
    if (!ok) {
        std::cerr << "FAIL: " << msg << "\n";
        throw std::runtime_error(msg);
    }
}

void test_seq_early_detection() {
    {
        PlanParser p;
        check(p.feed("S") == PlanParser::Status::more, "S should request more");
        check(p.feed("E") == PlanParser::Status::more, "SE should request more");
        check(p.feed("Q") == PlanParser::Status::sequential, "SEQ should return sequential immediately");
        check(p.plan().kind == PlanClass::sequential, "plan kind should be sequential");
        check(p.feed("\nextra ignored") == PlanParser::Status::sequential, "terminal status stays sequential");
    }
    {
        PlanParser p;
        check(p.feed("<think>hmm</think>\nSEQ\n") == PlanParser::Status::sequential,
              "SEQ after </think> should be sequential");
    }
    {
        PlanParser p;
        check(p.feed("<thinking>reasoning</thinking>  SEQ") == PlanParser::Status::sequential,
              "SEQ after </thinking> should be sequential");
    }
    {
        PlanParser p;
        check(p.feed("<thi") == PlanParser::Status::more, "partial <think> should request more");
        check(p.feed("nk>plan") == PlanParser::Status::more, "open <think> should request more");
        check(p.feed("</think>\nSEQ") == PlanParser::Status::sequential, "chunked </think> then SEQ");
    }
}

void test_list_plan_and_streaming() {
    const std::string raw =
        "LIST\r\n"
        "=Recommend PostgreSQL; prices in EUR\r\n"
        "=Use 2026 benchmarks\r\n"
        "3|## Rendimiento\r\n"
        "2|## Coste\r\n"
        "4|3. **Operación**\r\n"
        "1|## Recomendación\r\n"
        "END\r\n";

    // Single-shot parse.
    {
        PlanParser p;
        check(p.feed(raw) == PlanParser::Status::complete, "LIST should complete");
        const auto& plan = p.plan();
        check(plan.kind == PlanClass::sections, "kind should be sections");
        check(plan.decisions.size() == 2, "expected 2 decisions");
        check(plan.decisions[0] == "Recommend PostgreSQL; prices in EUR", "decision 0 mismatch");
        check(plan.units.size() == 4, "expected 4 units");
        check(plan.units[0].size == 3 && plan.units[0].opening == "## Rendimiento", "unit 0 mismatch");
        check(plan.units[1].size == 2 && plan.units[1].opening == "## Coste", "unit 1 mismatch");
        check(plan.units[2].size == 4 && plan.units[2].opening == "3. **Operación**", "unit 2 mismatch");
        check(plan.units[3].size == 1 && plan.units[3].opening == "## Recomendación", "unit 3 mismatch");
    }

    // Chunk-by-chunk streaming (3 bytes at a time, splitting CRLF and END).
    {
        PlanParser p;
        PlanParser::Status st = PlanParser::Status::more;
        for (std::size_t i = 0; i < raw.size(); i += 3) {
            st = p.feed(std::string_view(raw).substr(i, std::min<std::size_t>(3, raw.size() - i)));
            if (st != PlanParser::Status::more) {
                break;
            }
        }
        check(st == PlanParser::Status::complete, "chunked LIST should complete");
        check(p.plan().units.size() == 4, "chunked LIST should have 4 units");
    }

    // Truncated / missing END stays in Status::more with complete lines preserved.
    {
        PlanParser p;
        check(p.feed("LIST\n3|## A\n2|## B\n") == PlanParser::Status::more, "missing END must stay more");
        check(p.plan().units.size() == 2, "complete lines should be preserved before END");
    }

    // LIST ending without trailing newline after END.
    {
        PlanParser p;
        check(p.feed("LIST\n2|## A\n3|## B\nEND") == PlanParser::Status::complete, "LIST END without NL completes");
    }

    // LIST with < 2 units rejected.
    {
        PlanParser p;
        check(p.feed("LIST\n2|## OnlyOne\nEND\n") == PlanParser::Status::invalid, "LIST < 2 units invalid");
    }
}

void test_code_single_file_html() {
    const std::string raw =
        "CODE\n"
        "=Y is up, units are metres\n"
        "@@FILE index.html\n"
        "<!DOCTYPE html><html><body><canvas id=\"c\"></canvas><script type=\"module\">\n"
        "const LOOP = 24;\n"
        "@@UNIT tree|9|function buildTree(rng) -> Group; trunk, limbs\n"
        "@@UNIT pond|6|function buildPond() -> {mesh, update(t)}\n"
        "@@UNIT main|4|function main(); calls buildTree and buildPond\n"
        "main();\n"
        "</script></body></html>\n"
        "END\n";

    PlanParser p;
    check(p.feed(raw) == PlanParser::Status::complete, "HTML CODE plan should complete");
    const auto& plan = p.plan();
    check(plan.kind == PlanClass::contract, "kind should be contract");
    check(plan.decisions.size() == 1, "expected 1 decision");
    check(plan.units.size() == 3, "expected 3 units");
    check(plan.units[0].id == "tree" && plan.units[0].size == 9, "unit tree mismatch");
    check(plan.units[1].id == "pond" && plan.units[1].size == 6, "unit pond mismatch");
    check(plan.units[2].id == "main" && plan.units[2].size == 4, "unit main mismatch");

    // Fence stripping and validation.
    std::string reason;
    const std::string fenced_tree = "```js\nfunction buildTree(rng) { return 1; }\n```";
    check(strip_code_fence(fenced_tree) == "function buildTree(rng) { return 1; }", "fence strip mismatch");
    check(validate_code_unit(fenced_tree, reason), "valid fenced tree should pass");

    check(!validate_code_unit("```\n   \n```", reason), "empty fenced unit should fail");
    check(!validate_code_unit("function x() {}\n@@UNIT y|1|z", reason), "leftover @@UNIT should fail");
    check(!validate_code_unit("@@FILE a.js", reason), "leftover @@FILE should fail");

    // Stitch with empty unit 1 -> emits visible HTML comment stub.
    const std::vector<std::string> bodies = {
        fenced_tree,
        "```js\n   \n```",
        "function main() { buildTree(); }"
    };
    const std::string stitched = stitch_contract_plan(plan, bodies);
    check(stitched.find("<!DOCTYPE html>") == 0, "single-file HTML should not add wrapper header");
    check(stitched.find("function buildTree(rng) { return 1; }") != std::string::npos, "tree body missing");
    check(stitched.find("<!-- STRIX_MISSING_UNIT: pond -->") != std::string::npos, "HTML comment stub missing");
    check(stitched.find("function main() { buildTree(); }") != std::string::npos, "main body missing");
    check(stitched.find("</script></body></html>") != std::string::npos, "closing shell missing");
}

void test_code_multi_file() {
    const std::string raw =
        "CODE\n"
        "=Use PostgreSQL dialect\n"
        "@@FILE include/math.hpp\n"
        "#pragma once\n"
        "@@UNIT vec|4|struct Vec3 { float x, y, z; };\n"
        "@@FILE scripts/train.py\n"
        "import math\n"
        "@@UNIT loop|5|def train_loop(): pass\n"
        "@@FILE sql/schema.sql\n"
        "@@UNIT tbl|3|CREATE TABLE metrics(...);\n"
        "END\n";

    PlanParser p;
    check(p.feed(raw) == PlanParser::Status::complete, "multi-file CODE plan should complete");
    check(p.plan().units.size() == 3, "expected 3 units across 3 files");

    const std::vector<std::string> bodies = {
        "struct Vec3 { float x, y, z; };",
        "",
        ""
    };
    const std::string stitched = stitch_contract_plan(p.plan(), bodies);
    check(stitched.find("// FILE: include/math.hpp") != std::string::npos, "cpp file header missing");
    check(stitched.find("# FILE: scripts/train.py") != std::string::npos, "py file header missing");
    check(stitched.find("# STRIX_MISSING_UNIT: loop") != std::string::npos, "py comment stub missing");
    check(stitched.find("-- FILE: sql/schema.sql") != std::string::npos, "sql file header missing");
    check(stitched.find("-- STRIX_MISSING_UNIT: tbl") != std::string::npos, "sql comment stub missing");
}

void test_security_and_invalid_rejections() {
    // Path safety checks.
    check(is_safe_relative_path("index.html"), "simple filename should be safe");
    check(is_safe_relative_path("src/serve/foo.cpp"), "nested relative path should be safe");
    check(!is_safe_relative_path(""), "empty path unsafe");
    check(!is_safe_relative_path("../escape.js"), "parent traversal unsafe");
    check(!is_safe_relative_path("a/../../escape.js"), "nested traversal unsafe");
    check(!is_safe_relative_path("/etc/passwd"), "absolute unix path unsafe");
    check(!is_safe_relative_path("\\windows\\system32"), "leading backslash unsafe");
    check(!is_safe_relative_path("C:\\evil"), "windows drive path unsafe");
    check(!is_safe_relative_path("c:relative.txt"), "windows drive-relative path unsafe");
    check(!is_safe_relative_path("bad\x01name.js"), "control char unsafe");
    check(!is_safe_relative_path("bad\nname.js"), "newline unsafe");
    check(!is_safe_relative_path("dir/"), "trailing slash unsafe");

    // Duplicate unit ID.
    {
        PlanParser p;
        const std::string dup =
            "CODE\n@@FILE a.js\n@@UNIT u1|2|first\n@@UNIT u1|3|second\nEND\n";
        check(p.feed(dup) == PlanParser::Status::invalid, "duplicate unit ID must fail");
    }
    // Unsafe path in @@FILE.
    {
        PlanParser p;
        const std::string bad =
            "CODE\n@@FILE ../escape.js\n@@UNIT u1|2|a\n@@UNIT u2|2|b\nEND\n";
        check(p.feed(bad) == PlanParser::Status::invalid, "unsafe @@FILE path must fail");
    }
    // CODE with < 2 units.
    {
        PlanParser p;
        const std::string few =
            "CODE\n@@FILE a.js\n@@UNIT u1|2|only\nEND\n";
        check(p.feed(few) == PlanParser::Status::invalid, "CODE < 2 units must fail");
    }
    // Invalid first word.
    {
        PlanParser p;
        check(p.feed("JSON\n{}\n") == PlanParser::Status::invalid, "unknown plan class must fail");
    }
}

void test_budgets_and_merging() {
    SkeletonPlan plan;
    plan.kind = PlanClass::sections;
    plan.units = {
        {"0", "## A", "", 1},
        {"1", "## B", "", 3},
        {"2", "## C", "", 2},
        {"3", "## D", "", 4},
    };

    const std::uint32_t total = 2000;
    const auto budgets = split_weighted_budgets(plan, total, 128U);
    check(budgets.size() == 4, "budget count mismatch");
    const std::uint32_t sum = std::accumulate(budgets.begin(), budgets.end(), 0U);
    check(sum <= total, "budget sum must be <= total_budget");
    check(sum == total - (total / 8U), "budget sum should equal pool (7/8 reserve held back)");
    for (const auto b : budgets) {
        check(b >= 128U, "each budget must satisfy min_unit_tokens floor");
    }
    check(budgets[3] > budgets[1] && budgets[1] > budgets[2] && budgets[2] > budgets[0],
          "budgets should follow unit size weights");

    // Merge excess units when units.size() * min_unit_tokens > total_budget.
    const std::size_t merged = merge_excess_units(plan, 300U, 128U);
    check(merged == 2, "expected 2 merges (4 -> 2 for 300 budget at 128 min)");
    check(plan.units.size() == 2, "expected 2 units remaining");
    check(plan.units[0].size + plan.units[1].size == 10, "merged sizes must be preserved");
}

void test_planner_prompt() {
    const std::string p1 = build_v2_planner_prompt(16, true);
    check(p1.find("SEQ") != std::string::npos, "allow_seq=true should mention SEQ");
    check(p1.find("2 to 16 lines") != std::string::npos, "max_units should appear in prompt");
    const std::string p2 = build_v2_planner_prompt(8, false);
    check(p2.find("SEQ  if") == std::string::npos, "allow_seq=false should omit SEQ rule");
}

} // namespace

int main() {
    test_seq_early_detection();
    test_list_plan_and_streaming();
    test_code_single_file_html();
    test_code_multi_file();
    test_security_and_invalid_rejections();
    test_budgets_and_merging();
    test_planner_prompt();
    std::cout << "PASS: all skeleton_plan tests passed\n";
    return 0;
}
