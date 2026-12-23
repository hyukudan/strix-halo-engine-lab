#include "strix/serve/skeleton_plan.hpp"

#include <algorithm>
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

    // LIST ending without trailing newline waits for newline or finish().
    {
        PlanParser p;
        check(p.feed("LIST\n2|## A\n3|## B\nEND") == PlanParser::Status::more, "LIST END without NL waits");
        check(p.finish() == PlanParser::Status::complete, "LIST finish() accepts unterminated END");
    }

    // END split across chunk boundary before POINT must become invalid, not complete.
    {
        PlanParser p;
        check(p.feed("LIST\n2|## A\n3|## B\nEND") == PlanParser::Status::more, "END without NL stays more");
        check(p.feed("POINT\n") == PlanParser::Status::invalid, "ENDPOINT must be rejected as invalid");
    }

    // Implicit-open reasoning chunks (thinking_open=true) stay more until </think>.
    {
        PlanParser p(true);
        check(p.feed("thinking about splitting") == PlanParser::Status::more, "implicit open waits");
        check(p.feed(" still reasoning</think>\nSEQ") == PlanParser::Status::sequential,
              "implicit open resolves after </think>");
    }

    // Truncated stream rejected on finish().
    {
        PlanParser p;
        check(p.feed("LIST\n2|## A\n3|## B\n") == PlanParser::Status::more, "missing END stays more");
        check(p.finish() == PlanParser::Status::invalid, "finish() rejects missing END");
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

    // Preserve Python leading indentation on first code line.
    check(strip_code_fence("    return x + 1\n") == "    return x + 1", "leading indent must be preserved");
    check(strip_code_fence("\n\n```py\n    if True:\n        return 1\n```") == "    if True:\n        return 1",
          "fenced python leading indent must be preserved");

    // Strip explicit <think>...</think>, <thinking>...</thinking>, and implicit-open ...</think> before fences.
    check(strip_code_fence("<think>plan it</think>\n```glsl\nvoid main() {}\n```") == "void main() {}",
          "explicit <think> before fence must strip cleanly");
    check(strip_code_fence("<thinking>plan it</thinking>\n```js\nconst x = 1;\n```") == "const x = 1;",
          "explicit <thinking> before fence must strip cleanly");
    check(strip_code_fence("Do not write the whole file.</think>```glsl\nvoid main() {}\n```") == "void main() {}",
          "implicit-open ...</think> before fence must strip cleanly");
    check(strip_code_fence("```\nDo not write the whole file.</think>```glsl\nvoid main() {}\n```") == "void main() {}",
          "seeded fence followed by implicit-open ...</think> and fenced code must strip cleanly");
    check(validate_code_unit("Do not write the whole file.</think>```glsl\nvoid main() {}\n```", reason),
          "valid code after implicit-open </think> must pass");
    check(validate_code_unit("<think>draft</think>\n```js\nconst x = 1;\n```", reason),
          "valid code after <think>...</think> must pass");
    check(!validate_code_unit("<think>still thinking\n```js\nconst x = 1;\n```", reason),
          "unclosed <think> must be rejected");
    check(!validate_code_unit("<thinking>still thinking\nconst x = 1;", reason),
          "unclosed <thinking> must be rejected");
    check(!validate_code_unit("<think>ok</think>```js\nconst x = 1;\n```<think>unclosed", reason),
          "trailing unclosed <think> must be rejected");
    check(!validate_code_unit("draft</think>\n```js\nconst x = 1;\n", reason),
          "unclosed fence after </think> must be rejected");

    // Reject stray fence lines, prose around fences, and unclosed opening fences.
    check(!validate_code_unit("Here is the code:\n```js\nconst x = 1;\n```", reason),
          "leading prose before fence must fail");
    check(!validate_code_unit("```js\nconst x = 1;\n```\nDone!", reason),
          "trailing prose after fence must fail");
    check(!validate_code_unit("```js\nconst x = 1;\n", reason),
          "unclosed opening fence must fail");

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

    // Indented END inside SQL/block must not terminate CODE plan.
    {
        PlanParser sp;
        const std::string sql_raw =
            "CODE\n"
            "@@FILE query.sql\n"
            "CASE WHEN x > 0 THEN 1\n"
            "  END\n"
            "@@UNIT u1|2|SELECT 1;\n"
            "@@UNIT u2|2|SELECT 2;\n"
            "END\n";
        check(sp.feed(sql_raw) == PlanParser::Status::complete, "indented SQL END must not close CODE plan");
        check(sp.plan().units.size() == 2, "expected 2 SQL units after indented END");
    }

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
    check(!is_safe_relative_path("./index.js"), "dot segment unsafe");
    check(!is_safe_relative_path("file.txt."), "trailing dot unsafe");
    check(!is_safe_relative_path("file.txt "), "trailing space unsafe");
    check(!is_safe_relative_path("CON"), "windows reserved CON unsafe");
    check(!is_safe_relative_path("src/NUL.txt"), "windows reserved NUL.txt unsafe");
    check(!is_safe_relative_path("com1"), "windows reserved com1 unsafe");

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
    check(plan.units[0].opening.find("## A") != std::string::npos &&
          plan.units[0].opening.find("## B") != std::string::npos,
          "LIST merge must preserve both openings");

    // CODE merge: only same-file adjacent units, and merged body emitted only once.
    {
        PlanParser cp;
        const std::string code_raw =
            "CODE\n"
            "@@FILE a.js\n"
            "@@UNIT u1|1|first\n"
            "@@UNIT u2|1|second\n"
            "@@FILE b.js\n"
            "@@UNIT u3|1|third\n"
            "END\n";
        check(cp.feed(code_raw) == PlanParser::Status::complete, "CODE merge setup failed");
        SkeletonPlan cplan = cp.plan();
        const std::size_t cmerged = merge_excess_units(cplan, 256U, 128U);
        check(cmerged == 1, "expected 1 same-file CODE merge");
        check(cplan.units.size() == 2, "expected 2 CODE units after merge");
        const std::vector<std::string> bodies = {"BODY_1_2", "BODY_3"};
        const std::string stitched = stitch_contract_plan(cplan, bodies);
        const std::size_t first_pos = stitched.find("BODY_1_2");
        check(first_pos != std::string::npos, "merged body missing");
        check(stitched.find("BODY_1_2", first_pos + 1) == std::string::npos,
              "merged body must not be emitted twice");
        // Attempt to merge across different files (a.js vs b.js) must stop.
        check(merge_excess_units(cplan, 128U, 128U) == 0,
              "CODE merge must not merge across different files");
    }

    // CODE merge: must NOT merge units separated by non-whitespace shell code.
    {
        PlanParser cp;
        const std::string sep_raw =
            "CODE\n"
            "@@FILE classes.hpp\n"
            "class A {\n"
            "@@UNIT a_body|1|int a;\n"
            "};\n"
            "class B {\n"
            "@@UNIT b_body|1|int b;\n"
            "};\n"
            "END\n";
        check(cp.feed(sep_raw) == PlanParser::Status::complete, "CODE separator setup failed");
        SkeletonPlan cplan = cp.plan();
        check(merge_excess_units(cplan, 128U, 128U) == 0,
              "CODE merge must not merge across non-whitespace shell text");
        check(cplan.units.size() == 2, "both units must remain separate");
    }
}

void test_planner_prompt() {
    const std::string p1 = build_v2_planner_prompt(16, true);
    check(p1.find("SEQ  if") != std::string::npos, "allow_seq=true should mention SEQ");
    check(p1.find("2 to 16 lines") != std::string::npos, "max_units should appear in prompt");
    check(p1.find("CODE: \"@@FILE path\", then the real file text, with each large piece replaced by\n"
                  "\"@@UNIT id|size|exact signatures and what it does\". Keep the frame minimal.\n") != std::string::npos,
          "restored concise CODE prompt phrasing missing");
    check(p1.find("Finish with END.") != std::string::npos, "Finish with END. missing");
    check(p1.find("~80-160") == std::string::npos &&
          p1.find("size 10-20") == std::string::npos &&
          p1.find("<= 2x") == std::string::npos &&
          p1.find("<!DOCTYPE html>") == std::string::npos &&
          p1.find("</html>") == std::string::npos,
          "arithmetic sizing rules and literal HTML tags must be absent from concise v2 planner prompt");
    const std::string p2 = build_v2_planner_prompt(8, false);
    check(p2.find("SEQ  if") == std::string::npos, "allow_seq=false should omit SEQ rule");
    check(p2.find("2 to 8 lines") != std::string::npos, "allow_seq=false should keep LIST max_units");

    // Deliverable-type decision order in auto: CODE must appear before LIST, and frame integrity rule must be present.
    const std::size_t code_rule_pos = p1.find("CODE if the deliverable is one or more files or a program");
    const std::size_t list_rule_pos = p1.find("LIST only if the deliverable is prose whose parts can be written separately.");
    check(code_rule_pos != std::string::npos, "auto prompt must include deliverable-type CODE rule");
    check(list_rule_pos != std::string::npos, "auto prompt must include deliverable-type LIST rule");
    check(code_rule_pos < list_rule_pos, "auto prompt must put CODE before LIST");
    const std::string frame_rule =
        "The frame must be the complete valid file once units are filled in: units sit inside\n"
        "their wrappers (e.g. script tags), closers come after the last unit, never abbreviate with \"...\".\n";
    check(p1.find(frame_rule) != std::string::npos, "auto prompt must include frame integrity rule");

    // Fixed plan_class == code: describe ONLY CODE grammar.
    const std::string p_code = build_v2_planner_prompt(8, true, PlanClassHint::code);
    check(p_code.find("First line: CODE") != std::string::npos, "code-only prompt must specify CODE");
    check(p_code.find("@@FILE") != std::string::npos && p_code.find("@@UNIT") != std::string::npos,
          "code-only prompt must include CODE grammar");
    check(p_code.find(frame_rule) != std::string::npos, "code-only prompt must include frame integrity rule");
    check(p_code.find("LIST") == std::string::npos && p_code.find("SEQ") == std::string::npos,
          "code-only prompt must omit LIST and SEQ");
    check(p_code.find("<!DOCTYPE html>") == std::string::npos && p_code.find("</html>") == std::string::npos,
          "code-only prompt must avoid literal HTML tags");

    // Fixed plan_class == list: describe ONLY LIST grammar.
    const std::string p_list = build_v2_planner_prompt(8, true, PlanClassHint::list);
    check(p_list.find("First line: LIST") != std::string::npos, "list-only prompt must specify LIST");
    check(p_list.find("2 to 8 lines") != std::string::npos, "list-only prompt must include max_units");
    check(p_list.find("CODE") == std::string::npos &&
          p_list.find("@@FILE") == std::string::npos &&
          p_list.find("@@UNIT") == std::string::npos &&
          p_list.find("SEQ") == std::string::npos,
          "list-only prompt must omit CODE and SEQ");

    // LIST parser must reject outline lines starting with @@UNIT or @@FILE (with or without size|).
    for (const char* bad_list : {
             "LIST\n5|@@UNIT gl_core|5|init\n5|Normal\nEND\n",
             "LIST\n5|  @@FILE index.html\n5|Normal\nEND\n",
             "LIST\n@@UNIT gl_core|5|init\n5|Normal\nEND\n",
             "LIST\n@@FILE index.html\n5|Normal\nEND\n"
         }) {
        PlanParser bad_p;
        check(bad_p.feed(bad_list) == PlanParser::Status::invalid,
              "LIST parser must reject @@UNIT / @@FILE directive lines");
    }
}

void test_compact_code_contract() {
    // HTML: verify placeholder order, decisions, shell constants, and no raw @@ markers.
    {
        const std::string raw =
            "CODE\n"
            "=Use WebGL2\n"
            "@@FILE index.html\n"
            "<!DOCTYPE html>\n"
            "<html><body><canvas id=\"c\"></canvas><script>\n"
            "const LOOP = 24;\n"
            "@@UNIT gl_core|12|initGL(canvas) -> gl\n"
            "@@UNIT shaders|14|createShaders(gl) -> program\n"
            "</script></body></html>\n"
            "END\n";
        PlanParser p;
        check(p.feed(raw) == PlanParser::Status::complete, "compact contract plan parse failed");
        const std::string compact = build_compact_code_contract(p.plan());
        check(compact.find("Use WebGL2") != std::string::npos, "compact contract missing decision");
        check(compact.find("const LOOP = 24;") != std::string::npos, "compact contract missing shell constant");
        check(compact.find("gl_core: initGL(canvas) -> gl") != std::string::npos, "compact contract missing unit gl_core");
        check(compact.find("shaders: createShaders(gl) -> program") != std::string::npos, "compact contract missing unit shaders");
        check(compact.find("@@FILE") == std::string::npos && compact.find("@@UNIT") == std::string::npos,
              "compact contract must not leak @@FILE/@@UNIT markers");

        const auto pos_script = compact.find("<script>");
        const auto pos_u0 = compact.find("[unit gl_core here]");
        const auto pos_u1 = compact.find("[unit shaders here]");
        const auto pos_end_script = compact.find("</script>");
        check(pos_script != std::string::npos && pos_u0 != std::string::npos &&
              pos_u1 != std::string::npos && pos_end_script != std::string::npos,
              "compact contract must emit in-place unit placeholders inside shell");
        check(pos_script < pos_u0 && pos_u0 < pos_u1 && pos_u1 < pos_end_script,
              "compact contract unit placeholders must preserve shell order");

        // Verify shell truncation cap works.
        const std::string capped = build_compact_code_contract(p.plan(), 32U);
        check(capped.find("...\n") != std::string::npos, "compact contract should truncate oversized shell");
        check(capped.find("shaders: createShaders(gl) -> program") != std::string::npos,
              "unit list must still be preserved when shell is truncated");
    }

    // Python: verify leading indentation is preserved on both shell lines and unit placeholders.
    {
        const std::string py_raw =
            "CODE\n"
            "@@FILE model.py\n"
            "class Foo:\n"
            "    def __init__(self):\n"
            "        self.x = 0\n"
            "    @@UNIT methods|10|def bar(self) -> int\n"
            "    @@UNIT helpers|10|def baz(self) -> int\n"
            "END\n";
        PlanParser p;
        check(p.feed(py_raw) == PlanParser::Status::complete, "python compact contract parse failed");
        const std::string compact = build_compact_code_contract(p.plan());
        check(compact.find("class Foo:\n    def __init__(self):\n        self.x = 0\n    [unit methods here]\n    [unit helpers here]\n") != std::string::npos,
              "compact contract must preserve Python indentation and in-place unit placeholder order");
    }
}

void test_html_premature_close_handling() {
    // Case A: trailing shell already has </body></html>, unit 0 prematurely emits </body></html>.
    {
        const std::string raw =
            "CODE\n"
            "@@FILE index.html\n"
            "<!DOCTYPE html>\n<html>\n"
            "@@UNIT html_css|6|Head styles and canvas\n"
            "@@UNIT gl_core|12|WebGL2 core\n"
            "@@UNIT main|10|Main loop\n"
            "</body></html>\n"
            "END\n";
        PlanParser p;
        check(p.feed(raw) == PlanParser::Status::complete, "HTML premature close plan A failed");
        const std::vector<std::string> bodies = {
            "<head><style>body{margin:0}</style></head><body><canvas id=\"c\"></canvas></body></html>",
            "",
            "<script>main();</script>"
        };
        const std::string stitched = stitch_contract_plan(p.plan(), bodies);
        const auto pos_missing = stitched.find("<!-- STRIX_MISSING_UNIT: gl_core -->");
        const auto pos_script = stitched.find("<script>main();</script>");
        const auto pos_close = stitched.find("</html>");
        check(pos_missing != std::string::npos && pos_script != std::string::npos && pos_close != std::string::npos,
              "HTML case A missing expected sections");
        check(pos_missing < pos_close && pos_script < pos_close,
              "sibling units and STRIX_MISSING_UNIT must appear before </html>");
        check(stitched.find("</html>", pos_close + 1) == std::string::npos,
              "HTML case A must not contain duplicate </html>");
    }

    // Case B: trailing shell omits </body></html>, unit 0 prematurely emits </body></html> -> deferred to end.
    {
        const std::string raw =
            "CODE\n"
            "@@FILE page.html\n"
            "<!DOCTYPE html>\n<html>\n"
            "@@UNIT shell_u|6|Body markup\n"
            "@@UNIT script_u|10|Script logic\n"
            "END\n";
        PlanParser p;
        check(p.feed(raw) == PlanParser::Status::complete, "HTML premature close plan B failed");
        const std::vector<std::string> bodies = {
            "<body><div id=\"app\"></div></body></html>",
            "<script>boot();</script>"
        };
        const std::string stitched = stitch_contract_plan(p.plan(), bodies);
        const auto pos_script = stitched.find("<script>boot();</script>");
        const auto pos_close = stitched.find("</html>");
        check(pos_script != std::string::npos && pos_close != std::string::npos,
              "HTML case B missing script or deferred </html>");
        check(pos_script < pos_close, "deferred </html> must appear after sibling units");
    }

    // Case C (P2-3): trailing shell has </html> WITHOUT </body>, unit 0 emits </body></html> -> </body> inserted BEFORE </html>.
    {
        const std::string raw =
            "CODE\n"
            "@@FILE order.html\n"
            "<!DOCTYPE html>\n<html>\n"
            "@@UNIT u0|6|Body markup\n"
            "@@UNIT u1|10|Script logic\n"
            "</html>\n"
            "END\n";
        PlanParser p;
        check(p.feed(raw) == PlanParser::Status::complete, "HTML case C parse failed");
        const std::vector<std::string> bodies = {
            "<body><div id=\"app\"></div></body></html>",
            "<script>boot();</script>"
        };
        const std::string stitched = stitch_contract_plan(p.plan(), bodies);
        const auto pos_script = stitched.find("<script>boot();</script>");
        const auto pos_body = stitched.find("</body>");
        const auto pos_html = stitched.find("</html>");
        check(pos_script != std::string::npos && pos_body != std::string::npos && pos_html != std::string::npos,
              "HTML case C missing expected tags");
        check(pos_script < pos_body && pos_body < pos_html,
              "deferred </body> must be inserted after sibling units and before </html>");
        check(stitched.find("</body>", pos_body + 1) == std::string::npos &&
              stitched.find("</html>", pos_html + 1) == std::string::npos,
              "HTML case C must not duplicate </body> or </html>");
    }

    // Case D (P2-3): no trailing shell closers, unit 0 emits </body></html> AND final unit 1 also emits </body></html> -> no duplicates.
    {
        const std::string raw =
            "CODE\n"
            "@@FILE dedup.html\n"
            "<!DOCTYPE html>\n<html>\n"
            "@@UNIT u0|6|Body markup\n"
            "@@UNIT u1|10|Final script and close\n"
            "END\n";
        PlanParser p;
        check(p.feed(raw) == PlanParser::Status::complete, "HTML case D parse failed");
        const std::vector<std::string> bodies = {
            "<body><canvas id=\"c\"></canvas></body></html>",
            "<script>run();</script></body></html>"
        };
        const std::string stitched = stitch_contract_plan(p.plan(), bodies);
        const auto pos_body = stitched.find("</body>");
        const auto pos_html = stitched.find("</html>");
        check(pos_body != std::string::npos && pos_html != std::string::npos && pos_body < pos_html,
              "HTML case D missing closing tags");
        check(stitched.find("</body>", pos_body + 1) == std::string::npos &&
              stitched.find("</html>", pos_html + 1) == std::string::npos,
              "HTML case D must not emit duplicate deferred </body></html> when final unit closes them");
    }

    // Case E (P2-4): trailing shell closes </script></body></html>; unit 0 emits premature </script></body></html> and unit 1 emits </body>.
    {
        const std::string raw =
            "CODE\n"
            "@@FILE script.html\n"
            "<!DOCTYPE html>\n<html><body><script>\n"
            "@@UNIT a|8|Helper A\n"
            "@@UNIT b|8|Helper B\n"
            "</script></body></html>\n"
            "END\n";
        PlanParser p;
        check(p.feed(raw) == PlanParser::Status::complete, "HTML case E parse failed");
        const std::vector<std::string> bodies = {
            "function a() { return 1; }\n</script></body></html>",
            "function b() { return 2; }\n</body>"
        };
        const std::string stitched = stitch_contract_plan(p.plan(), bodies);
        const auto pos_a = stitched.find("function a()");
        const auto pos_b = stitched.find("function b()");
        const auto pos_end_script = stitched.find("</script>");
        const auto pos_end_body = stitched.find("</body>");
        const auto pos_end_html = stitched.find("</html>");
        check(pos_a != std::string::npos && pos_b != std::string::npos &&
              pos_end_script != std::string::npos && pos_end_body != std::string::npos &&
              pos_end_html != std::string::npos,
              "HTML case E missing expected parts");
        check(pos_a < pos_b && pos_b < pos_end_script && pos_end_script < pos_end_body && pos_end_body < pos_end_html,
              "HTML case E must strip premature </script></body></html> and </body> so both functions stay inside <script>");
        check(stitched.find("</script>", pos_end_script + 1) == std::string::npos &&
              stitched.find("</body>", pos_end_body + 1) == std::string::npos &&
              stitched.find("</html>", pos_end_html + 1) == std::string::npos,
              "HTML case E must not duplicate closing tags");
    }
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
    test_compact_code_contract();
    test_html_premature_close_handling();
    std::cout << "PASS: all skeleton_plan tests passed\n";
    return 0;
}
