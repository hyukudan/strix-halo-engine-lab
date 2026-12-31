#include "strix/weight/rot_lut_sensitivity.hpp"
#include "strix/weight/rot_lut_auto_plan.hpp"

#include <array>
#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <string_view>

namespace {
namespace ap = strix::weight::rot_lut::auto_plan;
using strix::weight::rot_lut::family::Stage;
using strix::weight::rot_lut::sensitivity::SensitivityTable;
using strix::weight::rot_lut::sensitivity::quantize_bpw;

#define CHECK(expr) do { if (!(expr)) throw std::runtime_error(#expr); } while (false)

void test_tsv_lookup() {
    SensitivityTable table;
    CHECK(SensitivityTable::parse(
        "# calibration\r\n"
        "blk.3.gate_proj\t5.5\n"
        "3:gate_proj\t4\n"
        "layer.3.gate_proj\t3.25\n"
        "model.layers.3.experts.gate_proj.weight\t2.75\n"
        "model.layers.3.experts.gate_proj.weight#7\t4\t0.125\t225", table));
    CHECK(table.size() == 5);
    constexpr auto bank = "model.layers.3.experts.gate_proj.weight";
    constexpr auto expert = "model.layers.3.experts.gate_proj.weight#7";
    const auto* row = table.find(expert, bank);
    CHECK(row && row->target_bpw == 4 && row->sensitivity == 0.125);
    CHECK(table.bits_for(expert, bank) == 225U);
    CHECK(table.bits_for("model.layers.3.experts.gate_proj.weight#8", bank) == 275U);
    CHECK(table.bits_for("layers.3.gate_proj.weight#8") == 325U);
    CHECK(!table.bits_for("layers.4.gate_proj.weight"));
}

void test_json_and_errors() {
    SensitivityTable table;
    CHECK(SensitivityTable::parse(R"([
        {"key":"3:up_proj","target_bpw":2.5,"sensitivity":0.25},
        {"key":"blk.3.up_proj","bits_override":6}
    ])", table));
    const auto* row = table.find("layers.3.up_proj.weight");
    CHECK(row && row->sensitivity == 0.25);
    CHECK(table.bits_for("layers.3.up_proj.weight") == 275U);

    CHECK(SensitivityTable::parse(R"({"tensor":"blk.3.up_proj","bits":6}
{"name":"head","bpw":3.0})", table));
    CHECK(table.bits_for("layers.3.up_proj.weight") == 6U);
    CHECK(table.bits_for("head") == 325U);

    for (auto bad : {"head\t4\nbad\tnan", R"({"key":"head"})", R"({"key":"head","bits":2.5})"}) {
        std::string error;
        CHECK(!SensitivityTable::parse(bad, table, &error));
        CHECK(!error.empty());
        CHECK(table.bits_for("head") == 325U);
    }
}

void test_score_adjustment() {
    SensitivityTable table;
    CHECK(SensitivityTable::parse("hot\t2.4\t0.5\ncold\t2.4\nfixed\t2.4\t1\t225", table));
    constexpr std::array<unsigned, 3> widths{225, 275, 325};
    CHECK(table.bits_for("hot", "", widths) == 225U);
    CHECK(table.bits_for("hot", "", widths, {}, "", 0.5) == 275U);
    CHECK(table.bits_for("cold", "", widths, {}, "", 0.5) == 225U);
    CHECK(table.bits_for("fixed", "", widths, {}, "", 1.0) == 225U);
    CHECK(!table.bits_for("missing", "", widths, {}, "", 1.0));
}

void test_quantization() {
    CHECK(quantize_bpw(1.75) == 225U);
    CHECK(quantize_bpw(4.5) == 4U);
    struct Boundary { double bpw; unsigned below; unsigned at; };
    for (auto [bpw, below, at] : {Boundary{2.50, 225, 275}, Boundary{3.00, 275, 325},
                                  Boundary{3.69, 325, 4}, Boundary{5.13, 4, 6}}) {
        CHECK(quantize_bpw(std::nextafter(bpw, 0.0)) == below);
        CHECK(quantize_bpw(bpw) == at);
        CHECK(quantize_bpw(std::nextafter(bpw, 6.0)) == at);
    }
    constexpr std::array allowed{225U, 325U, 4U};
    CHECK(quantize_bpw(2.75, allowed) == 325U);
    CHECK(quantize_bpw(3.625, allowed) == 4U);
}

void test_s2_fallback() {
    using ap::Mix;
    CHECK(ap::parse_mix("sensitivity") == Mix::sensitivity);
    CHECK(ap::mix_name(Mix::sensitivity) == "sensitivity");
    const auto check = [](Stage stage, std::string_view tensor, unsigned expected) {
        const auto baseline = ap::bits_of(Mix::s2, stage, tensor, 12);
        CHECK(baseline == expected);
        CHECK(ap::bits_of(Mix::sensitivity, stage, tensor, 12) == baseline);
    };
    check(Stage::moe, "layers.1.ffn.w1.weight", 325);
    check(Stage::moe, "layers.2.ffn.w1.weight", 275);
    check(Stage::moe, "layers.5.ffn.w3.weight", 275);
    check(Stage::moe, "layers.6.ffn.w3.weight", 325);
    check(Stage::moe, "layers.3.ffn.w2.weight", 325);
    check(Stage::dense, "layers.3.attn.q_proj.weight", 6);
    check(Stage::head, "lm_head.weight", 6);
}
}  // namespace

int main() {
    try {
        test_tsv_lookup();
        test_json_and_errors();
        test_score_adjustment();
        test_quantization();
        test_s2_fallback();
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAIL rot_lut_sensitivity: %s\n", e.what());
        return 1;
    }
    std::puts("PASS rot_lut_sensitivity");
}
