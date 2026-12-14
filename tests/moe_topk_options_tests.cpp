#include "strix/profile/model_preset.hpp"
#include "strix/profile/moe_expansion.hpp"

#include <iostream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace {
namespace width = strix::profile::moe_expansion;
using strix::moe::NormScale;
using strix::profile::Name;

void check(bool value, const char* message) {
    if (!value) throw std::runtime_error(message);
}

template<class Call>
void refuses(Call call) {
    try { call(); }
    catch (const std::invalid_argument&) { return; }
    throw std::runtime_error("expected width refusal");
}

width::Request parse(std::vector<std::string> arguments) {
    width::Request request;
    request.extract(arguments);
    return request;
}

void options() {
    for (const char* value : {"", "0", "00", "-1", "+12", "10 ", " 12", "12x", "12.5", "17", "4294967297"})
        refuses([&] { (void)parse({"--moe-topk", value}); });
    refuses([] { (void)parse({"--moe-topk"}); });
    refuses([] { (void)parse({"--moe-topk", "10", "--moe-topk=12"}); });
    refuses([] { (void)parse({"--moe-norm-scale=none", "--moe-norm-scale", "off"}); });
    refuses([] { (void)parse({"--moe-norm-scale=eq4"}); });
    refuses([] { (void)parse({"--moe-norm-scale", "alpha"}); });
    refuses([] { (void)parse({"--moe-topk=off", "--moe-norm-scale", "eq4"}); });
    std::vector<std::string> tail{"42", "--moe-norm-scale=eq4", "--top-k", "5", "--moe-topk", "16", "--no-mtp"};
    width::Request r;
    r.extract(tail);
    check(tail == std::vector<std::string>{"42", "--top-k", "5", "--no-mtp"}, "sampler or operands consumed");
    check(r.width == 16 && r.scale == NormScale::eq4, "tail options lost");
    const auto overlay = [](width::Request cli) {
        std::vector<std::string> local{"--no-mtp", "--moe-topk=12", "--moe-norm-scale=eq4"};
        cli.inherit(local);
        check(local == std::vector<std::string>{"--no-mtp"}, "local launch passed duplicate controls");
        return cli;
    };
    const auto off = overlay(parse({"--moe-topk=off"}));
    check(off.width == 0U && !off.scale, "off must cancel both inherited controls");
    const auto plain = overlay(parse({"--moe-norm-scale=none"}));
    check(plain.width == 12U && plain.scale == NormScale::none, "CLI scale wins over launch defaults");
    check(overlay({}).scale == NormScale::eq4, "local launch policy not inherited");
}

void model_routes(const std::string& root) {
    const auto model = [&](std::string_view name) {
        return strix::model_description::load(root + "/models/" + std::string(name) + ".toml");
    };
    const auto qwen = model("qwen4-35b-a3b");
    for (const auto& r : {width::Request{}, parse({"--moe-topk", "off"}), parse({"--moe-norm-scale=none"}),
                           parse({"--moe-topk=8", "--moe-norm-scale=eq4"})}) {
        const auto d = width::launch(r, &qwen, "hip");
        check(!d.active() && !strix::moe::expansion_identity(d.plan), "bypass acquired an identity");
        if (r.given()) check(d.executed_k() == 8 && d.plan.scale == NormScale::none, "bypass changed width or scale");
    }
    const auto control = width::launch(parse({"--moe-topk=8", "--moe-norm-scale=eq4"}), &qwen, "hip");
    const auto preset = strix::profile::resolve_model_preset(qwen, Name::quality, "hip", {}, control);
    check(preset.levers == Name::standard && !preset.config.find("loop"), "native quality comparison is exact-base");
    for (const auto k : {10U, 12U, 16U}) {
        for (const auto s : {"none", "eq4"}) {
            const auto request = parse({"--moe-topk", std::to_string(k), "--moe-norm-scale", s});
            const auto d = width::launch(request, &qwen, "hip");
            check(d.active() && d.trained_k == 8 && d.executed_k() == k && width::word(d.plan.scale) == s,
                  "described target policy");
            check(!d.json().find("draft"), "model-only inspection claimed a runtime drafter decision");
            std::vector<std::string> forwarded;
            d.forward(forwarded);
            check(width::launch(parse(forwarded), &qwen, "hip").plan == d.plan, "forwarded policy");
            for (const auto tier : {Name::standard, Name::fast, Name::turbo, Name::quality}) {
                const auto p = strix::profile::resolve_model_preset(qwen, tier, "hip", {}, d);
                const auto* report = p.config.find("moe_expansion");
                check(report && report->dump() == d.json().dump(), "tier changed width");
                check(p.requested == tier && p.levers == strix::profile::arithmetic_base(tier), "arithmetic base");
                check(!p.config.find("loop") && p.config.find("quality"), "width implied a loop");
            }
        }
    }
    refuses([&] { (void)strix::profile::resolve_model_preset(qwen, Name::quality, "hip"); });
    refuses([&] { (void)width::launch(parse({"--moe-topk=12"}), &qwen, "cuda"); });
    for (const auto k : {"4", "9", "13"}) refuses([&] { (void)width::launch(parse({"--moe-topk", k}), &qwen, "hip"); });
    check(width::launch(parse({"--moe-topk=12"}), &qwen, "hip").plan.scale == NormScale::none, "implicit scaling");
    for (const auto& [id, native] : std::vector<std::pair<std::string, unsigned>>{
            {"qwen3.8-flash-next", 10}, {"inkling2-mini", 8}, {"inkling2-small", 8},
            {"minimax-m3.1-flash", 4}, {"glm-5.3-flash", 8}, {"ernie-5.5-flash-preview", 10},
            {"hy4-flash", 16}, {"deepseek-v4.1-flash", 6}}) {
        const auto other = model(id);
        const auto bypass = width::launch(parse({"--moe-topk", std::to_string(native), "--moe-norm-scale=eq4"}), &other, "hip");
        check(!bypass.active() && bypass.trained_k == native, "family native bypass");
        for (const auto mode : {"none", "eq4"})
            refuses([&] { (void)width::launch(parse({"--moe-topk=12", "--moe-norm-scale", mode}), &other, "hip"); });
    }
}
}  // namespace

int main(int argc, char** argv) try {
    check(argc == 2, "expected source root");
    options();
    model_routes(argv[1]);
    std::cout << "MoE width options and model admission passed\n";
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
