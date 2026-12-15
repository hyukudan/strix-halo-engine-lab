#include "strix/ds41_prepared_load.hpp"
#include <charconv>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <string_view>

namespace {
constexpr auto usage = "usage: strix-ds41-prepare-load [--dry-run] MODEL [DIRECTORY|-] RANK|single ep|tp [OVERLAY|-] [LAYERS=40] [packed|dup]";

unsigned number(std::string_view text, const char* field) {
    unsigned value = 0;
    const auto end = text.data() + text.size();
    const auto [pos, error] = std::from_chars(text.data(), end, value);
    if (error != std::errc{} || pos != end) throw std::invalid_argument(std::string("invalid ") + field);
    return value;
}
} // namespace

int main(int argc, char** argv) {
    try {
        if (argc == 2 && std::string_view(argv[1]) == "--help") {
            std::puts(usage);
            return 0;
        }
        const bool dry_run = argc > 1 && std::string_view(argv[1]) == "--dry-run";
        const int model = dry_run ? 2 : 1;
        const int mode_without_destination = model + 2;
        const bool omitted = argc > mode_without_destination &&
            (std::string_view(argv[mode_without_destination]) == "ep" || std::string_view(argv[mode_without_destination]) == "tp");
        const int mode_arg = omitted ? mode_without_destination : mode_without_destination + 1;
        if (argc <= mode_arg || argc > mode_arg + 4) throw std::invalid_argument(usage);
        const std::string_view mode = argv[mode_arg], layout = argc > mode_arg + 3 ? argv[mode_arg + 3] : "packed";
        if ((mode != "ep" && mode != "tp") || (layout != "packed" && layout != "dup")) throw std::invalid_argument("invalid mode/layout");
        // "single": world 1 (one node holds every expert: --transport single); otherwise the pair's rank 0 or 1
        const bool single = std::string_view(argv[mode_arg - 1]) == "single";
        const auto rank = single ? 0U : number(argv[mode_arg - 1], "rank");
        if (rank >= 2) throw std::invalid_argument("rank must be 0, 1 or single");
        if (single && mode == "tp") throw std::invalid_argument("single (world 1) prepares the EP layout only");
        const auto layers = argc > mode_arg + 2 ? number(argv[mode_arg + 2], "layer count") : 40;
        const auto overlay = argc > mode_arg + 1 && std::string_view(argv[mode_arg + 1]) != "-" ? argv[mode_arg + 1] : "";
        strix::ds41::prepared::prepare(argv[model], overlay, omitted ? "" : argv[model + 1],
                                      rank, single ? 1U : 2U, mode == "tp", layout == "packed", layers, dry_run);
        return 0;
    } catch (const std::exception& e) { std::fprintf(stderr, "%s\n", e.what()); return 1; }
}
