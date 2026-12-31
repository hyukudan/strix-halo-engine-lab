// strix-router places API requests across independent workers, an admitted
// dual-role pair or a sharded leader. Physical ownership stays on the workers.
// The command line (option table, policy presets) is shared with the launchers: strix/serve/router_cli.hpp.

#include "strix/serve/router_cli.hpp"

#include <exception>
#include <iostream>
#include <string_view>
#include <vector>

int main(int argc, char** argv) {
    try {
        const std::vector<std::string_view> args(argv + 1, argv + argc);
        const auto command = strix::serve::parse_router_command_line(args);
        return strix::serve::run_replica_router(command, std::cout, std::cerr);
    } catch (const std::exception& e) {
        std::cerr << "strix-router: " << e.what() << "\n";
        return 1;
    }
}
