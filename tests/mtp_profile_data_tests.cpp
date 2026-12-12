#include "strix/profiles/mtp_data.hpp"

#include <fstream>
#include <iostream>
#include <iterator>
#include <string>

int main(int argc, char** argv) {
    if (argc != 2) return 1;
    for (const auto& entry : strix::spec::detail::mtp_model_declarations) {
        std::ifstream file(std::string(argv[1]) + "/" + std::string(entry.model) + ".toml", std::ios::binary);
        const std::string source{std::istreambuf_iterator<char>{file}, std::istreambuf_iterator<char>{}};
        // The generator wraps each complete declaration in one newline on each side.
        if (!file.is_open() || file.bad() || source.empty() || entry.toml != "\n" + source + "\n") {
            std::cerr << "Embedded model declaration differs for " << entry.model << '\n';
            return 1;
        }
    }
    return 0;
}
