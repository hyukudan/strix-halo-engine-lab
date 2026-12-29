#include "strix/models/magi2/magi2_shard_verify.hpp"

#include <iostream>
#include <string_view>

int main(int argc, char** argv) try {
    if (argc != 2 && !(argc == 3 && std::string_view(argv[2]) == "--sha256")) {
        std::cerr << "usage: magi2_shard_verify DIR [--sha256]\n";
        return 2;
    }
    strix::magi2::ShardVerification options;
    options.verify_sha256 = argc == 3;
    const auto inventory = strix::magi2::verify_shards(argv[1], options);
    std::cout << "Verified " << strix::magi2::shard_count << " shards, "
              << inventory.total_size << " payload bytes"
              << (options.verify_sha256 ? " with SHA-256" : " (structure only)") << '\n';
    return 0;
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
