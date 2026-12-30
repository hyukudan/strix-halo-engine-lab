#include "h3/dist/image_execution.hpp"
#include <fstream>
#include <sstream>

namespace d = strix::h3::dist;

void require(bool ok) {
    if (!ok) throw std::runtime_error("image execution assertion failed");
}

int main() {
    for (auto rows : {128U, 255U}) {
        require(d::image_split(rows, true, false).cut == d::Split::of(rows).cut);
        try {
            d::image_split(rows, true, true);
            require(false);
        } catch (const std::invalid_argument&) {}
    }
    require(d::image_split(256, true, false).cut == 128);
    require(d::image_split(384, true, false).cut == 128);
    require(d::image_split(384, false, false).cut == 192);
    d::ImageExecution base{};
    base.split = d::Split::of(1024);
    const auto sparse = d::Split::sparse(1024);
    require(base.split.cut == sparse.cut && sparse.cut == 512);
    auto accepted = [&](const d::ImageExecution& peer) {
        const auto words = peer.words({});
        try {
            d::image_agree(base.words({}), [&](auto, auto in) {
                std::memcpy(in.data(), words.data(), in.size());
            });
        } catch (const std::runtime_error&) { return false; }
        return true;
    };
    require(accepted(base));
    auto other = base;
    other.split = sparse;
    other.fast_sparse = true;
    require(!accepted(other));
    for (auto flag : {&d::ImageExecution::prune_sparse_kv, &d::ImageExecution::dump_receipts,
                      &d::ImageExecution::daemon}) {
        other = base;
        other.*flag = true;
        require(!accepted(other));
    }
    for (auto field : {&d::ImageExecution::split_tail, &d::ImageExecution::sigmas,
                       &d::ImageExecution::kv_policy, &d::ImageExecution::fused_blocks}) {
        other = base;
        other.*field = 1;
        require(!accepted(other));
    }
    other = base;
    other.split.cut += 64;
    require(!accepted(other));

    const std::filesystem::path dir = "image-execution-test-shards";
    std::filesystem::remove_all(dir);
    require(std::filesystem::create_directory(dir));
    std::ofstream(dir / "a.safetensors") << "head";
    std::ofstream(dir / "b.safetensors") << "block1";
    auto serial_digest = [](const std::filesystem::path& path) {
        if (path.empty()) return d::ImageDigest{};
        std::vector<std::filesystem::path> files;
        if (std::filesystem::is_directory(path)) {
            for (const auto& entry : std::filesystem::directory_iterator(path))
                if (entry.path().extension() == ".safetensors") files.push_back(entry.path());
            std::sort(files.begin(), files.end());
        } else files.push_back(path);
        strix::core::Sha256 digest;
        for (const auto& file : files) {
            const auto hex = strix::core::sha256_file_hex(file.string());
            digest.update(hex.data(), hex.size());
        }
        const auto bytes = digest.finish();
        d::ImageDigest result{};
        std::memcpy(result.data(), bytes.data(), bytes.size());
        return result;
    };
    require(d::image_asset_digest({}) == d::ImageDigest{});
    require(d::image_asset_digest(dir / "a.safetensors") == serial_digest(dir / "a.safetensors"));
    const auto first = d::image_asset_digest(dir);
    require(first == serial_digest(dir));
    std::ofstream(dir / "b.safetensors") << "block2";
    const auto second = d::image_asset_digest(dir);
    require(second == serial_digest(dir));
    require(first != second);
    // Exercise bounded worker pool with > 8 shards.
    for (int i = 0; i < 12; ++i) {
        const auto name = std::string("shard-") + (i < 10 ? "0" : "") + std::to_string(i) + ".safetensors";
        std::ofstream(dir / name) << "payload-" << i << "-" << std::string(i * 17, 'z');
    }
    require(d::image_asset_digest(dir) == serial_digest(dir));
    std::filesystem::remove_all(dir);
    base.dit = base.pdd = base.vae = first;
    require(accepted(base));
    for (auto asset : {&d::ImageExecution::dit, &d::ImageExecution::pdd, &d::ImageExecution::vae}) {
        other = base;
        other.*asset = second;
        require(!accepted(other));
    }

    std::istringstream root("bad\n5\tout\t" + std::string(2048, 'x') + "\n"), follower("QUIT\n");
    for (int i = 0; i < 3; ++i) {
        std::vector<std::vector<std::byte>> frames;
        std::string a, b;
        const bool more = d::image_command(root, a, 0, [&](auto out, auto) {
            frames.emplace_back(out.begin(), out.end());
        });
        std::size_t next = 0;
        require(d::image_command(follower, b, 1, [&](auto, auto in) {
            const auto& frame = frames.at(next++);
            require(frame.size() == in.size());
            std::copy(frame.begin(), frame.end(), in.begin());
        }) == more);
        require(more == (i < 2) && a == b && next == frames.size());
    }
    require(follower.peek() == 'Q');
    for (unsigned rows : {1024U, 1025U}) {
        require(!d::image_rows_match(rows, 1024, [&](auto, auto in) {
            std::array<std::uint64_t, 2> peer{2049U - rows, 1024};
            std::memcpy(in.data(), peer.data(), in.size());
        }));
    }
}
