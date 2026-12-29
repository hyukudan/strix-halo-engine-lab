#include "magi2_pack_io.hpp"
#include <iomanip>
#include <iostream>

using namespace strix::magi2;
using namespace strix::magi2::packing;

int main(int argc, char** argv) try {
    fs::path model, output, stripe;
    std::string rank = "full";
    bool dry = false, verify = false;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--dry-run") dry = true;
        else if (arg == "--verify") verify = true;
        else if (arg == "--help") {
            std::cout << "magi2_build_rank_pack --model DIR [--rank 0|1|full] [--output DIR] "
                         "[--stripe SECOND_DIR] [--dry-run] [--verify]\n"
                         "New output directories required for writes. --stripe uses full heads 2:1.\n"
                         "Dry run or verify without output checks headers only. Verify with output compares bytes.\n";
            return 0;
        } else {
            require(i + 1 < argc, "missing option value");
            const std::string value = argv[++i];
            if (arg == "--model") model = value;
            else if (arg == "--output") output = value;
            else if (arg == "--stripe") stripe = value;
            else if (arg == "--rank") rank = value;
            else throw std::invalid_argument("unknown option " + arg);
        }
    }
    require(!model.empty() && (dry || verify || !output.empty()), "specify --model and --output or --dry-run");
    require(rank == "full" || rank == "0" || rank == "1", "invalid rank");
    const bool striped = !stripe.empty();
    require(!striped || rank == "full", "striping requires full heads");
    const uma::Plan plan{rank == "full" ? 1u : 2u, 0, fixed_bytes, 0};
    const auto shard = rank_shard(plan, rank == "1" ? 1 : 0);
    auto cp = safetensors::load(model);
    require(cp.payload == tensor_bytes && cp.projections.size() == dense_projections + 2 * moe_layers,
            "wrong MAGI-2 checkpoint geometry");
    std::vector<Bank> banks;
    for (Bytes l = 0; l < moe_layers; ++l) {
        const auto prefix = "block.layers." + std::to_string(l + 2) + ".mlp.moe_mlp.";
        auto projection = [&](const std::string& role, Bytes rows, Bytes packed) {
            const auto key = prefix + role + ".weight";
            const auto& v = cp.projections.at(key);
            require(v.codes.shape == std::vector<Bytes>{experts_per_layer, rows, packed}, "bad shape " + key);
            cp.tensors.erase(key);
            cp.tensors.erase(key + "_scale");
            return v;
        };
        auto gate = projection("W_gate_up", 4096, 256);
        auto down = projection("W_down", 512, 1024);
        banks.push_back({gate.codes, gate.scales, down.codes, down.scales});
    }
    Bytes fixed = 0;
    std::ostringstream index_text;
    for (const auto& [name, t] : cp.tensors) {
        index_text << std::quoted(name) << ' ' << fixed << ' ' << t.size << '\n';
        fixed += t.size;
    }
    require(fixed == shard.fixed_payload, "fixed payload mismatch");
    const Bytes other = striped ? RankStripe::secondary_bytes_total : 0;
    std::cout << "headers OK shards=" << cp.shards << " heads=" << shard.first_head << ".."
              << shard.first_head + shard.head_count - 1 << " slot=" << slot_bytes
              << " primary=" << shard.expert_payload - other << " secondary=" << other
              << " fixed=" << fixed << '\n';
    if (dry || output.empty()) return 0;

    if (!verify) {
        require(fs::create_directory(output), "output directory exists");
        if (striped) require(fs::create_directory(stripe), "stripe directory exists");
    }
    Source src;
    Output primary(output / "experts.bin", verify), weights(output / "fixed.bin", verify);
    std::optional<Output> secondary;
    if (striped) secondary.emplace(stripe / "experts.bin", verify);
    for (Bytes l = 0; l < moe_layers; ++l) {
        const auto first = shard.first_head * experts_per_head;
        const auto key = l * experts_per_layer + first;
        auto& dst = striped && RankStripe::secondary(key) ? *secondary : primary;
        require(dst.cursor == (striped ? RankStripe::offset(key) : shard.offset(key)), "wrong extent offset");
        records(src, dst, banks.at(l), first, shard.head_count * experts_per_head);
    }
    primary.finish(shard.expert_payload - other);
    if (secondary) secondary->finish(other);
    std::vector<char> buf(8 * 1024 * 1024);
    for (const auto& [name, t] : cp.tensors) {
        for (Bytes pos = 0; pos < t.size;) {
            auto part = std::span(buf).first(std::min<Bytes>(buf.size(), t.size - pos));
            src.read(t, pos, part);
            weights.append(part);
            pos += part.size();
        }
    }
    weights.finish(fixed);
    Output manifest(output / "fixed.index", verify);
    const auto contents = index_text.str();
    manifest.append(contents);
    manifest.finish(contents.size());
    std::cout << (verify ? "verified" : "written") << " rank=" << rank << '\n';
} catch (const std::exception& e) {
    std::cerr << "magi2_build_rank_pack: " << e.what() << '\n';
    return 1;
}
