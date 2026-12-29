#pragma once

#include "strix/models/magi2/magi2_dit_step.hpp"
#include "strix/models/magi2/magi2_ep2_transport.hpp"
#include "strix/models/magi2/magi2_rank_pack.hpp"

namespace strix::magi2::sharding {

// One request per connected pair. The provider owns conditioning, scratch,
// resident weights and both banks. Production packs use RankPack::shard()
// and prepare_sweep can bind RankPack::prepare to the supplied schedule.
struct Ep2Session {
    unsigned world_size, rank;
    int steps;

    template<class Pack, class Provider>
    void run(Ep2Transport& link, const uma::Plan& plan, const Pack& pack, Provider& ops,
             std::span<const uma::Counts> frequency = {}) const try {
        if (world_size != EP2::heads.size() || plan.ranks != world_size ||
            rank >= world_size || link.rank() != rank || steps <= 0)
            throw std::invalid_argument("invalid MAGI-2 EP2 session");
        const auto heads = EP2::heads[rank];
        const RankShard shard = pack.shard();
        if (shard.first_head != heads.begin || shard.head_count != heads.end - heads.begin ||
            shard.fixed_payload != plan.fixed_per_rank ||
            shard.expert_payload != rank_shard(plan, rank).expert_payload)
            throw std::invalid_argument("MAGI-2 EP2 pack mismatch");

        // A payload-free streams header uses the chunk field for the
        // locally expected step count. Both peers validate before encoding.
        link.broadcast(static_cast<std::uint32_t>(steps), {});
        const SweepScheduler schedule(plan, rank, frequency);
        if (!rank) ops.encode_text();
        link.broadcast(0, ops.conditioning());

        for (int i = 0; i < steps; ++i) {
            const auto step = static_cast<std::uint32_t>(i);
            auto sweep = ops.prepare_sweep(pack, schedule, step);
            sweep.start();
            for (std::uint32_t block = 0; block < dit::layers; ++block) {
                if (block >= dit::first_moe && block < dit::first_moe + moe_layers)
                    sweep.acquire(block - dit::first_moe);
                for (auto phase : {Phase::attention, Phase::ffn}) {
                    // Consume the reduced branch before preparing the next.
                    std::span<std::uint16_t> partial = ops.partial(step, block, phase, heads);
                    link.reduce(step, block, phase, partial);
                    ops.apply(step, block, phase, partial);
                }
            }
            ops.finish_step(step);
        }
        if (!rank) {
            ops.decode_turbovaed();
            ops.write_video();
        }
    } catch (...) {
        link.abort();
        throw;
    }
};

} // namespace strix::magi2::sharding
