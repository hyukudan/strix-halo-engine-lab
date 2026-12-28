#include "h3/dist/pair_options.hpp"

#include <cstdio>
#include <stdexcept>

namespace dst = strix::h3::dist;

namespace {

int g_failures = 0;

void check(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        ++g_failures;
    }
}

template <class Fn>
void check_throws(Fn&& fn, const char* msg) {
    try {
        fn();
        std::fprintf(stderr, "FAIL (expected throw): %s\n", msg);
        ++g_failures;
    } catch (const std::invalid_argument&) {
    }
}

}  // namespace

int main() {
    // 1. Default 1-node run clears coherent instead of throwing.
    {
        dst::PairOptions p;
        bool fast_shard = false;
        dst::resolve_clip_pair_options(p, /*world=*/1, /*staging_explicit=*/false,
                                       /*prune_sparse_kv=*/false, /*fast_vae=*/false,
                                       fast_shard, /*fast_shard_explicit=*/false);
        check(!p.coherent, "1-node default clears coherent");
        check(p.kv_fmt == dst::KvFmt::bf16, "default kv_fmt is bf16");
        check(!fast_shard, "1-node default keeps fast_shard off");
    }

    // 2. --decode-only uses world=1 without --pair-staging.
    {
        dst::PairOptions p;
        bool fast_shard = false;
        dst::resolve_clip_pair_options(p, /*world=*/1, /*staging_explicit=*/false,
                                       /*prune_sparse_kv=*/false, /*fast_vae=*/true,
                                       fast_shard, /*fast_shard_explicit=*/false);
        check(!p.coherent, "decode-only / 1-node fast-vae clears coherent");
        check(!fast_shard, "1-node fast-vae keeps fast_shard off");
    }

    // 3. Explicit --pair-staging coherent on 1 node is still rejected.
    {
        dst::PairOptions p;
        p.staging("coherent");
        bool fast_shard = false;
        check_throws([&] {
            dst::resolve_clip_pair_options(p, /*world=*/1, /*staging_explicit=*/true,
                                           /*prune_sparse_kv=*/false, /*fast_vae=*/false,
                                           fast_shard, /*fast_shard_explicit=*/false);
        }, "explicit coherent on 1 node throws");
    }

    // 4. Default 2-node run keeps coherent=true and keeps fast_shard opt-in (off) by default.
    {
        dst::PairOptions p;
        bool fast_shard = false;
        dst::resolve_clip_pair_options(p, /*world=*/2, /*staging_explicit=*/false,
                                       /*prune_sparse_kv=*/false, /*fast_vae=*/true,
                                       fast_shard, /*fast_shard_explicit=*/false);
        check(p.coherent, "2-node default keeps coherent");
        check(!fast_shard, "2-node --fast-vae keeps fast_shard opt-in by default");
    }

    // 5. Explicit --fast-vae-shard temporal enables sharding on 2 nodes; off keeps it off.
    {
        dst::PairOptions p;
        bool fast_shard = true;
        dst::resolve_clip_pair_options(p, /*world=*/2, /*staging_explicit=*/false,
                                       /*prune_sparse_kv=*/false, /*fast_vae=*/true,
                                       fast_shard, /*fast_shard_explicit=*/true);
        check(fast_shard, "2-node --fast-vae-shard temporal enables sharding");

        fast_shard = false;
        dst::resolve_clip_pair_options(p, /*world=*/2, /*staging_explicit=*/false,
                                       /*prune_sparse_kv=*/false, /*fast_vae=*/true,
                                       fast_shard, /*fast_shard_explicit=*/true);
        check(!fast_shard, "2-node --fast-vae-shard off opts out");
    }

    // 6. Explicit --fast-vae-shard temporal on 1 node is rejected.
    {
        dst::PairOptions p;
        bool fast_shard = true;
        check_throws([&] {
            dst::resolve_clip_pair_options(p, /*world=*/1, /*staging_explicit=*/false,
                                           /*prune_sparse_kv=*/false, /*fast_vae=*/true,
                                           fast_shard, /*fast_shard_explicit=*/true);
        }, "temporal shard on 1 node throws");
    }

    // 7. --pair-kv-fmt i8/i4 parse, reject --world 1, and reject --sparse-kv pruned.
    {
        dst::PairOptions p;
        p.kv("i8");
        check(p.kv_fmt == dst::KvFmt::i8, "kv_fmt parses i8");
        bool fast_shard = false;
        check_throws([&] {
            dst::resolve_clip_pair_options(p, /*world=*/1, /*staging_explicit=*/false,
                                           /*prune_sparse_kv=*/false, /*fast_vae=*/false,
                                           fast_shard, /*fast_shard_explicit=*/false);
        }, "kv_fmt i8 on 1 node throws");
        dst::resolve_clip_pair_options(p, /*world=*/2, /*staging_explicit=*/false,
                                       /*prune_sparse_kv=*/false, /*fast_vae=*/false,
                                       fast_shard, /*fast_shard_explicit=*/false);
        check_throws([&] {
            dst::resolve_clip_pair_options(p, /*world=*/2, /*staging_explicit=*/false,
                                           /*prune_sparse_kv=*/true, /*fast_vae=*/false,
                                           fast_shard, /*fast_shard_explicit=*/false);
        }, "kv_fmt i8 with pruned sparse kv throws");

        p.kv("i4");
        check(p.kv_fmt == dst::KvFmt::i4, "kv_fmt parses i4");
        check_throws([&] {
            dst::resolve_clip_pair_options(p, /*world=*/1, /*staging_explicit=*/false,
                                           /*prune_sparse_kv=*/false, /*fast_vae=*/false,
                                           fast_shard, /*fast_shard_explicit=*/false);
        }, "kv_fmt i4 on 1 node throws");
        check_throws([&] { p.kv("fp8"); }, "invalid kv_fmt throws");
    }

    if (g_failures == 0) {
        std::puts("clip_pair_args_test: all checks passed");
        return 0;
    }
    return 1;
}
