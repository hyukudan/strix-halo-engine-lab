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

void test_split_tail() {
    dst::PairOptions a, b;
    b.split("0");
    check(a.split_tail == 0 && a.split_hello() == b.split_hello(), "implicit and explicit zero agree");
    a.split("99");
    check(a.split_hello() != b.split_hello(), "HELLO rejects enabled vs disabled");
    b.split("1");
    check(a.split_hello() != b.split_hello(), "HELLO distinguishes nonzero percentages");
    b.split("99");
    check(a.split_hello() == b.split_hello(), "matching HELLO requests");
    for (const auto* bad : {"", "-1", "100", "4294967296", "20%", "1.5", "auto"})
        check_throws([&] { a.split(bad); }, "invalid split percentage");

    bool shard = false;
    auto resolve = [&](int world, bool explicit_stage) {
        dst::resolve_clip_pair_options(a, world, explicit_stage, false, false, shard, false);
    };
    check_throws([&] { resolve(1, false); }, "split requires two ranks");
    check_throws([&] { resolve(2, true); }, "explicit coherent conflicts with split");
    resolve(2, false);
    check(!a.coherent, "split defaults to copy");

    dst::SplitConditions c{true, true, false, false, false, false, false, false, dst::KvFmt::bf16, false};
    const auto plan = c.resolve(20, 1024, 960);
    check(plan.effective == 20 && plan.head_rows == 768, "dense split aligns head down");
    check(c.resolve(50, 128, 128).effective == 50, "minimum head and tail");
    auto refused = [](dst::SplitTail r, std::string_view reason) {
        check(!r.effective && !r.head_rows && r.reason == reason, "fallback reports zero and reason");
    };
    refused(c.resolve(0, 128, 128), "disabled");
    refused(c.resolve(99, 128, 128), "rows");
    refused(c.resolve(50, 128, 127), "rows");
    c.sparse = true;
    refused(c.resolve(50, 128, 128), "sparse");
    c.sparse = false;
    c.fbc = true;
    refused(c.resolve(50, 128, 128), "fbc");
    c.fbc = false;
    c.turbo = true;
    refused(c.resolve(50, 128, 128), "turbo");
    c.turbo = false;
    c.dense_bf16 = true;
    refused(c.resolve(50, 128, 128), "dense_bf16_weights");
    c.dense_bf16 = false;
    c.fmt = dst::KvFmt::i8;
    refused(c.resolve(50, 128, 128), "i8");
    c.fmt = dst::KvFmt::i4;
    refused(c.resolve(50, 128, 128), "i4");
    c.allow_i4 = true;
    check(c.resolve(50, 128, 128).effective == 50, "existing experimental i4 admission");
}

}  // namespace

int main() {
    test_split_tail();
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
