#include "strix/deepseek41_serve_cache_policy.hpp"
#include "strix/deepseek41_cache_lease.hpp"
#include "strix/serve/cache_retention.hpp"
#include "strix/serve/prefill_snapshot_policy.hpp"

#include <csignal>
#include <cstdio>
#include <fstream>
#include <initializer_list>
#include <stdexcept>
#include <string_view>
#include <vector>

#if defined(__unix__)
#include <sys/wait.h>
#endif

namespace ds = strix::deepseek41;
using strix::serve::PrefillSnapshotPolicy;

void expect(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

void test_request_write_veto() {
    using strix::serve::CacheRetention;
    using strix::serve::CacheWrites;
    const CacheWrites veto{CacheRetention::no_store};
    const CacheWrites inherit{CacheRetention::server_policy};
    const CacheWrites keep{CacheRetention::retain};
    // Prompt plans and memory votes do not depend on write permission. Both
    // ranks get the same veto for every in-run, stable and final boundary.
    for (bool admitted : {false, true}) {
        const auto sender = veto.capture(admitted);
        const auto peer = CacheWrites::from_mask(veto.bit(0U), 0U).capture(admitted);
        expect(sender.scheduled == admitted && peer.scheduled == admitted, "retain:false keeps the prompt schedule");
        expect(!sender.publish && !peer.publish, "no native snapshot on either rank");
        expect(keep.capture(admitted).publish == admitted && inherit.capture(admitted).publish == admitted,
               "retention still requires bilateral admission");
    }
    const auto group = inherit.bit(0U) | veto.bit(1U) | keep.bit(2U) | veto.bit(63U);
    expect(group == 5U && !CacheWrites::from_mask(group, 1U).capture(true).publish,
           "mixed group carries one write decision per member");
    const auto candidates = 7U, sampled = 4U;
    expect(CacheWrites::boundaries(candidates, static_cast<std::uint32_t>(group), sampled) == 1U, "decoded boundaries exclude no-store and sampled slots");
    const auto recycled = keep.bit(1U);
    expect((recycled & 2U) != 0U && (group & 2U) == 0U, "slot reuse cannot mutate a pending write mask");
}

void test_prefill_snapshot_admission() {
    const std::vector<std::uint32_t> checkpoints{7680, 7936};
    auto pending = checkpoints;
    for (const auto snapshot_policy : {PrefillSnapshotPolicy{},
                                       PrefillSnapshotPolicy::for_request(false, true, 0, 0, 256),
                                       PrefillSnapshotPolicy::for_request(true, false, 0, 0, 256),
                                       PrefillSnapshotPolicy::for_request(true, true, 256, 0, 256),
                                       PrefillSnapshotPolicy::for_request(true, true, 0, 256, 256)}) {
        expect(snapshot_policy.permits_prefill(0), "capture-free prefill still reaches admission");
        expect(!snapshot_policy.permits_prefill(pending.size()), "required capture blocks the alternative prefill");
        expect(snapshot_policy.release_if_admitted(true, pending) == 0 && pending == checkpoints,
               "required checkpoints survive admission");
    }

    const auto optional = PrefillSnapshotPolicy::for_request(true, true, 0, 255, 256);
    expect(optional.permits_prefill(pending.size()), "capture for an unshared prompt allows the prefill vote");
    expect(optional.release_if_admitted(false, pending) == 0 && pending == checkpoints,
           "paired decline preserves all fallback checkpoints in order");
    expect(optional.release_if_admitted(true, pending) == checkpoints.size() && pending.empty(),
           "paired admission consumes checkpoints once and tells the caller to skip exports");
    expect(optional.release_if_admitted(true, pending) == 0, "capture-free forward needs no export suppression");
}

ds::ServeCachePolicy policy(std::initializer_list<std::string_view> args = {}, bool device = true, bool hetero = false, bool dspark = false) {
    ds::ServeCachePolicy p;
    for (auto at = args.begin(); at != args.end(); ++at) {
        const auto key = *at;
        std::string_view value;
        if (p.takes_value(key)) {
            if (++at == args.end()) throw std::runtime_error("missing test argument");
            value = *at;
        }
        expect(p.parse(key, value), "unrecognized cache option");
    }
    p.resolve(device, hetero, dspark, "cache-env", "home");
    return p;
}

int main() try {
    const auto ring = policy({"--prefix-ring-dir", "snapshots"});
    expect(ring.prefix_block == 128 && ring.prefix_cache_mb == 512 && ring.prefix_dir == "snapshots", "ring defaults");
    const auto disabled = policy({"--prefix-ring-mb", "0", "--prefix-ring-dir", "unused"});
    expect(!disabled.prefix_cache_mb && disabled.prefix_dir.empty(), "zero disables both ring tiers");
    const auto ring_custom = policy({"--prefix-ring-mb", "17"});
    expect(ring_custom.prefix_block == 128 && ring_custom.prefix_cache_mb == 17, "custom ring budget");
    test_request_write_veto();
    test_prefill_snapshot_admission();
    const auto a = policy(), b = policy({"--cache-profile", "agent"});
    expect(a.prefix_cache_mb == 512 && b.prefix_cache_mb == 512 && a.prefix_reserve_mb == 8192, "bounded default");
    expect(a.prefix_inrun && a.prefix_inrun_reach == 0 && a.prefix_session && !a.prefix_before_tail, "default snapshots");
    expect(a.prefix_dir.empty() && a.prefix_disk_mb == 0, "environment alone cannot enable disk");
    expect(policy({}, true, false, true).prefix_inrun && !policy({}, true, false, true).prefix_session, "implicit sessions exclude DSpark");
    expect(policy({"--prefix-session-snapshots"}, true, false, true).prefix_session, "explicit DSpark/session conflict reaches validation");
    expect(policy({}, false).prefix_cache_mb == 0 && policy({}, true, true).prefix_cache_mb == 0, "rows and hetero receive no bundle");
    expect(policy({"--prefix-cache-mb", "32"}, false).prefix_cache_mb == 32, "explicit rows conflict reaches validation");
    const auto off = policy({"--cache-profile", "off"});
    expect(off.prefix_cache_mb == 0 && !off.prefix_inrun && !off.prefix_session, "off alone is baseline");
    {   // DAYAUDIT 1: a prefill that cannot resume a stored state turns every tier off, explicit flags included
        ds::ServeCachePolicy p;
        p.parse("--prefix-cache-mb", "64"), p.parse("--prefix-inrun-snapshots"), p.parse("--prefix-cache-dir", "dir");
        p.parse("--prefix-before-tail"), p.parse("--prefix-session-snapshots");
        p.continuation_decline = "FAST attention ds41-attn-bf16flash-v1 runs only from position 0";
        p.resolve(true, false, false, "cache-env", "home");
        expect(p.prefix_cache_mb == 0 && p.prefix_disk_mb == 0 && p.prefix_dir.empty() && !p.prefix_inrun && !p.prefix_session &&
                   !p.prefix_before_tail, "continuation decline: no prefix tier");
        expect(policy().prefix_cache_mb == 512, "no decline: the agent bundle is unchanged");
    }
    const auto explicit_off = policy({"--cache-profile", "off", "--prefix-cache-mb", "64", "--prefix-inrun-snapshots"});
    expect(explicit_off.prefix_cache_mb == 64 && explicit_off.prefix_inrun, "profile off preserves explicit features");
    for (const bool reverse : {false, true}) {
        const auto p = reverse ? policy({"--no-prefix-cache", "--prefix-cache-mb", "64", "--prefix-session-snapshots"})
                               : policy({"--prefix-cache-mb", "64", "--prefix-session-snapshots", "--no-prefix-cache"});
        expect(p.prefix_cache_mb == 0 && !p.prefix_session && !p.prefix_inrun, "host veto dominates either order");
        const auto q = reverse ? policy({"--prefix-cache-mb", "0", "--prefix-cache-mb", "64"})
                               : policy({"--prefix-cache-mb", "64", "--prefix-cache-mb", "0"});
        expect(q.prefix_cache_mb == 0 && !q.prefix_session, "numeric zero is a hard veto");
        const auto r = reverse ? policy({"--no-prefix-disk", "--no-prefix-before-tail", "--no-prefix-session-snapshots", "--no-prefix-inrun-snapshots",
                                        "--prefix-cache-dir", "disk", "--prefix-before-tail", "--prefix-session-snapshots", "--prefix-inrun-snapshots"})
                               : policy({"--prefix-cache-dir", "disk", "--prefix-before-tail", "--prefix-session-snapshots", "--prefix-inrun-snapshots",
                                        "--no-prefix-disk", "--no-prefix-before-tail", "--no-prefix-session-snapshots", "--no-prefix-inrun-snapshots"});
        expect(r.prefix_dir.empty() && !r.prefix_before_tail && !r.prefix_session && !r.prefix_inrun, "component vetoes dominate either order");
    }
    const auto custom = policy({"--prefix-cache-mb", "128", "--prefix-reserve-mb", "17", "--prefix-inrun-reach", "512"});
    expect(custom.prefix_cache_mb == 128 && custom.prefix_reserve_mb == 17 && custom.prefix_inrun_reach == 512, "explicit budgets and reach survive fills");
    const auto disk = policy({"--cache-profile", "off", "--prefix-cache-mb", "64", "--prefix-cache-disk-mb", "0"});
    expect(disk.prefix_dir == "cache-env" && disk.prefix_disk_mb == 0, "explicit disk zero retains unlimited semantics");
    expect(policy({"--prefix-cache-dir", "disk"}).prefix_disk_mb == 4096, "explicit directory gets finite default");
    for (const auto bad : {"-1", "12x", "18446744073709551615", ""}) {
        bool threw = false;
        try { ds::ServeCachePolicy p; p.parse("--prefix-cache-mb", bad); }
        catch (const std::invalid_argument&) { threw = true; }
        expect(threw, "malformed/overflow budget rejected");
    }
    expect(!ds::prefix_memory_admitted(0, 0, 0), "unknown memory fails closed");
    expect(!ds::prefix_memory_admitted(8192, 8192, 1), "reserve is after predicted allocations");
    expect(ds::prefix_memory_admitted(8193, 8192, 1), "round predicted bytes upward");
    expect(!ds::prefix_memory_admitted(1, UINT64_MAX, UINT64_MAX), "admission arithmetic cannot wrap");
    // The service-directory quota is never smaller than the tier it holds: 4096 MiB at least, the tier's ceiling
    // above that, unlimited for an unlimited tier (0); the filesystem free-space floor still applies.
    expect(ds::prefix_disk_quota_bytes(1024) == 4096ULL << 20U, "small tier keeps the 4096 MiB directory quota");
    expect(ds::prefix_disk_quota_bytes(4096) == 4096ULL << 20U, "default tier: 4096 MiB quota");
    expect(ds::prefix_disk_quota_bytes(262144) == 262144ULL << 20U, "256 GiB tier: 256 GiB quota");
    expect(ds::prefix_disk_quota_bytes(0) == UINT64_MAX, "unlimited tier: no directory quota");
    expect(ds::prefix_disk_quota_bytes(UINT64_MAX >> 20U) == (UINT64_MAX >> 20U) << 20U, "largest accepted tier does not wrap");
    expect(ds::prefix_disk_quota_bytes(UINT64_MAX) == UINT64_MAX, "a larger value never wraps to a zero quota");
    {
        // V4.1 on the pair: 890 B of compressed KV + index keys per position (+ 4 B token id), 40 layers of rings,
        // 1 GiB host cache, 3 GiB reserve, ~8.1 GiB MemAvailable per node (weights, drafter and KV pool resident).
        const std::uint64_t rings = 40U * (136U * 528U + 4096U + 4096U), per_token = 890U + 4U;
        const auto p = [&](std::uint64_t tokens, std::uint64_t bpt) { return ds::prefix_capture_predicted_bytes(tokens, bpt, rings, 1024); };
        expect(ds::prefix_capture_predicted_bytes(UINT64_MAX, 2, 0, 0) == UINT64_MAX, "token bytes saturate");
        expect(ds::prefix_capture_predicted_bytes(0, 0, UINT64_MAX, 0) == UINT64_MAX, "ring copies saturate");
        expect(ds::prefix_capture_predicted_bytes(0, 0, 0, UINT64_MAX) == UINT64_MAX, "host budget saturates");
        expect(ds::prefix_capture_predicted_bytes(1, 1, 0, 0, UINT64_MAX) == UINT64_MAX, "slot copies saturate");
        expect(!ds::prefix_memory_admitted(8100, 3072, ds::prefix_capture_predicted_bytes(UINT64_MAX, 2, 0, 0)),
               "overflow cannot admit a capture");
        expect(p(0, per_token) == (1024ULL << 20U) + 3U * rings + 8U * rings, "empty capture: budget + state rings x3 + snapshot rings x8");
        expect(p(180000, per_token) - p(0, per_token) == 3ULL * 180000U * per_token, "three copies of the per-position state");
        expect(ds::prefix_capture_predicted_bytes(1000, per_token, rings, 0, 2) == 2U * (3U * (1000U * per_token + rings) + 8U * rings),
               "per-slot terms scale with slots");
        expect(ds::prefix_memory_admitted(8100, 3072, p(180000, per_token)), "a 180K-token agent prompt is captured");
        expect(ds::prefix_memory_admitted(8100, 3072, p(1048576, per_token)), "a 1M-token prompt is captured");
        expect(!ds::prefix_memory_admitted(8100, 3072, p(180000, 40U * 356U + 4U)), "the every-layer ratio-1 estimate refused it");
    }
#if defined(__unix__)
    const auto root = std::filesystem::temp_directory_path() / ("ds41-host-lease-test-" + std::to_string(::getpid()));
    using Status = strix::session::HostCacheLease::Status;
    const auto self = static_cast<long>(::getpid());
    const auto has = [](const std::string& text, const std::string& part) { return text.find(part) != std::string::npos; };
    const auto refused = [&](const ds::PrefixHostLease& lease, const std::string& part) {
        try { lease.require("--prefix-cache-mb"); }
        catch (const std::runtime_error& e) { return has(e.what(), "--prefix-cache-mb") && has(e.what(), part); }
        return false;
    };
    {
        ds::PrefixHostLease first(512, root), second(512, root), denied(64, root);
        expect(first.budget_mb() == 512 && second.budget_mb() == 512 && denied.budget_mb() == 0, "aggregate host ceiling");
        expect(first.granted() && first.status() == Status::granted && first.requested_mb() == 512 && first.ceiling_mb() == 1024,
               "a grant states request and ceiling");
        first.require("--prefix-cache-mb");  // a grant never throws
        expect(has(first.describe(), "512 MiB granted") && has(first.describe(), root.string()), "grant line names size and root");
        // C5: a busy lease is a named refusal with the holder, never a silent zero budget.
        expect(denied.status() == Status::busy && !denied.granted() && denied.busy_units() == 16, "busy lease is reported as busy");
        expect(denied.holders() == std::vector<long>{self}, "busy lease names the holding pid");
        expect(has(denied.describe(), "refused") && has(denied.describe(), "pid " + std::to_string(self)) &&
               has(denied.describe(), "64 MiB requested") && has(denied.describe(), "ceiling 1024 MiB"), "busy refusal text");
        expect(refused(denied, "held by pid " + std::to_string(self)), "require() turns a busy lease into a startup error");
    }
    {
        // C5: a size above the default ceiling is granted in full (was silently capped at 1024 MiB).
        ds::PrefixHostLease large(8192, root);
        expect(large.granted() && large.budget_mb() == 8192 && large.ceiling_mb() == 8192,
               "released leases are reusable; a configured size above 1024 MiB is granted in full");
        // ... and is exclusive: a second server cannot add to it, and says so.
        ds::PrefixHostLease second(512, root);
        expect(second.status() == Status::busy && second.budget_mb() == 0 && refused(second, "held by pid"), "large lease excludes a second server loudly");
    }
    {
        // A smaller lease held first: the larger request is refused whole (no partial grant, no cap).
        ds::PrefixHostLease small(128, root);
        ds::PrefixHostLease large(4096, root);
        expect(small.granted() && large.status() == Status::busy && large.budget_mb() == 0 && large.busy_units() == 2 &&
               has(large.describe(), "4096 MiB requested"), "a partly held ceiling refuses the whole request");
    }
    {
        // An explicit ceiling is the operator's bound: two ranks of 2048 MiB on one host fit 4096 and nothing more.
        ds::PrefixHostLease rank0(2048, root, 4096), rank1(2048, root, 4096), third(64, root, 4096);
        expect(rank0.budget_mb() == 2048 && rank1.budget_mb() == 2048 && third.status() == Status::busy, "explicit ceiling shared by two ranks");
    }
    {
        ds::PrefixHostLease over(8192, root, 4096);
        expect(over.status() == Status::over_ceiling && over.budget_mb() == 0 && over.busy_units() == 0 &&
               has(over.describe(), "8192 MiB requested exceeds the host ceiling") && refused(over, "exceeds the host ceiling"),
               "a request above an explicit ceiling is refused, never capped");
    }
    expect(ds::PrefixHostLease::slots(512, 0) == 16 && ds::PrefixHostLease::slots(1024, 0) == 16 && ds::PrefixHostLease::slots(1025, 0) == 17 &&
           ds::PrefixHostLease::slots(64, 100) == 2 && ds::PrefixHostLease::slots(1, UINT64_MAX) == UINT32_MAX, "ceiling units");
    {
        ds::PrefixHostLease none(0, root);
        expect(none.status() == Status::off && none.budget_mb() == 0 && !none.granted(), "no request, no lease");
    }
    {
        // Stale lease: a holder that died leaves its lock file and pid behind; the kernel dropped the lock, so the next
        // server takes the lease over and records itself. A live holder in another process is named.
        int ready[2] = {-1, -1};
        expect(::pipe(ready) == 0, "pipe");
        const pid_t child = ::fork();
        expect(child >= 0, "fork");
        if (child == 0) {
            ::close(ready[0]);
            ds::PrefixHostLease held(1024, root);
            const char ok = held.granted() ? 'y' : 'n';
            const auto n = ::write(ready[1], &ok, 1);
            (void)n;
            ::pause();  // killed by the parent: no destructor, no unlock call
            ::_exit(0);
        }
        ::close(ready[1]);
        char ok = 0;
        expect(::read(ready[0], &ok, 1) == 1 && ok == 'y', "child holds the whole ceiling");
        ::close(ready[0]);
        {
            ds::PrefixHostLease blocked(512, root);
            expect(blocked.status() == Status::busy && blocked.holders() == std::vector<long>{static_cast<long>(child)} &&
                   has(blocked.describe(), "pid " + std::to_string(static_cast<long>(child))), "a live holder in another process is named");
        }
        expect(::kill(child, SIGKILL) == 0, "kill holder");
        int status = 0;
        expect(::waitpid(child, &status, 0) == child, "reap holder");
        std::string recorded;
        std::ifstream(root / "host-0") >> recorded;
        expect(recorded == std::to_string(static_cast<long>(child)), "the dead holder's pid is still in its lock file");
        ds::PrefixHostLease after(1024, root);
        expect(after.granted() && after.budget_mb() == 1024 && after.holders().empty(), "a dead holder's lease is taken over");
        recorded.clear();
        std::ifstream(root / "host-0") >> recorded;
        expect(recorded == std::to_string(self), "the new holder replaces the stale pid");
    }
    std::filesystem::remove_all(root);
    {
        // An unusable root is named too (a directory other users can enter is not a private ledger).
        std::filesystem::create_directories(root);
        std::filesystem::permissions(root, std::filesystem::perms::owner_all | std::filesystem::perms::group_read);
        ds::PrefixHostLease open_root(64, root);
        expect(open_root.status() == Status::root_unusable && open_root.budget_mb() == 0 && has(open_root.describe(), "mode 0700") &&
               refused(open_root, "mode 0700"), "a shared lease root is refused by name");
        std::filesystem::remove_all(root);
        { std::ofstream file(root); file << "not a directory"; }
        ds::PrefixHostLease file_root(64, root);
        expect(file_root.status() == Status::root_unusable && has(file_root.describe(), "refused"), "a file as lease root is refused by name");
        std::filesystem::remove(root);
    }
    {
        // --prefix-cache-ceiling-mb: parsed, cleared with the cache, and a request above it is an argument error.
        expect(policy({"--prefix-cache-mb", "2048", "--prefix-cache-ceiling-mb", "4096"}).prefix_ceiling_mb == 4096, "ceiling option");
        expect(policy().prefix_ceiling_mb == 0 && policy({"--no-prefix-cache", "--prefix-cache-ceiling-mb", "64"}).prefix_ceiling_mb == 0, "ceiling default and off");
        bool threw = false;
        try { (void)policy({"--prefix-cache-mb", "2048", "--prefix-cache-ceiling-mb", "1024"}); }
        catch (const std::invalid_argument& e) { threw = has(e.what(), "exceeds --prefix-cache-ceiling-mb 1024"); }
        expect(threw, "a cache above its explicit ceiling is refused at argument resolution");
        expect(policy({"--prefix-cache-ceiling-mb", "512"}).prefix_cache_mb == 512, "the default cache fits an equal ceiling");
    }
#else
    {
        ds::PrefixHostLease lease(512);
        expect(lease.budget_mb() == 0 && lease.status() == strix::session::HostCacheLease::Status::unsupported,
               "unsupported host reservation fails closed and says so");
    }
#endif
    std::puts("deepseek41 serve cache policy tests passed");
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
}
