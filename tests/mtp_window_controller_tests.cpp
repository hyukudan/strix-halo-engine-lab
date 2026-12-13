#include "strix/cohort_step_plan.hpp"
#include "strix/dist/lockstep_options.hpp"
#include "strix/spec/dflash/block_proposal.hpp"
#include "strix/spec/mtp/mtp_cohort_partition.hpp"
#include "strix/spec/mtp/mtp_window_controller.hpp"
#include "strix/spec/mtp/mtp_batch_window_controller.hpp"
#include "strix/levers.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <map>
#include <optional>
#include <span>
#include <sstream>
#include <string>
#include <vector>

namespace {
int failures=0;
void expect(bool pass,const char* message) {
    if(!pass) {std::cerr<<"FAIL: "<<message<<'\n';++failures;}
}
using strix::MtpMinPWindowController;
using strix::MtpWindowCostEstimate;
using Model=MtpWindowCostEstimate::Model;

void paired_schedule() {
    using strix::mtp_timing_independent_schedule;
    strix::dist::lockstep::Options lockstep;
    for (bool local : {false, true}) {
        if (local) lockstep.rank = 2U;
        expect(!mtp_timing_independent_schedule(lockstep.paired(), false, false), "single greedy stays adaptive");
        expect(mtp_timing_independent_schedule(lockstep.paired(), true, false), "single sampling is reproducible");
        expect(!mtp_timing_independent_schedule(lockstep.paired(), true, true), "single sampling timing opt-in");
    }
    const std::array<std::uint8_t, 3> fits{1, 1, 1};
    using Prior = MtpMinPWindowController::CostPrior;
    for (unsigned rank : {0U, 1U}) {
        lockstep.rank = rank;
        const bool fixed = mtp_timing_independent_schedule(lockstep.paired(), false, false);
        expect(fixed && mtp_timing_independent_schedule(lockstep.paired(), true, true),
               "both physical ranks require timing-independent verification, even for greedy");
        MtpMinPWindowController c({2, 4, 8}, 0.8F, Model::robust, 64, fixed);
        c.seed_costs(std::array<Prior, 3>{{{2, rank ? 1.0 : 90.0, 8}, {4, 40.0, 8}, {8, rank ? 90.0 : 1.0, 8}}});
        for (std::size_t n = 0; n <= 7; ++n) {
            std::array<float, 7> probabilities{};
            std::fill_n(probabilities.begin(), n, 0.9F);
            const auto owner = c.choose(probabilities, probabilities.size(), fits);
            expect(owner == (n == 0 ? MtpMinPWindowController::serial : n == 1 ? 0U : n <= 3 ? 1U : 2U),
                   "conflicting priors and observations cannot change the paired 1/2/4/8-row schedule");
            c.observe(owner, n + 1U, (rank == 0U) == (n <= 3U) ? 1.0 : 90.0);
        }
    }
}

struct Run {std::map<std::uint32_t,std::uint64_t> rows;std::uint64_t tokens=0,probes=0;double ms=0.0;};
// One synthetic decode against the controller, driven like HipMtpGreedyRuntime + the verifier:
// - a chain of up to 7 drafts stops after the first draft below min-p or when worth_drafting says no;
// - prefix windows of 2/4/8 rows (padding allowed), every draft at or above min-p is right;
// - cycle wall time = owner cost + 1 ms per draft; serial rows cost 45 ms each.
// script[c] gives the draft probabilities of cycle c (the last entry repeats); spike replaces the n-th cost
// sample of R4 (the second R4 window: the first one is the warm-up).
Run simulate(Model model,const std::vector<std::vector<float>>& script,std::size_t cycles,double r4_spike) {
    MtpMinPWindowController c({2U,4U,8U},0.8F,model);
    const std::array<double,3> cost{45.0,55.0,75.0};
    Run out;std::uint32_t r4_windows=0;
    for(std::size_t cycle=0;cycle<cycles;++cycle) {
        const auto& p_all=script[std::min(cycle,script.size()-1U)];
        std::vector<float> p;
        for(std::size_t k=0;k<7U;++k) {
            p.push_back(p_all[std::min(k,p_all.size()-1U)]);
            if(k+1U<7U && (p.back()<0.8F || !c.worth_drafting(p))) break;
        }
        std::size_t accepted=0;while(accepted<p.size() && p[accepted]>=0.8F) ++accepted;
        const std::array<std::uint8_t,3> fits{1U,1U,1U};
        const auto chosen=c.choose(p,p.size(),fits);
        std::size_t emitted;double ms;
        if(chosen==MtpMinPWindowController::serial) {
            emitted=accepted+1U;ms=45.0*static_cast<double>(emitted)+static_cast<double>(p.size());
            c.calibrate(p,accepted,emitted);
            if(cycle>=100U) ++out.rows[1];
        } else {
            const std::uint32_t rows=chosen==0?2U:chosen==1?4U:8U;
            emitted=std::min<std::size_t>(accepted,rows-1U)+1U;
            ms=cost[chosen]+static_cast<double>(p.size());
            if(rows==4U && ++r4_windows==2U) ms=r4_spike;
            c.calibrate(p,emitted-1U,rows-1U);
            if(cycle>=100U) ++out.rows[rows];
        }
        c.observe(chosen,emitted,ms);
        if(cycle>=100U) {out.tokens+=emitted;out.ms+=ms;}
    }
    for(const auto& s:c.owner_stats()) out.probes+=s.probes;
    return out;
}
// Replay of the recorded Qwen4 Q4_K C1 MTP decode shape (same-binary receipts, gfx1151): verify-only window cost
// R2 23.7, R4 27.8 ms (the seeded controller's own estimates), R8 38 ms (the min-p R8 cycle 45.8 ms minus about seven
// draft steps), 24 ms per serial token, 1 ms per draft step, +6 ms on each owner's first window. Each request starts
// cold (a fresh controller) and emits `tokens` tokens, like the recorded 127-token code and 255-token prose requests.
// Its token stream alternates easy and hard regions (a two-state chain); a draft's confidence is uniform in
// [easy_lo, 1) in an easy region and in [0, hard_hi) in a hard one, and it is right with that probability. Draft k of a
// cycle proposes token pos+k with confidence conf[pos+k]; it is right when hit[pos+k], and the first wrong draft ends
// the accepted run.
struct Shape {double stay_easy,stay_hard,easy_lo,hard_hi;};
struct Stream {std::vector<float> conf;std::vector<std::uint8_t> hit;};
Stream make_stream(std::uint64_t seed,const Shape& shape,std::size_t n) {
    Stream s;bool easy=true;
    const auto uniform=[&seed]{seed=seed*6364136223846793005ULL+1442695040888963407ULL;
        return static_cast<double>(seed>>11U)/9007199254740992.0;};
    for(std::size_t t=0;t<n;++t) {
        easy=uniform()<(easy?shape.stay_easy:1.0-shape.stay_hard);
        const auto u=uniform();
        const auto p=static_cast<float>(easy?shape.easy_lo+(1.0-shape.easy_lo)*u:shape.hard_hi*u);
        s.conf.push_back(p);
        s.hit.push_back(static_cast<std::uint8_t>(uniform()<static_cast<double>(p)?1U:0U));
    }
    return s;
}
struct Replay {double ms=0.0;std::uint64_t tokens=0,cycles=0,accepted=0,drafts=0;std::array<std::uint64_t,4> windows{};};
Replay replay(bool seeded,const Shape& shape,std::size_t tokens,std::size_t requests,double first_r8_ms=0.0) {
    const std::array<double,3> verify{23.7,27.8,38.0};
    const std::array<std::uint32_t,3> rows{2U,4U,8U};
    const std::array<std::uint8_t,3> fits{1U,1U,1U};
    Replay out;
    for(std::size_t r=0;r<requests;++r) {
        MtpMinPWindowController c({2U,4U,8U},0.35F,Model::robust,64,false,seeded,seeded);
        const auto s=make_stream(1000U+r,shape,tokens+8U);
        std::array<bool,3> warm{};
        for(std::size_t pos=0,cycle=0;pos<tokens;++cycle) {
            std::vector<float> p;
            for(std::size_t k=0;k<7U;++k) {
                p.push_back(s.conf[pos+k]);
                if(p.back()<0.35F || (k+1U<7U && !c.worth_drafting(p))) break;
            }
            const auto paid=static_cast<double>(p.size());
            std::size_t accepted=0;while(accepted<p.size() && s.hit[pos+accepted]) ++accepted;
            const auto chosen=c.choose(p,p.size(),fits,paid);
            std::size_t emitted;double ms;
            if(chosen==MtpMinPWindowController::serial) {
                emitted=accepted+1U;ms=24.0*static_cast<double>(emitted)+paid;
                c.calibrate(p,accepted,emitted);++out.windows[0];
            } else {
                emitted=std::min<std::size_t>(accepted,rows[chosen]-1U)+1U;
                ms=verify[chosen]+paid+(warm[chosen]?0.0:chosen==2U && first_r8_ms>0.0?first_r8_ms:6.0);
                warm[chosen]=true;
                c.calibrate(p,emitted-1U,rows[chosen]-1U);++out.windows[chosen+1U];
            }
            if(cycle) c.observe(chosen,emitted,ms,static_cast<std::uint32_t>(p.size()),paid); // the first cycle is untimed
            ++out.cycles;out.accepted+=emitted-1U;out.drafts+=p.size();out.tokens+=emitted;out.ms+=ms;pos+=emitted;
        }
    }
    return out;
}
double rate(const Replay& r) {return static_cast<double>(r.tokens)/r.ms;}
double share(const Run& r,std::uint32_t rows) {
    std::uint64_t total=0;for(const auto& [k,v]:r.rows) total+=v;
    return total?static_cast<double>(r.rows.count(rows)?r.rows.at(rows):0U)/static_cast<double>(total):0.0;
}
// An external block source on the verify-window route, as HipMtpGreedyRuntime drives it: the proposer
// (spec::dflash::BlockProposalController over a host drafter) drafts every row in one pass and hands its per-row
// acceptance to the controller as external rows from row 0; the controller picks the window; the wall time from
// commit to commit is the window's cost. Verify costs follow the recorded C1 shape (R2 30, R4 35, R8 44, R16 56 ms),
// the block pass costs 6 ms and an owner's first window pays 30 ms of first touch.
struct BlockDraftOps {
    std::uint32_t depth=7U;
    [[nodiscard]] bool commit_through(std::uint64_t) {return true;}
    [[nodiscard]] std::string closed() const {return {};}
    void restart(std::uint32_t,std::uint64_t) {}
    void draft(std::uint32_t k,std::vector<std::uint32_t>& out) {out.assign(k,5U);}
    void accept(std::span<const std::uint32_t>) {}
    [[nodiscard]] std::uint32_t max_depth() const {return depth;}
};
struct BlockRun {
    std::vector<std::uint32_t> rows;            // the window of every cycle
    std::map<std::uint32_t,std::uint64_t> used; // rows -> cycles
    std::uint64_t tokens=0;double ms=0.0;
    strix::spec::dflash::BlockProposalStats stats;
    [[nodiscard]] double rate() const {return static_cast<double>(tokens)/ms;}
};
// accepted(cycle, proposed): leading proposals the target accepts in that cycle.
template<class Accepted>
BlockRun block_run(std::vector<std::uint32_t> owners,bool seeded,bool adaptive,bool gears,std::size_t cycles,Accepted accepted) {
    using namespace strix::spec::dflash;
    const auto cost=[](std::uint32_t rows){return rows==2U?30.0:rows==4U?35.0:rows==8U?44.0:56.0;};
    MtpMinPWindowController c(owners,0.35F,Model::robust,64,false,seeded,seeded);
    c.set_external_adaptive(adaptive);
    BlockAdaptation adaptation;
    adaptation.enabled=adaptive;
    adaptation.arbitrate=false; // the width choice alone
    if(gears) {
        strix::spec::BurstHysteresisConfig burst; // the Qwen4 policy values ([drafter.policy.burst])
        burst.b8_to_b16_promote=6U;burst.b16_hold_min=5U;burst.b4_enter_ema=1.8;burst.b4_recover_min=3U;
        burst.ema_alpha=0.25;burst.initial_ema=3.0;
        adaptation.burst=burst;
    }
    BlockProposalController<BlockDraftOps> proposer(BlockDraftOps{owners.back()-1U},adaptation);
    std::vector<std::uint8_t> fits(owners.size(),1U);
    std::vector<bool> touched(owners.size(),false);
    strix::spec::BlockProposal proposal;
    BlockRun out;
    std::uint64_t position=100U;
    for(std::size_t cycle=0;cycle<cycles;++cycle) {
        proposer.propose(7U,position,owners.back()-1U,proposal);
        const auto n=proposal.tokens.size();
        std::vector<float> p;
        for(const auto a:proposal.acceptance) p.push_back(static_cast<float>(a));
        c.set_external_rows(0U,proposal.acceptance,true);
        const auto chosen=c.choose(p,n,fits,0.0);
        c.clear_external_rows();
        if(chosen==MtpMinPWindowController::serial) {expect(false,"an external block cycle never falls to serial rows here");break;}
        const auto rows=owners[chosen];
        const auto verified=static_cast<std::uint32_t>(std::min<std::size_t>(n,rows-1U));
        const auto hit=std::min<std::uint32_t>(accepted(cycle,verified),verified);
        const std::vector<std::uint32_t> emitted(hit+1U,5U);
        const double ms=cost(rows)+6.0+(touched[chosen]?0.0:30.0);
        touched[chosen]=true;
        if(cycle) c.observe(chosen,emitted.size(),ms); // the first cycle is untimed
        proposer.committed(strix::spec::BlockCycle{7U,position,emitted,verified,hit,true});
        position+=emitted.size();
        out.rows.push_back(rows);++out.used[rows];out.tokens+=emitted.size();out.ms+=ms;
    }
    out.stats=proposer.stats();
    return out;
}
void external_block_width() {
    const auto all=[](std::size_t,std::uint32_t proposed){return proposed;};
    // Low acceptance (prose): 0, 1 or 2 leading proposals right, 1.0 on average.
    const auto prose=[](std::size_t cycle,std::uint32_t){
        constexpr std::uint32_t pattern[6]{1U,0U,2U,1U,0U,2U};return pattern[cycle%6U];};
    for(const bool seeded:{false,true}) {
        // (1) High acceptance on the 2/4/8 route: the widest window from the first cycle, no narrower window probed.
        const auto code=block_run({2U,4U,8U},seeded,true,true,48U,all);
        expect(code.used.size()==1U && code.used.count(8U)==1U,"block width: a text the source follows keeps R8 on every cycle");
        expect(code.tokens==48U*8U,"block width: full blocks emit 1 + 7 ids per cycle");
        // The incumbent probes R4 and R2 once each (and pays their first touch) on the same text.
        const auto probed=block_run({2U,4U,8U},seeded,false,false,48U,all);
        expect(probed.used.count(2U)==1U && probed.used.count(4U)==1U && code.rate()>probed.rate(),
            "block width: off (=0) restores the probe of every width; adaptive is not slower on full blocks");
        // (1b) A route with a 16-row window: the gear promotes B8 to B16 on the first full block and the controller
        // takes the 16-row window (measured first, then ranked) for the rest of the text.
        const auto burst=block_run({2U,4U,8U,16U},seeded,true,true,48U,all);
        expect(burst.rows.front()==8U,"burst: the first cycle drafts B8 (7 proposals, the 8-row window)");
        expect(burst.rows[1]==16U && burst.rows[2]==16U,"burst: a full block promotes to B16 and the 16-row window is measured");
        std::uint64_t wide=0;for(std::size_t i=1;i<burst.rows.size();++i) wide+=burst.rows[i]==16U?1U:0U;
        expect(wide==burst.rows.size()-1U,"burst: every later cycle verifies 16 rows");
        expect(burst.stats.gear_rounds[2]==47U && burst.stats.gear_rounds[1]==1U && burst.stats.gear_rounds[0]==0U,
            "burst: one B8 pass, then B16");
        expect(burst.tokens==8U+47U*16U && burst.rate()>1.5*code.rate(),"burst: 1 + 15 ids per cycle, above 1.5x the R8 rate");
        // The same route without a 16-row window drafts B16 as B8 (the route bound).
        expect(code.stats.gear_rounds[2]==0U && code.stats.gear_rounds[1]==48U && code.stats.gear_limited==0U,
            "burst: a route of 8 rows counts its 7-id passes as B8");
        // A B16 text that turns hard falls back: B8 at once, B4 once the moving average is low.
        const auto turn=block_run({2U,4U,8U,16U},seeded,true,true,40U,
            [](std::size_t cycle,std::uint32_t proposed){return cycle<12U?proposed:std::uint32_t{cycle%3U==0U?1U:0U};});
        // The gear leaves B16 on the first short round; the window follows the acceptance, which forgets the full
        // blocks at its keep rate (their fifteen rows a round outweigh one rejected row for a few rounds).
        std::uint64_t late_wide=0;for(std::size_t i=22U;i<turn.rows.size();++i) late_wide+=turn.rows[i]>4U?1U:0U;
        expect(turn.rows[11]==16U && turn.rows[13]<=8U,"burst: the first short round ends the 16-row windows");
        expect(late_wide==0U,"burst: ten cycles after the text turns hard no window is wider than 4 rows");
        expect(turn.stats.gear_rounds[0]>0U,"burst: the gear reaches B4");

        // (2) Low acceptance: two cycles measure the widest window, the third is already 4 rows or fewer, and the
        // wide window never returns.
        const auto cut=block_run({2U,4U,8U},seeded,true,true,48U,prose);
        expect(cut.rows[0]==8U && cut.rows[1]==8U,"block width: the widest window is measured first (two cycles)");
        bool narrow=true;for(std::size_t i=2;i<cut.rows.size();++i) narrow=narrow && cut.rows[i]<=4U;
        expect(narrow,"block width: low acceptance cuts to 4 rows or fewer within 3 cycles and stays there");
        // The incumbent keeps R8: its narrower owners carry the first touch of their one probe.
        const auto stuck=block_run({2U,4U,8U},seeded,false,false,48U,prose);
        // Under the seeded costs (the fast and turbo route) the incumbent stays at R8. Without them it reaches R4
        // after probing every width, and the two choices then differ by the cycles each spent finding it.
        expect(seeded?cut.rate()>1.1*stuck.rate():cut.rate()>0.98*stuck.rate(),
            "block width: the cut beats the incumbent choice on a low-acceptance text");
        // Without the gears the controller alone makes the same cut (the gears only shorten the pass).
        const auto plain=block_run({2U,4U,8U},seeded,true,false,48U,prose);
        bool plain_narrow=true;for(std::size_t i=2;i<plain.rows.size();++i) plain_narrow=plain_narrow && plain.rows[i]<=4U;
        expect(plain_narrow,"block width: the controller cuts by itself when no gear is bound");
        // A mid text: every proposal is right with probability one half given the ones before it (a fixed
        // pseudo-random sequence). At these costs R4 is the best fixed width (1.875 ids per 41 ms against 1.5 per
        // 36 ms and 1.99 per 50 ms): most cycles take it and the run is within a few percent of always taking it.
        const auto coin=[](std::size_t cycle,std::uint32_t proposed){
            std::uint32_t hit=0U;
            for(;hit<proposed;++hit) {
                auto x=static_cast<std::uint32_t>(cycle*131U+hit)*2654435761U;x^=x>>15U;x*=2246822519U;x^=x>>13U;
                if((x&1U)==0U) break;
            }
            return hit;};
        const auto mid=block_run({2U,4U,8U},seeded,true,false,240U,coin);
        const auto mid4=block_run({4U},seeded,true,false,240U,coin);
        expect(mid.used.count(4U) && 2U*mid.used.at(4U)>mid.rows.size(),"block width: a mid text takes the 4-row window on most cycles");
        expect(mid.rate()>0.93*mid4.rate(),"block width: a mid text runs within 7 % of the best fixed width");
    }
    // Another sequence (a cycle that does not begin where the last commit ended) starts in B8 again.
    {
        using namespace strix::spec::dflash;
        BlockAdaptation adaptation;
        adaptation.enabled=true;adaptation.arbitrate=false;
        strix::spec::BurstHysteresisConfig burst;
        burst.b8_to_b16_promote=6U;burst.b16_hold_min=5U;burst.b4_enter_ema=1.8;burst.b4_recover_min=3U;
        burst.ema_alpha=0.25;burst.initial_ema=3.0;
        adaptation.burst=burst;
        BlockProposalController<BlockDraftOps> proposer(BlockDraftOps{15U},adaptation);
        strix::spec::BlockProposal proposal;
        std::uint64_t position=100U;
        const std::vector<std::uint32_t> one{5U};
        for(int i=0;i<8;++i) {
            proposer.propose(7U,position,15U,proposal);
            proposer.committed(strix::spec::BlockCycle{7U,position,one,static_cast<std::uint32_t>(proposal.tokens.size()),0U,true});
            position+=1U;
        }
        expect(proposer.gear_block()==4U,"gear: rejected rounds reach B4");
        proposer.propose(7U,position,15U,proposal);
        expect(proposal.tokens.size()==3U,"gear: B4 drafts three ids");
        proposer.committed(strix::spec::BlockCycle{7U,position,one,3U,0U,true});
        proposer.propose(7U,40U,15U,proposal); // the next request of the lane
        expect(proposer.gear_block()==8U && proposal.tokens.size()==7U,
            "gear: the first proposal of a new sequence already starts in B8");
        expect(proposal.acceptance.front()==0.6,
            "gear: a new sequence does not inherit the previous text's acceptance");
        proposer.committed(strix::spec::BlockCycle{7U,40U,one,static_cast<std::uint32_t>(proposal.tokens.size()),0U,true});
        expect(proposer.gear_block()==8U,"gear: another sequence starts in B8");
        proposer.propose(7U,41U,15U,proposal);
        expect(proposal.tokens.size()==7U,"gear: its next pass drafts seven ids");
    }
    // Costs: an owner without a clean sample is priced from the clean ones.
    {
        MtpMinPWindowController c({2U,4U,8U,16U},0.35F,Model::robust);
        c.set_external_adaptive(true);
        const std::vector<double> acceptance(15U,0.9);
        std::vector<float> p(15U,0.9F);
        const std::array<std::uint8_t,4> fits{1U,1U,1U,1U};
        c.set_external_rows(0U,acceptance,true);
        expect(c.choose(p,15U,fits)==3U,"block width: the widest window the proposal fills is chosen unmeasured");
        c.observe(3U,16U,90.0);c.observe(3U,16U,56.0); // warm-up, then one clean sample
        expect(c.choose(p,15U,fits)==3U,"block width: a high acceptance keeps the widest window");
        const std::vector<double> low(15U,0.2);
        std::vector<float> q(15U,0.2F);
        c.set_external_rows(0U,low,true);
        expect(c.choose(q,15U,fits)==0U,"block width: a low acceptance takes the narrowest window at its inferred cost");
        // Seven proposals cap the choice at the 8-row window.
        c.set_external_rows(0U,std::span<const double>(acceptance).first(7U),true);
        expect(c.choose(std::span<const float>(p).first(7U),7U,fits)==2U,"block width: the proposal bounds the window");
        // A window that does not fit is never chosen.
        const std::array<std::uint8_t,4> no16{1U,1U,1U,0U};
        c.set_external_rows(0U,acceptance,true);
        expect(c.choose(p,15U,no16)==2U,"block width: an owner that does not fit is skipped");
        c.clear_external_rows();
        // A copy span from row 0 is not a block pass: it keeps the incumbent probe of every unmeasured width.
        c.set_external_rows(0U,low);
        const auto copy_choice=c.choose(q,15U,fits);
        MtpMinPWindowController off({2U,4U,8U,16U},0.35F,Model::robust);
        off.set_external_adaptive(false);
        off.observe(3U,16U,90.0);off.observe(3U,16U,56.0);
        off.set_external_rows(0U,low,true);
        expect(copy_choice!=0U && copy_choice==off.choose(q,15U,fits),
            "block width: a copy span takes the incumbent choice (the one of the switch off) with the switch on");
        c.clear_external_rows();
        // begin_session keeps the switch.
        c.set_external_adaptive(false);c.begin_session();
        expect(!c.external_adaptive(),"block width: a new session keeps the configured switch");
    }
}
} // namespace

int main() {
    paired_schedule();
    external_block_width();
    {
        expect(strix::mtp_seeded_minp(true,false,"seeded-minp") &&
            !strix::mtp_seeded_minp(false,false,"seeded-minp") &&
            !strix::mtp_seeded_minp(true,true,"seeded-minp") &&
            !strix::mtp_seeded_minp(true,false,"min-p") && strix::mtp_seeded_minp(true,false,"") &&
            !strix::mtp_seeded_minp(false,false,"") && !strix::mtp_seeded_minp(true,true,"") &&
            !strix::mtp_seeded_minp(true,false,"priced-minp") && !strix::mtp_seeded_minp(true,false,"depth"),
            "seeded min-p is the FAST/TURBO default; min-p, another controller, EXACT and the baseline keep theirs");
        MtpMinPWindowController seeded({2U,4U,8U},0.5F,Model::robust,2,false,true,true);
        const std::array<float,1> weak{0.6F},strong{0.95F};
        const std::array<float,3> verified{0.95F,0.95F,0.95F};
        const std::array<std::uint8_t,3> fits{1U,1U,1U};
        const auto cold=seeded.draft_schedule();
        expect(cold.horizon==1U && cold.owners[0].cost==1.0 && cold.owners[1].cost==1.5 &&
            cold.owners[2].cost==2.5 && seeded.measured_costs(1U).empty(),
            "relative prior prices each owner without inventing timed samples");
        expect(!seeded.worth_drafting(strong) && seeded.choose(strong,strong.size(),fits)==0U,
            "cold seeded min-p starts with one draft and the narrow window");
        seeded.observe(0U,2U,10.0,1U,2.0);
        const auto anchored=seeded.draft_schedule();
        expect(anchored.draft==2.0 && anchored.owners[0].cost==8.0 && anchored.owners[1].cost==12.0 &&
            anchored.owners[2].cost==20.0,"the first timed R2 sample scales the unmeasured priors");
        expect(!seeded.worth_drafting(weak) && seeded.worth_drafting(strong) &&
            !seeded.worth_drafting(strong,2U),"a wider window has to earn its draft work within the budget");
        expect(anchored.keep(1U,strong.data(),nullptr)==seeded.worth_drafting(strong),
            "host and device snapshots use the same seeded decision");
        expect(seeded.choose(verified,verified.size(),fits,6.0)==1U,"a profitable R4 can replace its prior");
        // Priced draft steps: observe() takes the cycle including its draft time and ranks the verify part (30 - 6 = 24 ms)
        // plus the paid draft: R4 3.71 tokens / 30 ms < R2 1.95 tokens / 14 ms.
        seeded.observe(1U,2U,30.0,3U,6.0);
        for(unsigned n=0;n<6U;++n)
            expect(seeded.choose(verified,verified.size(),fits,6.0)==0U,
                "a costly R4 gets no forced warm-up or periodic reprobe");
        seeded.begin_session();
        expect(seeded.seeds_short_prompt_costs() && seeded.draft_schedule().horizon==1U &&
            seeded.owner_stats()[1].cycles==0U,"a reused verifier starts each short request cold");
    }
    {
        using Kind = strix::spec::MtpDraftSchedule::Kind;
        expect(strix::mtp_priced_minp(true, false, "priced-minp"), "explicit TURBO enables priced min-p");
        expect(!strix::mtp_priced_minp(false, false, "priced-minp") &&
               !strix::mtp_priced_minp(true, true, "priced-minp") &&
               !strix::mtp_priced_minp(true, false, ""), "baseline, lower tiers and no override keep the incumbent");
        MtpMinPWindowController priced({2U,4U,8U},0.5F,Model::robust,64,false,true);
        const std::array<MtpMinPWindowController::CostPrior,1> priors{{{2U,48.0,4U}}};
        priced.seed_costs(priors);
        expect(priced.active_priors()==0U,"inclusive persisted costs do not seed separated estimates");
        for (unsigned n=0;n<4U;++n) {
            priced.observe(0U,2U,12.0,1U,4.0);
            priced.observe(1U,3U,24.0,3U,12.0);
        }
        const auto schedule=priced.draft_schedule(3U);
        expect(schedule.kind==Kind::priced_min_p && schedule.horizon==3U && schedule.draft==4.0,
            "priced min-p exports the measured draft-step cost and the current depth budget");
        expect(schedule.owners[0].cost==8.0 && schedule.owners[1].cost==12.0,
            "priced min-p owner samples exclude draft work");
        const std::array<float,1> confidence{0.9F};
        expect(priced.worth_drafting(confidence,3U)==schedule.keep(1U,confidence.data(),nullptr),
            "host continuation uses the same schedule as the device");
        const std::array<float,3> verified{0.6F,0.6F,0.6F};
        const std::array<std::uint8_t,3> fits{1U,1U,1U};
        expect(priced.choose(verified,3U,fits)==0U && priced.choose(verified,3U,fits,20.0)==1U,
            "verify sizing includes the draft time already paid");
        priced.begin_session();
        const auto cold=priced.draft_schedule();
        expect(cold.kind==Kind::priced_min_p && cold.draft==0.0 && cold.owners[0].cost==0.0,
            "request reset preserves policy and clears measured costs");
        MtpMinPWindowController deterministic({2U,4U,8U},0.5F,Model::robust,64,true,true);
        expect(deterministic.draft_schedule().kind==Kind::off,"timing-independent sessions decline priced min-p");
    }
    {
        // budget-measured: synthetic topology costs (policy behaviour, not device measurements).
        using C=strix::MtpBatchWindowController;
        const auto rule=C::parse_rule("budget-measured");
        expect(rule.budget && rule.measured_lanes==0x1FEU,"measured policy is explicit");
        expect(C::parse_rule("budget-fit").measured_lanes==0U && C::parse_rule("measured").measured_lanes==0U,
            "budget-fit is the affine rule and measured needs the budget rule");
        // One resolver: the serving default (no STRIX_MTP_JOINT_PLAN) is the plain budget rule with the auto lane table,
        // the same value the CLI cohort path resolves.
        expect(C::parse_rule("budget").measured_lanes==strix::mtp_serve_row_measured_lanes(),"plain budget takes the lane table");
        expect(strix::mtp_serve_row_measured_lane_list("7,8")==((1U<<7U)|(1U<<8U)) && strix::mtp_serve_row_measured_lane_list("7")==(1U<<7U)
            && strix::mtp_serve_row_measured_lane_list("9")==0U && strix::mtp_serve_row_measured_lane_list("7,x")==0U,"lane list override");
        if(!::strix::levers::raw("STRIX_SERVE_ROW_MEASURED") && !::strix::levers::raw("STRIX_MTP_JOINT_PLAN") && !::strix::levers::raw("STRIX_SERVE_ROW_BUDGET"))
            expect(C::rule_from_env(false).measured_lanes==strix::kMtpRowMeasuredAutoLanes,"serve and CLI default = auto table");
        const std::array<float,7> p{1,1,1,1,1,1,1};
        std::vector<C::Request> q;
        for(std::uint32_t i=0;i<8U;++i) q.push_back({i,8U,p});
        const std::vector<std::uint32_t> r2(8,2U),r4(8,4U),a2(8,1U),a4(8,3U);
        C measured(8,rule);
        expect(measured.choose(q,32)==r2,"unmeasured C8 keeps the fixed two rows");
        for(int i=0;i<3;++i) measured.observe(q,r2,a2,8.0,150.0,8U);
        measured.observe(q,r4,a4,24.0,180.0,24U);
        expect(measured.choose(q,32)==r2,"a provisional topology does not price");
        for(int i=0;i<2;++i) measured.observe(q,r4,a4,24.0,180.0,24U);
        expect(measured.choose(q,32)==r4,"measured C8 buys productive R4 owners");
        C expensive(8,rule);
        for(int i=0;i<3;++i) {expensive.observe(q,r2,a2,8.0,150.0,8U);expensive.observe(q,r4,a4,24.0,450.0,24U);}
        expect(expensive.choose(q,32)==r2,"a measured expensive R4 topology loses to R2");
        // A C8 table never prices a C4 topology: the same state under the budget rule plans the same.
        const std::span<const C::Request> four(q.data(),4);
        C budget_copy=measured;budget_copy.set_rule(C::parse_rule("budget-fit"));
        expect(measured.choose(four,32)==budget_copy.choose(four,32),"an unmeasured lane count keeps the budget plan");
        for(auto& request:q) request.limit=2U;
        expect(measured.choose(q,32)==r2,"context limits bound the owners");
        for(auto& request:q) request.limit=8U;
        expect(measured.choose(q,16)==r2,"the row budget bounds the owners");
        // Bounded exploration through C8 (above the budget's lane bound), then the measured plan.
        bool deep=false;
        for(int i=0;i<10;++i) {
            const auto rows=measured.plan(q,32);
            std::uint32_t sum=0;
            for(auto r:rows) {expect(r==0U || r==2U || r==4U || r==8U,"valid physical owner");sum+=r?r:2U;deep=deep || r>2U;}
            expect(sum<=32U,"measured exploration stays in the row budget");
            if(i==9) expect(rows==r4,"measured exploitation follows the probes");
        }
        expect(deep,"measured probes explore deeper owners at eight lanes");
        C budget_only(8,C::parse_rule("budget-fit"));
        for(int i=0;i<10;++i) expect(budget_only.plan(q,32)==r2,"the budget rule keeps C8 at two rows");
        measured.save_shared();
        const auto before=measured.choose(q,32);
        for(int i=0;i<8;++i) measured.observe(q,r4,a4,24.0,900.0,24U);
        expect(measured.choose(q,32)==r2,"a slower measured topology is dropped");
        expect(measured.restore_shared() && measured.choose(q,32)==before,"A/B restore restores topology costs");
        // Per-lane placement: deep owners go to the lanes that accept.
        const std::array<float,7> none{0,0,0,0,0,0,0};
        std::vector<C::Request> mixed;
        for(std::uint32_t i=0;i<8U;++i) mixed.push_back({i,8U,i<4U?std::span<const float>(p):std::span<const float>(none)});
        C placed(8,rule);
        const std::vector<std::uint32_t> half{4,4,4,4,2,2,2,2},zero(8,0U);
        for(int i=0;i<3;++i) {
            placed.observe(mixed,r2,zero,0.0,150.0,0U);placed.observe(mixed,half,zero,0.0,170.0,0U);
            placed.observe(mixed,r4,zero,0.0,180.0,0U);
        }
        for(std::uint32_t i=0;i<8U;++i) placed.reset(i);
        expect(placed.choose(mixed,32)==half,"measured plan places R4 on the accepting lanes");
        // Audit case (yield calibration vs context candidates): seven lanes, one certain predictor draft and two
        // certain context drafts each (external_first=1), all accepted in R4. R2 100 ms delivers its 14 tokens, R4
        // 250 ms delivers 28 = what the complete candidates predict: 14/100 > 28/250, so R2 stays. A predictor-only
        // expectation (14 for R4) against 28 delivered would inflate R4 to 51.5 tokens and buy it.
        const std::array<float,3> ext{1,1,1};
        std::vector<C::Request> seven;
        for(std::uint32_t i=0;i<7U;++i) {seven.push_back({i,8U,ext});seven.back().external_first=1U;}
        const std::vector<std::uint32_t> s2(7,2U),s4(7,4U),s1(7,1U),s3(7,3U),s0(7,0U);
        C context(7,rule);
        for(int i=0;i<3;++i) {context.observe(seven,s2,s1,0.0,100.0,0U);context.observe(seven,s4,s3,0.0,250.0,0U);}
        expect(context.choose(seven,32)==s2,"context candidates do not inflate the R4 yield");
        // The reported failure, reproduced with the old runtime call shape (observe() fed the predictor prefix only).
        std::vector<C::Request> seven_prefix=seven;
        for(auto& r:seven_prefix) {r.probabilities=std::span<const float>(ext).first(1);r.external_first=SIZE_MAX;}
        C truncated(7,rule);
        for(int i=0;i<3;++i) {truncated.observe(seven_prefix,s2,s1,0.0,100.0,0U);truncated.observe(seven_prefix,s4,s3,0.0,250.0,0U);}
        expect(truncated.choose(seven,32)==s4,"a predictor-only expectation over-buys R4 (the runtime passes complete candidates)");
        C context_fast(7,rule);
        for(int i=0;i<3;++i) {context_fast.observe(seven,s2,s1,0.0,100.0,0U);context_fast.observe(seven,s4,s3,0.0,180.0,0U);}
        expect(context_fast.choose(seven,32)==s4,"a faster measured R4 with context candidates still wins");
        // Predictor histories ignore context candidates: observing the complete candidates or the predictor prefix
        // leaves the same histories (same affine-fit plan for a later predictor-only request).
        C full(4,C::parse_rule("calibrated")),prefix(4,C::parse_rule("calibrated"));
        const std::array<float,3> mix{0.9F,0.2F,0.2F};
        std::vector<C::Request> fq,pq;
        for(std::uint32_t i=0;i<4U;++i) {
            fq.push_back({i,8U,mix});fq.back().external_first=1U;
            pq.push_back({i,8U,std::span<const float>(mix).first(1)});
        }
        const std::vector<std::uint32_t> f4(4,4U),f3(4,3U),f1(4,1U);
        for(int i=0;i<6;++i) {
            full.observe(fq,f4,f3,1.0,120.0,4U);prefix.observe(pq,f4,f3,1.0,120.0,4U);
        }
        // Low-confidence predictor drafts: context candidates counted as accepted 0.2-confidence predictor drafts
        // would make them look certain and buy deep rows.
        const std::array<float,7> later{0.2F,0.2F,0.2F,0.2F,0.2F,0.2F,0.2F};
        std::vector<C::Request> lq;
        for(std::uint32_t i=0;i<4U;++i) lq.push_back({i,8U,later});
        expect(full.choose(lq,32)==prefix.choose(lq,32),"context candidates leave predictor histories unchanged");
        // Estimator lifetime: forty R4 cycles that deliver one token per lane, then the workload changes and R4
        // delivers its four; the aged calibration follows within sixteen cycles (the whole-history ratio would stay
        // at ~0.47 and keep R2 at 14/100 against 28*0.47/160).
        std::vector<C::Request> ctx7;
        for(std::uint32_t i=0;i<7U;++i) {ctx7.push_back({i,8U,ext});ctx7.back().external_first=0U;}
        C aged(7,rule);
        for(int i=0;i<3;++i) aged.observe(ctx7,s2,s1,0.0,100.0,0U);
        for(int i=0;i<40;++i) aged.observe(ctx7,s4,s0,0.0,160.0,0U);
        expect(aged.choose(ctx7,32)==s2,"an R4 topology that under-delivers is not bought");
        for(int i=0;i<16;++i) aged.observe(ctx7,s4,s3,0.0,160.0,0U);
        expect(aged.choose(ctx7,32)==s4,"the yield calibration ages with the workload");
    }
    for (const std::size_t count : {0U, 1U, 2U, 6U, 7U, 8U, 9U, 16U, 19U, 24U, 32U, 64U}) {
        for (std::size_t round = 0; round < count + 2U; ++round) {
            std::vector<unsigned> seen(count, 0U);
            strix::MtpBatchWindowController controller(count);
            for (const auto& group : strix::mtp_cohort_partition(count, round)) {
                expect(!group.empty() && group.size() <= 8U, "bounded joint group");
                std::vector<strix::MtpBatchWindowController::Request> requests;
                for (const auto slot : group) {
                    ++seen.at(slot);
                    requests.push_back({static_cast<std::uint32_t>(slot), 2U, {}});
                }
                const auto plan = controller.plan(requests, 32U);
                expect(plan.size() == group.size(), "controller accepts partition with stable global slot IDs");
            }
            expect(std::all_of(seen.begin(), seen.end(), [](unsigned n) { return n == 1U; }), "round covers every live slot once");
        }
        // Budget rule above the lane bound: fixed two rows per request, so one group (one logical target
        // execution) takes up to 64 requests = 128 rows; at or below the bound, and for searching rules, 8.
        for (std::size_t round = 0; round < count + 2U; ++round) {
            strix::MtpBatchWindowController budget(count, strix::MtpBatchWindowController::parse_rule("budget"));
            strix::MtpBatchWindowController search(count);
            // The cap under test: 64 (the default; STRIX_SERVE_JOINT_GROUP_LANES=8 is the old form) above the bound.
            const auto cap = count > strix::mtp_serve_row_budget_max_lanes() ? std::size_t{strix::kMtpJointGroupLanesMax} : std::size_t{8U};
            expect(search.max_group_lanes(count, round) == 8U, "searching rule keeps eight requests per group");
            expect(budget.max_group_lanes(count, round) == (count > strix::mtp_serve_row_budget_max_lanes() ?
                strix::mtp_serve_joint_group_lanes(round) : 8U), "budget rule cap follows the switch above the lane bound");
            expect(strix::mtp_serve_joint_group_lanes(round) == strix::kMtpJointGroupLanesMax,
                "default: one forward per sixty-four requests above the lane bound");
            expect(strix::kMtpJointGroupLanesMax == 64U && strix::kMtpJointGroupLanesMax <= strix::kCohortOperatorMaxSessions,
                "a group of sixty-four requests fits one wide cohort step");
            std::vector<unsigned> seen(count, 0U);
            const auto groups = strix::mtp_cohort_partition(count, round, cap);
            expect(groups.size() == (count + cap - 1U) / cap, "fewest groups for the cap");
            if (count > strix::mtp_serve_row_budget_max_lanes() && count <= 64U)
                expect(groups.size() == 1U, "C64 and below run one joint group (one verify pass)");
            for (const auto& group : groups) {
                expect(!group.empty() && group.size() <= cap, "group within the cap");
                std::vector<strix::MtpBatchWindowController::Request> requests;
                for (const auto slot : group) {
                    ++seen.at(slot);
                    requests.push_back({static_cast<std::uint32_t>(slot), 2U, {}});
                }
                const auto plan = budget.plan(requests, std::max<std::uint32_t>(32U, 2U * static_cast<std::uint32_t>(group.size())));
                expect(plan.size() == group.size(), "budget plan covers the group");
                if (group.size() > strix::mtp_serve_row_budget_max_lanes())
                    expect(std::all_of(plan.begin(), plan.end(), [](std::uint32_t r) { return r == 2U; }), "fixed two rows above the bound");
            }
            expect(std::all_of(seen.begin(), seen.end(), [](unsigned n) { return n == 1U; }), "wide round covers every live slot once");
        }
    }

    {
        MtpWindowCostEstimate legacy(Model::legacy);
        legacy.add(100.0);legacy.add(300.0);
        expect(std::abs(legacy.value()-125.0)<1e-9,"legacy estimate: first sample, then EMA 0.25 with the 2x cap");
        MtpWindowCostEstimate robust(Model::robust);
        robust.add(111.0);expect(robust.provisional() && robust.value()==111.0,"robust: one sample is provisional");
        robust.add(55.0);expect(robust.value()==55.0,"robust: provisional estimate is the minimum, a spike cannot inflate it");
        robust.add(56.0);robust.add(54.0);robust.add(500.0);
        expect(!robust.provisional() && robust.value()==56.0,"robust: median of recent samples ignores one outlier");
        for(int i=0;i<8;++i) robust.add(60.0);
        expect(robust.value()==60.0,"robust: the window of 8 samples follows a lasting change");
    }
    // The stall seen on hardware (code prompt, min-p controller): R4's first cost sample is a 111 ms spike, R8
    // gets only its warm-up window, R2 is measured next; from then on worth_drafting stops every chain after
    // one draft because R4 looks too slow, R8 is never reached and every cycle is R2.
    std::vector<std::vector<float>> script{
        {0.99F,0.99F,0.99F,0.5F}, {0.99F,0.99F,0.99F,0.5F}, // R4 warm-up, then the 111 ms sample
        {0.99F},                                           // full chain: R8 warm-up (not a sample)
        {0.5F}, {0.5F},                                    // weak first drafts: R2 warm-up and sample
        {0.99F}};                                          // then a confident workload
    const auto stuck=simulate(Model::legacy,script,400,111.0);
    expect(share(stuck,2)>0.95,"legacy: the spike keeps every later cycle in R2 (stall reproduced)");
    const auto fixed=simulate(Model::robust,script,400,111.0);
    expect(share(fixed,2)<0.05 && share(fixed,8)>0.9,"robust: re-probes recover R4/R8 and the workload runs in R8");
    expect(fixed.probes>=1 && fixed.probes<=8,"robust: probes are few and bounded");
    const double stuck_rate=static_cast<double>(stuck.tokens)/stuck.ms,fixed_rate=static_cast<double>(fixed.tokens)/fixed.ms;
    expect(fixed_rate>1.5*stuck_rate,"robust: tokens per ms recover");
    // Without the spike both cost models settle on the same windows.
    const auto clean_legacy=simulate(Model::legacy,script,400,55.0),clean_robust=simulate(Model::robust,script,400,55.0);
    expect(share(clean_legacy,8)>0.9 && share(clean_robust,8)>0.9,"no spike: both models run the confident workload in R8");
    // A probe never picks an owner that does not fit.
    {
        MtpMinPWindowController c({2U,4U,8U},0.8F,Model::robust,4);
        const std::vector<float> p{0.5F};
        const std::array<std::uint8_t,3> only_r2{1U,0U,0U};
        for(int i=0;i<40;++i) {
            const auto o=c.choose(p,1U,only_r2);
            expect(o==0U || o==MtpMinPWindowController::serial,"probe respects the fits mask");
            c.observe(o,1U,45.0);
        }
    }
    // A slot first observes cheap R2 cycles and slow deeper windows (for example
    // while other requests are scheduled), then serves a confident request.
    // Those individually plausible costs can suppress all deeper drafting: a
    // larger owner's fit-mask re-probe cannot help if the chain never reaches it.
    for(const auto model:{Model::legacy,Model::robust}) {
        MtpMinPWindowController reused({2U,4U,8U},0.7F,model,4);
        for(int k=0;k<10;++k) {
            reused.observe(0,2,20.0);reused.observe(1,4,200.0);reused.observe(2,8,300.0);
        }
        const std::vector<float> p{0.99F};
        expect(!reused.worth_drafting(p),"retained workload costs stop the next request at one draft");
        for(int k=0;k<200;++k)reused.calibrate(p,0,1);
        reused.set_external_rows(0,std::array<double,1>{0.01});
        reused.begin_session();
        MtpMinPWindowController fresh({2U,4U,8U},0.7F,model,4);
        expect(reused.worth_drafting(p),"request reset reopens deeper drafting from the prior");
        for(const auto& s:reused.owner_stats())
            expect(!s.cycles && !s.probes && s.cycle_ms==0.0,"reset clears costs and exploration history");
        const std::array<std::uint8_t,3> all{1U,1U,1U};
        const std::vector<float> chain{0.99F,0.85F,0.72F,0.4F};
        for(int k=0;k<80;++k) {
            const auto a=reused.choose(chain,chain.size(),all),b=fresh.choose(chain,chain.size(),all);
            expect(a==b,"reused request choices equal a fresh controller after reset");
            expect(reused.worth_drafting(p)==fresh.worth_drafting(p),"reset restores acceptance and external-row priors");
            reused.calibrate(chain,2,3);fresh.calibrate(chain,2,3);
            reused.observe(a,3,55.0);fresh.observe(b,3,55.0);
        }
    }
    // An implausible middle owner can also stay trapped: one fast re-probe
    // cannot displace a full median window of slow samples, and the larger
    // owner is never drafted even though its retained cost is competitive.
    {
        MtpMinPWindowController reused({2U,4U,8U},0.7F,Model::robust,64);
        for(int k=0;k<10;++k) {
            reused.observe(0,2,20.0);reused.observe(1,4,90.0);reused.observe(2,8,35.0);
        }
        const std::vector<float> p{0.99F};
        const std::array<std::uint8_t,3> all{1U,1U,1U};
        std::size_t probes=0,large=0;
        for(int k=0;k<128;++k) {
            const auto o=reused.choose(p,1,all);
            if(o==1U)++probes;
            if(o==2U)++large;
            reused.observe(o,2,o==0U?20.0:o==1U?25.0:35.0);
        }
        expect(probes==1U && large==0U,"a short reused session only gets one middle-owner re-probe");
        expect(reused.owner_stats()[2].cycle_ms==90.0 && !reused.worth_drafting(p),
            "one fast probe leaves the slow median and the deeper draft barrier intact");
        reused.begin_session();
        expect(reused.worth_drafting(p),"a new request clears the contaminated median without waiting for more probes");
    }
    {
        strix::MtpBatchWindowController joint(4);
        const std::vector<float> high(7,0.99F),low(7,0.01F);
        std::vector<strix::MtpBatchWindowController::Request> q{{0,8,high},{1,8,high}};
        const auto good=joint.choose(q,16);
        expect(good==std::vector<std::uint32_t>({8,8}),"joint selection retains deep, high acceptance windows");
        q[0].probabilities=low;q[1].probabilities=low;
        expect(joint.choose(q,16)==std::vector<std::uint32_t>({2,2}),"joint selection avoids low acceptance padding");
        q[0].limit=4;q[1].limit=2;q[0].probabilities=high;
        expect(joint.choose(q,16)==std::vector<std::uint32_t>({2,2}),"six physical rows cannot fall through to serial chunks");
        const std::vector<strix::MtpBatchWindowController::Request> tails{{0,2,{}},{1,2,{}},{2,2,{}}};
        expect(joint.choose(tails,16)==std::vector<std::uint32_t>({2,2,2}),"three R2-only tails retain admissible chunks");
        const std::vector<strix::MtpBatchWindowController::Request> triple{{0,8,{}},{1,8,{}},{2,8,{}}};
        const auto probe=joint.plan(triple,16);
        expect(probe==std::vector<std::uint32_t>({4,2,2}),"three-request exploration pads a valid eight-row cohort");
        q={{0,8,high},{1,8,high},{2,8,high},{3,8,high}};
        const auto bounded=joint.choose(q,16);
        std::uint32_t total=0;for(auto r:bounded) total+=r;
        expect(total<=16U,"joint exhaustive search respects the global row budget");
        q.resize(2);q[0].probabilities=low;q[1].probabilities=low;
        const std::array<std::uint32_t,2> rows{8,8},miss{0,0};
        for(int n=0;n<100;++n) joint.observe(q,rows,miss,200.0,30.0,14U);
        for(int k=0;k<9;++k) static_cast<void>(joint.plan(q,16)); // bounded exploration
        const auto no_draft=joint.plan(q,16);
        expect(no_draft==std::vector<std::uint32_t>({0,0}),"joint planning skips expensive unproductive drafts");
        joint.reset(0);joint.reset(1);
    }
    {
        // Plan rules (STRIX_MTP_JOINT_PLAN): a cap bounds every planned owner, probes included; the pooled
        // prior follows the request's own measured acceptance where deep history is thin.
        strix::MtpBatchWindowController::Rule capped;capped.cap=4;
        strix::MtpBatchWindowController cap(4,capped),production(4);
        const std::vector<strix::MtpBatchWindowController::Request> q{{0,8,{}},{1,8,{}},{2,8,{}},{3,8,{}}};
        for(int k=0;k<40;++k) {
            const auto planned=cap.plan(q,32);
            expect(std::all_of(planned.begin(),planned.end(),[](std::uint32_t r){return r<=4U;}),"cap4 plans no R8 owner");
        }
        expect(production.plan(q,32)==std::vector<std::uint32_t>({2,2,2,2}) && production.last_plan().probe,
            "the first production plan is the R2 exploration probe");
        strix::MtpBatchWindowController::Rule pool;pool.pooled=true;
        strix::MtpBatchWindowController pooled(2,pool),flat(2);
        const std::vector<strix::MtpBatchWindowController::Request> two{{0,8,{}},{1,8,{}}};
        const std::array<std::uint32_t,2> r2{2,2};
        const std::vector<float> one(1,0.5F);
        const std::vector<strix::MtpBatchWindowController::Request> seen{{0,8,one},{1,8,one}};
        // Depth 0 is seen 60 times and accepted 30 % of the time; deeper depths are never reached.
        for(int n=0;n<60;++n) {
            const std::array<std::uint32_t,2> acc{n%10<3?1U:0U,n%10<3?1U:0U};
            pooled.observe(seen,r2,acc,2.0,48.0,2U);flat.observe(seen,r2,acc,2.0,48.0,2U);
        }
        for(int k=0;k<9;++k) {static_cast<void>(pooled.plan(two,16));static_cast<void>(flat.plan(two,16));}
        const auto a=pooled.plan(two,16),b=flat.plan(two,16);
        expect(pooled.last_plan().expected<flat.last_plan().expected,"the pooled prior is below 0.8 at 30 % acceptance");
        expect(a[0]<=b[0] && a[1]<=b[1],"the pooled prior never plans deeper than the 0.8 prior");
    }
    {
        // Calibrated choose: confident-looking drafts (p 0.95) that the run keeps rejecting stop earning rows; the
        // production blend follows the per-depth history instead. Rule text round trip and in-process switch.
        const auto parsed=strix::MtpBatchWindowController::parse_rule("calibrated,cap4");
        expect(parsed.calibrated && parsed.cap==4U && !parsed.pooled,"rule text parses");
        const auto none=strix::MtpBatchWindowController::parse_rule("");
        expect(!none.calibrated && !none.pooled && none.cap==8U,"empty rule text = production");
        strix::MtpBatchWindowController c(2);
        const std::vector<float> sure(7,0.95F);
        const std::vector<strix::MtpBatchWindowController::Request> q{{0,8,sure},{1,8,sure}};
        const std::array<std::uint32_t,2> r8{8,8},deep{6,6},none_acc{0,0};
        // 60 cycles of p 0.5 drafts accepted deep (6 of 7) make the depth history favourable; 40 cycles where every
        // p 0.95 draft fails make the 0.95 bin bad.
        const std::vector<float> half(7,0.5F);
        const std::vector<strix::MtpBatchWindowController::Request> h{{0,8,half},{1,8,half}};
        for(int n=0;n<60;++n) c.observe(h,r8,deep,1.0,60.0,14U);
        for(int n=0;n<40;++n) c.observe(q,r8,none_acc,1.0,60.0,14U);
        const auto blended=c.choose(q,16);
        strix::MtpBatchWindowController::Rule cal;cal.calibrated=true;c.set_rule(cal);
        const auto calibrated=c.choose(q,16);
        expect(blended==std::vector<std::uint32_t>({8,8}),"the production blend follows the favourable depth history");
        expect(calibrated==std::vector<std::uint32_t>({2,2}),"calibrated choose verifies R2 for drafts that keep failing");
        std::vector<strix::MtpBatchWindowController::Request> ctx{{0,8,sure},{1,8,sure}};
        ctx[0].external_first=0;ctx[1].external_first=0;
        expect(c.choose(ctx,16)==blended,"context rows keep the production estimate under the calibrated rule");
    }
    {
        using Controller=strix::MtpBatchWindowController;
        const char* previous=::strix::levers::raw("STRIX_MTP_JOINT_PLAN");
        const bool had_previous=previous!=nullptr;
        const std::string saved=previous?previous:"";
        const auto set_env=[](const char* value) {
#ifdef _WIN32
            _putenv_s("STRIX_MTP_JOINT_PLAN",value?value:"");
#else
            if(value) setenv("STRIX_MTP_JOINT_PLAN",value,1);
            else unsetenv("STRIX_MTP_JOINT_PLAN");
#endif
        };
        set_env(nullptr);
        const auto unset_default=Controller::rule_from_env();
        expect(unset_default.budget && !unset_default.calibrated,"unset env defaults to the row budget");
        const auto automatic=Controller::parse_rule("calibrated-c3");
        expect(automatic.calibrated && automatic.calibrated_min_members==3U && !automatic.budget,"calibrated-c3 parses to three plan members");
        expect(!Controller::rule_from_env(true).calibrated,"baseline defaults to production");
        for(const auto* text:{"production","0","calibrated","calibrated-c3"}) {
            set_env(text);
            const auto rule=Controller::rule_from_env(true);
            const auto parsed=Controller::parse_rule(text);
            expect(rule.calibrated==parsed.calibrated && rule.calibrated_min_members==parsed.calibrated_min_members,
                "explicit env rule wins over baseline and uses the rule-file parser");
        }
        set_env(had_previous?saved.c_str():nullptr);
        const auto combined=Controller::parse_rule("calibrated-c3,cap4 wave=3 restore");
        expect(combined.calibrated && combined.calibrated_min_members==3U && combined.cap==4U,
            "gated rule parses with cap and rule-file wave metadata");
        for(const auto* text:{"production","0"})
            expect(!Controller::parse_rule(text).calibrated,"production and 0 restore the old rule");

        // Identical trained histories make production and calibrated choose different owners.
        // Exercise group sizes on one controller, including a return below the threshold.
        Controller c(8,automatic);
        const std::vector<float> half(7,0.5F),sure(7,0.95F);
        std::vector<Controller::Request> q,h;
        for(std::uint32_t slot=0;slot<8U;++slot) {q.push_back({slot,8,sure});h.push_back({slot,8,half});}
        const std::vector<std::uint32_t> r8(8,8),deep(8,6),zero(8,0);
        for(int n=0;n<60;++n) c.observe(h,r8,deep,1.0,60.0,56U);
        for(int n=0;n<40;++n) c.observe(q,r8,zero,1.0,60.0,56U);
        for(const std::size_t count:{1U,2U,3U,4U,8U,2U}) {
            const auto group=std::span<const Controller::Request>(q).first(count);
            // Leave initial/periodic probes before checking acceptance-based choose.
            do {static_cast<void>(c.plan(group,64));} while(c.last_plan().probe);
            c.set_rule(Controller::parse_rule("production"));
            const auto production=c.choose(group,64);
            c.set_rule(Controller::parse_rule("calibrated"));
            const auto calibrated=c.choose(group,64);
            expect(production!=calibrated,"fixture distinguishes production and calibrated");
            c.set_rule(automatic);
            expect(c.choose(group,64)==(count>=3U?calibrated:production),"calibrated-c3 switches at three plan members");
            expect(c.choose(group,64)==c.choose(group,64),"choose repeats deterministically within the plan");
        }
    }
    {
        // Shared-state snapshot: plans after a restore repeat the plans after the save (costs, counters, bins).
        strix::MtpBatchWindowController c(2);
        const std::vector<strix::MtpBatchWindowController::Request> q{{0,8,{}},{1,8,{}}};
        expect(!c.restore_shared(),"restore without a snapshot is refused");
        for(int k=0;k<12;++k) static_cast<void>(c.plan(q,16));
        c.save_shared();
        std::vector<std::vector<std::uint32_t>> first,second;
        for(int k=0;k<40;++k) first.push_back(c.plan(q,16));
        expect(c.restore_shared(),"restore after a snapshot");
        for(int k=0;k<40;++k) second.push_back(c.plan(q,16));
        expect(first==second,"a restored controller replays the same plans");
    }
    {
        strix::MtpBatchWindowController growing(1), eager(5);
        const std::vector<float> probabilities(7, 0.8F);
        const std::vector<strix::MtpBatchWindowController::Request> initial{{0,8,probabilities}};
        const std::array<std::uint32_t,1> rows{8}, accepted{5};
        growing.observe(initial,rows,accepted,1.0,5.0,7);
        eager.observe(initial,rows,accepted,1.0,5.0,7);
        growing.resize_slots(5);
        growing.reset(4);eager.reset(4);
        const std::vector<strix::MtpBatchWindowController::Request> q{{0,8,probabilities},{4,8,probabilities}};
        expect(growing.choose(q,16)==eager.choose(q,16),"growth preserves old history and initializes appended slots like eager slots");
        expect(growing.plan(q,16)==eager.plan(q,16),"growth preserves shared planning state");
    }
    {
        // Budget rule: rows come from the shared row budget. Rows per lane shrink as lanes grow, every plan is
        // made of admitted owners, small totals are 4 or 8, and limits hold.
        using Controller=strix::MtpBatchWindowController;
        const auto rule=Controller::parse_rule("budget");
        expect(rule.budget && !Controller::parse_rule("calibrated-c3").budget,"budget rule name parses");
        Controller c(8,rule);
        const auto model=c.budget_cost();
        expect(!model.fitted && model.fixed_ms+model.lane_ms==34.0 && model.row_ms==6.0,"budget cost starts from the 34 + 6 x rows prior of one lane");
        const std::vector<float> sure(7,0.95F),poor(7,0.05F);
        std::uint32_t previous=UINT32_MAX;
        for(std::uint32_t lanes=1;lanes<=8U;++lanes) {
            std::vector<Controller::Request> q;
            for(std::uint32_t k=0;k<lanes;++k) q.push_back({k,8,sure});
            const auto rows=c.choose(q,32);
            std::uint32_t total=0,widest=0;
            for(const auto r:rows) {expect(r==2U || r==4U || r==8U,"budget rows are admitted owners");total+=r;widest=std::max(widest,r);}
            expect(total<=32U,"budget plan stays inside the row budget");
            expect(total>8U || total==4U || total==8U,"small budget totals are four or eight rows");
            expect(widest<=previous,"rows per lane do not grow with the lanes of a cycle");
            previous=widest;
            if(lanes==6U) expect(total>12U,"six confident lanes get more than the fixed table");
            if(lanes>6U) expect(total==2U*lanes && widest==2U,"above the lane bound every request gets the fixed two rows");
        }
        const std::vector<Controller::Request> one{{0,8,sure}},eight{{0,8,sure},{1,8,sure},{2,8,sure},{3,8,sure},{4,8,sure},
            {5,8,sure},{6,8,sure},{7,8,sure}};
        expect(c.choose(one,32).front()>c.choose(eight,32).front(),"one lane drafts deeper than eight lanes");
        const std::vector<Controller::Request> mixed{{0,8,sure},{1,8,poor},{2,8,sure},{3,8,poor}};
        const auto split=c.choose(mixed,32);
        expect(split[0]>=split[1] && split[2]>=split[3] && split[1]==2U && split[3]==2U,"rows go to the lanes whose drafts are likely");
        const std::vector<Controller::Request> limited{{0,2,sure},{1,4,sure},{2,8,sure}};
        const auto bounded=c.choose(limited,32);
        expect(bounded[0]==2U && bounded[1]<=4U,"budget rows respect each request's owner limit");
        const std::vector<Controller::Request> tails{{0,2,{}},{1,2,{}},{2,2,{}}};
        expect(c.choose(tails,32)==std::vector<std::uint32_t>({2,2,2}),"three two-row tails keep their small chunks");
        // Measured topologies replace the prior once rows and lanes moved apart: 20 + 10 x rows + 3 x lanes.
        Controller measured(8,rule);
        std::vector<Controller::Request> four,two;
        for(std::uint32_t k=0;k<4U;++k) four.push_back({k,8,sure});
        for(std::uint32_t k=0;k<2U;++k) two.push_back({k,8,sure});
        const auto before=measured.choose(four,32);
        const std::array<std::uint32_t,4> r2{2,2,2,2},r4{4,4,4,4},none{0,0,0,0};
        const std::array<std::uint32_t,2> p4{4,4},p8{8,8},none2{0,0};
        const auto ms=[](double base,double per_row,double per_lane,double row_count,double lane_count){return base+per_row*row_count+per_lane*lane_count;};
        for(int k=0;k<8;++k) {measured.observe(four,r2,none,0.0,ms(20,10,3,8,4),0);measured.observe(four,r4,none,0.0,ms(20,10,3,16,4),0);}
        expect(!measured.budget_cost().fitted,"one lane count does not identify the lane term: the prior stays");
        for(int k=0;k<8;++k) {measured.observe(two,p4,none2,0.0,ms(20,10,3,8,2),0);measured.observe(two,p8,none2,0.0,ms(20,10,3,16,2),0);}
        const auto fit=measured.budget_cost();
        expect(fit.fitted && std::abs(fit.fixed_ms-20.0)<1.0 && std::abs(fit.row_ms-10.0)<0.5 && std::abs(fit.lane_ms-3.0)<0.5,
            "budget cost follows the measured topologies");
        Controller dear(8,rule);
        for(int k=0;k<8;++k) {dear.observe(four,r2,none,0.0,ms(2,40,1,8,4),0);dear.observe(four,r4,none,0.0,ms(2,40,1,16,4),0);
            dear.observe(two,p4,none2,0.0,ms(2,40,1,8,2),0);dear.observe(two,p8,none2,0.0,ms(2,40,1,16,2),0);}
        const std::vector<float> half(7,0.5F);
        std::vector<Controller::Request> unsure;
        for(std::uint32_t k=0;k<4U;++k) unsure.push_back({k,8,half});
        std::uint32_t cheap_total=0,dear_total=0;
        for(const auto r:c.choose(unsure,32)) cheap_total+=r;
        for(const auto r:dear.choose(unsure,32)) dear_total+=r;
        expect(dear_total<=cheap_total && before.size()==4U,"dearer rows never widen the plan");
        // plan() before drafting: 0 = no draft, else an owner; the probe schedule still explores.
        Controller planner(4,rule);
        for(int k=0;k<40;++k) for(const auto r:planner.plan(four,32)) expect(r==0U || r==2U || r==4U || r==8U,"budget plan rows are owners or no draft");
    }
    // Served json on hardware: persisted priors R2 48 / R4 57 / R8 78.6 ms; R8's first window is untimed and its
    // first timed window is a 226 ms stall (steady R8 is 80 ms). With that one sample as R8's cost, drafting
    // stopped at three drafts and every later cycle ran in R4 (64 cycles instead of 35 for the same ids).
    // One more R8 window gives the provisional minimum its second sample, and the request runs in R8.
    double json_rate=0.0;
    {
        MtpMinPWindowController c({2U,4U,8U},0.8F,Model::robust);
        const std::array<MtpMinPWindowController::CostPrior,4> priors{{{1U,45.0,5U},{2U,48.0,103U},{4U,57.0,59U},{8U,78.6,20U}}};
        c.seed_costs(priors);
        const std::array<double,3> steady{48.0,57.0,80.0};
        const std::array<std::uint8_t,3> fits{1U,1U,1U};
        std::uint32_t r8_windows=0,r8_cycles=0;std::uint64_t tokens=0;double ms_total=0.0;
        for(int cycle=0;cycle<60;++cycle) {
            std::vector<float> p;
            for(std::size_t k=0;k<7U;++k) {p.push_back(0.99F);if(k+1U<7U && !c.worth_drafting(p)) break;}
            const auto chosen=c.choose(p,p.size(),fits);
            expect(chosen!=MtpMinPWindowController::serial,"json: a confident chain is verified by an owner");
            if(chosen==MtpMinPWindowController::serial) break;
            const std::uint32_t rows=chosen==0?2U:chosen==1?4U:8U;
            const auto emitted=std::min<std::size_t>(p.size(),rows-1U)+1U;
            double ms=steady[chosen]+static_cast<double>(p.size());
            if(rows==8U) {++r8_windows;if(r8_windows==1U) ms=93.6;else if(r8_windows==2U) ms=226.6;}
            c.calibrate(p,emitted-1U,rows-1U);
            c.observe(chosen,emitted,ms);
            if(rows==8U) ++r8_cycles;
            tokens+=emitted;ms_total+=ms;
        }
        expect(r8_cycles>=57U,"json: one slow first R8 sample does not keep the request in R4");
        json_rate=static_cast<double>(tokens)/ms_total;
        expect(json_rate>1.2*(4.0/(57.0+3.0)),"json: tokens per ms above an R4-only request");
    }
    // The extra window is bounded: an owner with one slow timed sample is the cap's choice once more; after a
    // second slow sample the cost model ranks it out and drafting stops before it again.
    {
        MtpMinPWindowController c({2U,4U,8U},0.8F,Model::robust);
        for(int k=0;k<4;++k) c.observe(1,4,60.0); // R4: warm-up + three samples
        c.observe(2,8,93.6);c.observe(2,8,226.6); // R8: warm-up + one slow sample
        const std::vector<float> full(7,0.99F),three(3,0.99F);
        const std::array<std::uint8_t,3> fits{1U,1U,1U};
        expect(c.worth_drafting(three),"single slow sample: drafting continues toward R8");
        expect(c.choose(full,full.size(),fits)==2U,"single slow sample: the cap R8 is chosen once more");
        c.observe(2,8,226.6);
        expect(!c.worth_drafting(three),"two slow samples: drafting stops before R8");
        expect(c.choose(full,full.size(),fits)==1U,"two slow samples: R4 ranks first");
        MtpMinPWindowController legacy({2U,4U,8U},0.8F,Model::legacy);
        for(int k=0;k<4;++k) legacy.observe(1,4,60.0);
        legacy.observe(2,8,93.6);legacy.observe(2,8,226.6);
        expect(legacy.choose(full,full.size(),fits)==1U,"legacy model unchanged: its first sample sets the estimate");
    }
    // Seeded min-p on a short request: the relative prior bootstraps only until two widths are timed; then an unmeasured
    // wider owner is priced on the request's measured slope. Recorded a62 code request: R2 23.71, R4 27.78 ms verify
    // made the 0.25-per-row prior price R8 at 59.27 ms, so R8 was never drafted toward nor sampled.
    std::ostringstream replay_line;
    {
        MtpMinPWindowController c({2U,4U,8U},0.35F,Model::robust,64,false,true,true);
        const std::array<std::uint8_t,3> fits{1U,1U,1U};
        c.observe(0U,2U,24.71,1U,1.0);
        expect(std::abs(c.owner_stats()[3].cycle_ms-59.275)<1e-9,"one timed width: the relative prior prices R8");
        c.observe(1U,4U,30.78,3U,3.0);
        const auto stats=c.owner_stats();
        expect(std::abs(stats[3].cycle_ms-(27.78+4.0*(27.78-23.71)/2.0))<1e-9 && stats[3].cycles==0U,
            "two timed widths: R8 is priced on the measured slope, without inventing a sample");
        const std::vector<float> three(3,0.95F),seven(7,0.95F);
        expect(c.worth_drafting(three) && c.draft_schedule().keep(3U,three.data(),nullptr),
            "confident drafts continue toward R8 on host and device snapshots");
        expect(c.choose(seven,seven.size(),fits,7.0)==2U,"confident seven drafts choose R8 at its measured-slope price");
        const std::vector<float> weak(3,0.6F);
        expect(!c.worth_drafting(weak),"mid-confidence drafts still stop before R8");
        // A cold first R8 window cannot rank it out: one more window at most, the second sample decides.
        c.observe(2U,8U,7.0+70.0,7U,7.0);
        expect(c.choose(seven,seven.size(),fits,7.0)==2U,"one slow R8 sample: ranked at the measured slope once more");
        c.observe(2U,8U,7.0+70.0,7U,7.0);
        expect(c.choose(seven,seven.size(),fits,7.0)==1U,"two slow R8 samples: R4 ranks first");
        // Mid widths interpolate between the nearest timed owners.
        MtpMinPWindowController mid({2U,4U,8U},0.35F,Model::robust,64,false,true,true);
        mid.observe(0U,2U,21.0,1U,1.0);mid.observe(2U,8U,37.0,7U,7.0);
        expect(std::abs(mid.owner_stats()[2].cycle_ms-(20.0+2.0*(30.0-20.0)/6.0))<1e-9,"R4 interpolates between R2 and R8");
        MtpMinPWindowController unpriced({2U,4U,8U},0.35F,Model::robust);
        unpriced.observe(0U,2U,24.0);unpriced.observe(0U,2U,24.0);unpriced.observe(1U,4U,30.0);unpriced.observe(1U,4U,30.0);
        expect(unpriced.owner_stats()[3].cycle_ms==0.0,"the unpriced min-p controller keeps its unmeasured owners at zero");

        // Shapes fitted to the recorded min-p arms: code 2.18 accepted per cycle over 40 cycles, 4.1 drafts per cycle,
        // R2/R4/R8 13/13/13; prose 1.09 per cycle over 122 cycles, R8 5 of 122. The same replay of the previous seeded
        // prior gives 48 code cycles per request with R8 in 4 % of them (recorded: 49 cycles, R8 never).
        const Shape code{0.93,0.5,0.7,0.5},prose{0.8,0.6,0.5,0.6};
        const auto sc=replay(true,code,127U,64U),mc=replay(false,code,127U,64U);
        const auto sp=replay(true,prose,255U,64U),mp=replay(false,prose,255U,64U);
        const auto cold=replay(true,code,127U,64U,40.0);
        const auto share8=[](const Replay& r){return static_cast<double>(r.windows[3])/static_cast<double>(r.cycles);};
        expect(share8(sc)>0.15 && static_cast<double>(sc.cycles)<1.1*static_cast<double>(mc.cycles),
            "code replay: seeded uses R8 and stays within 10 % of the min-p cycle count");
        expect(rate(sp)>=rate(mp) && share8(sp)<0.06,"prose replay: seeded is not slower than min-p and rarely widens to R8");
        expect(share8(cold)>0.15,"code replay with a 40 ms cold first R8 window still uses R8 after its first window");
        const auto line=[](const char* name,const Replay& r){
            std::ostringstream o;o<<' '<<name<<' '<<rate(r)<<" tok/ms acc/cyc "<<static_cast<double>(r.accepted)/static_cast<double>(r.cycles)
                <<" cycles/req "<<static_cast<double>(r.cycles)/64.0<<" R2/R4/R8 "<<r.windows[1]<<'/'<<r.windows[2]<<'/'<<r.windows[3]
                <<" drafts "<<r.drafts<<';';return o.str();};
        replay_line<<"; replay"<<line("code-seeded",sc)<<line("code-minp",mc)<<line("prose-seeded",sp)<<line("prose-minp",mp)
            <<line("code-seeded-coldR8",cold);
    }
    if(failures) {std::cerr<<failures<<" failure(s)\n";return 1;}
    std::cout<<"mtp window controller: json stall case tok/ms "<<json_rate<<"; legacy R2 share "<<share(stuck,2)<<", robust R8 share "<<share(fixed,8)
             <<" with "<<fixed.probes<<" probes; tok/ms "<<stuck_rate<<" -> "<<fixed_rate<<replay_line.str()<<'\n';
    return 0;
}
