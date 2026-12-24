#include "strix/spec/mtp/mtp_depth_window_controller.hpp"
#include "strix/serial_request.hpp"
#include "strix/spec/mtp/mtp_decode_policy.hpp"
#include "strix/spec/mtp/mtp_confidence_depth.hpp"
#include <array>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using C=strix::MtpDepthWindowController;
int failures=0;
void expect(bool ok,const char* msg) {if(!ok){std::cerr<<msg<<'\n';++failures;}}
void teach(C& c,std::size_t owner,std::size_t n,double d,double residual,int repeats=3) {
    const std::array<unsigned,3> rows{2,4,8};
    const std::vector<float> p(n,.99F);
    std::array<std::uint8_t,3> fits{};fits[owner]=1;
    for(int i=0;i<repeats;++i) {
        c.note_draft(static_cast<std::uint32_t>(n),d);
        const auto chosen=c.choose(p,n,fits);
        expect(chosen==owner,"training respects the only fitting owner");
        const auto accepted=std::min<std::size_t>(n,rows[owner]-1U);
        c.calibrate(p,accepted,rows[owner]-1U);
        c.observe(chosen,accepted+1,d+residual);
    }
}
struct Env {
    std::string key,old;bool had;
    static void set(const char* k,const char* v) {
#ifdef _WIN32
        _putenv_s(k,v?v:"");
#else
        if(v)setenv(k,v,1);else unsetenv(k);
#endif
    }
    Env(const char* k,const char* v):key(k),had(std::getenv(k)!=nullptr) {
        if(had)old=std::getenv(k);
        set(k,v);
    }
    ~Env(){set(key.c_str(),had?old.c_str():nullptr);}
};
}
int main() {
    const std::array<std::uint8_t,3> all{1,1,1};
    {
        // Greedy window rows: unset is automatic (multi-row head -> greedy rows, other heads -> per-row selectors, never
        // a refusal); "0" keeps per-row selectors; an explicit other value requires the multi-row head.
        using strix::spec::MtpGreedyRows;
        using strix::spec::mtp_greedy_rows_attach;
        using strix::spec::mtp_greedy_rows_mode;
        using strix::spec::mtp_greedy_rows_refused;
        const char* unset=nullptr;
        expect(mtp_greedy_rows_mode(unset)==MtpGreedyRows::automatic && mtp_greedy_rows_mode("0")==MtpGreedyRows::off &&
            mtp_greedy_rows_mode("1")==MtpGreedyRows::required,"greedy rows modes parse");
        expect(mtp_greedy_rows_attach(MtpGreedyRows::automatic,true) && !mtp_greedy_rows_attach(MtpGreedyRows::automatic,false) &&
            !mtp_greedy_rows_refused(MtpGreedyRows::automatic,false),"automatic greedy rows follow the head, never refuse");
        expect(!mtp_greedy_rows_attach(MtpGreedyRows::off,true) && !mtp_greedy_rows_refused(MtpGreedyRows::off,false),
            "greedy rows off keeps per-row selectors");
        expect(mtp_greedy_rows_attach(MtpGreedyRows::required,true) && mtp_greedy_rows_refused(MtpGreedyRows::required,false),
            "explicit greedy rows refuse a head without the multi-row form");
    }
    {
        using strix::profile::Name;
        using strix::spec::MtpConfidenceDepth;
        const auto disabled=MtpConfidenceDepth::resolve(Name::standard,{});
        expect(!disabled.enabled() && disabled.limit(8U)==8U && disabled.accepts(0.1F),
            "disabled policy preserves incumbent proposal depth and acceptance");
        for(const auto tier:{Name::fast,Name::turbo}) {
            const auto cut=MtpConfidenceDepth::resolve(tier,0.9);
            expect(cut.enabled() && cut.limit(8U)==7U && cut.limit(3U)==3U && cut.limit(0U)==0U,
                "confidence depth honors remaining room and caps at seven");
            expect(cut.accepts(0.9F) && !cut.accepts(std::nextafter(0.9F,0.0F)) &&
                !cut.accepts(std::numeric_limits<float>::quiet_NaN()),
                "the first probability below threshold ends the proposal");
        }
        bool rejected=false;
        try { static_cast<void>(MtpConfidenceDepth::resolve(Name::standard,0.9)); }
        catch(const std::invalid_argument&) { rejected=true; }
        expect(rejected,"EXACT refuses an explicit experimental confidence cut");
        rejected=false;
        try { static_cast<void>(MtpConfidenceDepth::resolve(Name::fast,1.01)); }
        catch(const std::invalid_argument&) { rejected=true; }
        expect(rejected,"the confidence threshold must be a probability");
    }
    {
        C c({2,4,8},.7F);
        const std::array copy{.75};
        const std::array p{.75F,.95F,.92F};
        c.set_external_rows(0,copy);
        expect(c.choose(p,p.size(),all)==1U,"the predictor can fill the window after a short context prefix");
        c.calibrate(p,0U,p.size());
        expect(c.depth_acceptance(1).tested==0,"a rejected copy censors the predictor suffix");
        c.calibrate(p,2U,p.size());
        expect(c.depth_acceptance(0).tested==0 && c.depth_acceptance(1).accepted==1 &&
            c.depth_acceptance(2).tested==1 && c.depth_acceptance(2).accepted==0,
            "calibration credits only predictor rows reached beyond the copy");
    }
    {
        using strix::spec::mtp_decode_declaration;
        using strix::spec::mtp_decode_policy;
        const auto flash = mtp_decode_declaration("qwen3.8-flash-next");
        const auto qwen4 = mtp_decode_declaration("qwen4-35b-a3b");
        expect(!qwen4.empty() && qwen4 != flash && mtp_decode_declaration("qwen3.8-27b").empty(),
            "declarations are selected by model name and unknown models have no candidate");
        const auto solo = mtp_decode_policy(flash, "gfx1151:xnack-", 1U, true, true);
        const auto shared = mtp_decode_policy(flash, "gfx1150", 4U, true, true);
        expect(solo.confidence_cut == .8F && solo.depth1_confidence_cut == .35F && !solo.group_by_depth && solo.require_width_identity,
            "solo gfx115x resolves the declared 0.8 cut, 0.35 depth-1 cut and its identity requirement");
        expect(!shared.confidence_cut && shared.group_by_depth && shared.proposal_vocabulary_rows == 32768U,
            "shared gfx115x groups by depth with a capped proposal vocabulary");
        const auto qwen4_solo = mtp_decode_policy(qwen4, "gfx1151", 1U, true, true);
        const auto qwen4_shared = mtp_decode_policy(qwen4, "gfx1151", 4U, true, true);
        expect(qwen4_solo.confidence_cut == .75F && qwen4_solo.depth1_confidence_cut == .35F && qwen4_solo.group_by_depth && qwen4_solo.proposal_q4_0 &&
            qwen4_solo.proposal_vocabulary_rows == 32768U && qwen4_solo.require_width_identity &&
            qwen4_shared.confidence_cut == .8F && qwen4_shared.depth1_confidence_cut == .35F && qwen4_shared.group_by_depth && qwen4_shared.proposal_q4_0 &&
            qwen4_shared.proposal_vocabulary_rows == 32768U && qwen4_shared.require_width_identity,
            "Qwen4 binds its own solo and shared decode rows");
        expect(!mtp_decode_policy(flash, "gfx11510", 1U, true, true).confidence_cut &&
            !mtp_decode_policy(qwen4, "gfx1201", 4U, true, true).group_by_depth &&
            !mtp_decode_policy(qwen4, "gfx1151", 4U, false, true).group_by_depth &&
            !mtp_decode_policy(qwen4, "gfx1151", 4U, true, false).group_by_depth &&
            !mtp_decode_policy({}, "gfx1151", 4U, true, true).group_by_depth,
            "wrong devices, sampled lanes and the off switch keep the baseline policy");

        // Depth-1 confidence cut <= 0.35 preserves R2 verify on mid-confidence first drafts while gating R4 at 0.75.
        {
            C d1({2,4,8}, qwen4_solo.confidence_cut.value());
            d1.set_depth1_min_probability(qwen4_solo.depth1_confidence_cut.value());
            const std::array mid_first{.50F,.50F,.50F};
            const std::array low_first{.20F,.95F,.95F};
            const std::array high_tail{.50F,.85F,.85F};
            expect(d1.choose(mid_first, mid_first.size(), all) == 0U,
                "depth-1 cut 0.35 selects R2 (owner 0) for p0=0.50 instead of serial");
            expect(d1.choose(low_first, low_first.size(), all) == C::serial || d1.choose(low_first, low_first.size(), all) == 0U,
                "p0 below depth-1 cut stays within R1/R2");
            expect(d1.choose(high_tail, high_tail.size(), all) == 1U,
                "depth-1 pass + depth>=2 >= 0.75 advances to R4");

            strix::MtpMinPWindowController m({2,4,8}, qwen4_solo.confidence_cut.value(),
                strix::MtpWindowCostEstimate::Model::robust, 64, /*timing_independent=*/true);
            m.set_depth1_min_probability(qwen4_solo.depth1_confidence_cut.value());
            expect(m.choose(mid_first, mid_first.size(), all) == 0U,
                "min-p controller honors depth-1 cut 0.35 for R2 while holding R4 at 0.75");
            expect(m.choose(low_first, low_first.size(), all) == strix::MtpMinPWindowController::serial,
                "min-p controller falls to serial below depth-1 cut 0.35");
            expect(m.choose(high_tail, high_tail.size(), all) == 1U,
                "min-p controller advances to R4 when depth-1 >= 0.35 and depth>=2 >= 0.75");
        }

        C c({2,4,8}, solo.confidence_cut.value());
        const std::array probabilities{.82F,.97F,.99F,.95F,.99F,.99F,.99F};
        c.calibrate(probabilities, 3U, 7U);
        for (int n = 0; n < 8; ++n) c.calibrate(probabilities, 0U, 7U);
        expect(c.depth_acceptance(0).tested == 9 && c.depth_acceptance(0).accepted == 1,
            "eight position-zero rejections count as eight tests and zero accepts");
        expect(c.depth_acceptance(1).tested == 1 && c.depth_acceptance(1).accepted == 1 &&
            c.depth_acceptance(3).tested == 1 && c.depth_acceptance(3).accepted == 0 &&
            c.depth_acceptance(4).tested == 0,
            "later proposals after a position-zero rejection receive no labels");
        const std::array below_cut{.79F,.98F,.98F};
        const std::array at_cut{.80F,.98F,.98F};
        expect(c.choose(below_cut, below_cut.size(), all) == 0U &&
            c.choose(at_cut, at_cut.size(), all) == 1U,
            "the declared confidence cut limits the fitting owner without relabeling proposals");

        const std::array<std::uint32_t,6> ranked{4U,1U,4U,9U,3U,2U};
        const auto ids = strix::spec::mtp_proposal_vocabulary(ranked, 5U, 3U);
        expect(ids == std::vector<std::uint32_t>({4U,1U,3U}), "shortlist preserves rank and valid original IDs");
        const std::array logits{.1F,.5F,9.0F,.3F,.4F};
        const auto target_before = strix::select_greedy_token(logits, logits.size());
        std::vector<float> compact;
        for (const auto id : ids) compact.push_back(logits[id]);
        if (ids.size() == 3U) {
            const auto proposal = ids[strix::select_greedy_token(compact, compact.size())];
            expect(proposal == 1U && target_before == 2U &&
                strix::select_greedy_token(logits, logits.size()) == target_before,
                "the full-vocabulary target rejects a different pick from the short head");
        }

        using strix::spec::mtp_verify_width_admitted;
        const strix::spec::MtpVerifyWidthProof r4_only{"width4-plan-a", {}};
        expect(mtp_verify_width_admitted(2U, {}, r4_only) &&
            mtp_verify_width_admitted(4U, "width4-plan-a", r4_only) &&
            !mtp_verify_width_admitted(4U, "width4-plan-b", r4_only) &&
            !mtp_verify_width_admitted(8U, "width4-plan-a", r4_only),
            "width identity cannot be reused across plans or physical widths");
    }
    {
        C c({2,4,8},.7F);
        const std::array p{.9F,.8F,.7F};
        c.calibrate(p,1,3);
        c.calibrate(p,2,2);
        expect(c.depth_acceptance(0).tested==2 && c.depth_acceptance(0).accepted==2,
               "first depth records both verified hits");
        expect(c.depth_acceptance(1).tested==2 && c.depth_acceptance(1).accepted==1,
               "first mismatch is the last comparable proposal in its window");
        expect(c.depth_acceptance(2).tested==0, "unreached or unverified positions provide no labels");
    }
    {
        C c({2,4,8},.7F);
        teach(c,0,1,1,10);teach(c,1,3,3,12);
        teach(c,2,4,4,1); // padding made this R8 sample unusually cheap
        teach(c,2,7,7,100);
        const std::array<float,7> p{.99F,.99F,.99F,.99F,.99F,.99F,.99F};
        c.note_draft(7,7);
        expect(c.choose(p,7,all)==1,"R8 padded cost must not price a full R8 chain");
        bool saw4=false,saw7=false;
        for(const auto& s:c.cost_stats())if(s.rows==8) {
            if(s.filled==4)saw4=s.ms==1;
            if(s.filled==7)saw7=s.ms==100;
        }
        expect(saw4 && saw7,"owner retains independent residual cost cells");
    }
    {
        C c({2,4,8},.7F,{0,0,0,0,0,0,0});
        teach(c,0,1,1,10);teach(c,1,3,3,12);teach(c,2,7,7,15,200);
        const std::array<float,3> p{.99F,.99F,.99F};
        expect(!c.worth_drafting(p),"selected easy R8 outcomes cannot replace the complete-position prior");
    }
    {
        C c({2,4},.8F);
        const std::array<float,3> p{.9F,.55F,.55F};
        const std::array<double,2> ext{.55,.55};
        const std::array<std::uint8_t,2> fits{1,1};
        c.set_external_rows(1,ext);
        expect(c.choose(p,3,fits)==1,"external source floor is not gated again by MTP min-p");
        c.clear_external_rows();
        expect(c.choose(p,3,fits)==0,"external rows cannot leak into the next request");
    }
    {
        C c({2,4,8},.7F);
        const std::array<float,7> p{.99F,.99F,.99F,.99F,.99F,.99F,.99F};
        const std::array<double,6> ext{.9,.9,.9,.9,.9,.9};
        const std::array<std::uint8_t,3> fits{0,0,1};
        for(int i=0;i<3;++i) {
            c.set_external_rows(1,ext);c.note_draft(1,1.25);
            const auto o=c.choose(p,7,fits);c.observe(o,3,20);
        }
        const auto s=c.draft_stats();
        expect(s.size()==1 && s[0].filled==1 && s[0].samples==3 && s[0].ms==1.25,
            "six external rows must not be charged as six MTP draft steps");
    }
    {
        C c({2,4,8},.7F,{.99,.99,.99,.99,.99,.99,.99});
        const std::array<double,3> residual{10,12,15};
        unsigned r8=0,late_r8=0;
        for(unsigned cycle=0;cycle<450;++cycle) {
            std::vector<float> p;
            for(unsigned k=0;k<7;++k){p.push_back(.99F);if(!c.worth_drafting(p))break;}
            const double draft_ms=static_cast<double>(p.size());
            c.note_draft(static_cast<std::uint32_t>(p.size()),draft_ms);
            const auto o=c.choose(p,p.size(),all);
            const auto rows=o==C::serial?1U:(o==0?2U:o==1?4U:8U);
            const auto accepted=o==C::serial?p.size():std::min<std::size_t>(p.size(),rows-1U);
            double wall=o==C::serial?10*static_cast<double>(accepted+1):residual[o];
            if(o==2 && ++r8==2)wall=95; // first sampled R8 is a host stall
            c.calibrate(p,accepted,o==C::serial?accepted+1:rows-1U);
            c.observe(o,accepted+1,wall+draft_ms);
            if(cycle>=350 && o==2)++late_r8;
        }
        std::uint64_t probes=0;for(const auto& s:c.cost_stats())probes+=s.probes;
        expect(late_r8>=95,"a slow first cost sample cannot permanently starve a deeper owner");
        expect(probes>=1 && probes<=8,"re-probes are bounded");
    }
    {
        Env a("STRIX_MTP_CONTROLLER","depth"),b("STRIX_MTP_DOMAIN","prose"),
            d("STRIX_MTP_MINP_PROSE",".83"),e("STRIX_MTP_DEPTH_PRIOR_PROSE",".8,.7,.6,.5,.4,.3,.2");
        expect(std::abs(strix::mtp_depth_domain_min_probability(.7F)-.83F)<1e-6F,"explicit domain threshold");
        expect(strix::mtp_depth_domain_prior()[6]==.2,"domain lookahead prior is separate at every depth");
        {
            Env off("STRIX_MTP_CONTROLLER",nullptr);
            expect(strix::mtp_depth_domain_min_probability(.7F)==.7F,"domain override is opt-in");
        }
        {
            Env bad("STRIX_MTP_DEPTH_PRIOR_PROSE",".8,.7");bool rejected=false;
            try{static_cast<void>(strix::mtp_depth_domain_prior());}catch(const std::invalid_argument&){rejected=true;}
            expect(rejected,"incomplete depth prior is rejected");
        }
    }
    {
        Env controller("STRIX_MTP_CONTROLLER", "depth"), domain("STRIX_MTP_DOMAIN", "math"),
            code("STRIX_MTP_DEPTH_PRIOR_CODE", ".1,.1,.1,.1,.1,.1,.1"),
            code_min("STRIX_MTP_MINP_CODE", ".9"), no_math("STRIX_MTP_DEPTH_PRIOR_MATH", nullptr),
            no_math_min("STRIX_MTP_MINP_MATH", nullptr);
        expect(strix::mtp_depth_domain_prior() == C::Prior{.5,.5,.5,.5,.5,.5,.5},
               "math without calibration keeps the neutral prior");
        expect(strix::mtp_depth_domain_min_probability(.7F) == .7F, "math inherits the caller threshold");
        Env prior("STRIX_MTP_DEPTH_PRIOR_MATH", ".95,.9,.85,.8,.75,.7,.65"),
            minp("STRIX_MTP_MINP_MATH", ".8");
        expect(strix::mtp_depth_domain_prior()[4] == .75, "math uses its own fifth-position prior");
        expect(strix::mtp_depth_domain_min_probability(.7F) == .8F, "math uses its own threshold");
        expect(strix::mtp_depth_state_line(.7F).find("domain=math") != std::string::npos,
               "math is named in the controller receipt");
    }
    if(failures)return 1;
    std::cout<<"depth controller prototype PASS\n";
}
