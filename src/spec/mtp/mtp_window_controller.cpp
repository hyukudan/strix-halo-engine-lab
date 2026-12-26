#include "strix/levers.hpp"
#include "strix/spec/mtp/mtp_window_controller.hpp"
#include "strix/spec/mtp/mtp_batch_window_controller.hpp"
#include "strix/serve/row_budget.hpp"
#include "strix/env_flags.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <stdexcept>
#include <string_view>
#include <utility>

namespace strix {
bool mtp_external_width_adapt_default() {
    static const bool on=envcfg::flag("STRIX_DFLASH_WIDTH_ADAPT",true,EnvFlagMatch::exact);
    return on;
}
bool mtp_external_pass_carry_default() {
    static const bool on=envcfg::flag("STRIX_DFLASH_PASS_CARRY",false,EnvFlagMatch::exact);
    return on;
}
void MtpWindowCostEstimate::add(double ms) {
    if(model_==Model::legacy) {
        constexpr double alpha=0.25;
        value_=samples_?value_+alpha*(std::min(ms,2.0*value_)-value_):ms;
        ++samples_;return;
    }
    recent_[samples_%recent_.size()]=ms;++samples_;
    const auto n=static_cast<std::size_t>(std::min<std::uint64_t>(samples_,recent_.size()));
    std::array<double,8> sorted{};
    for(std::size_t i=0;i<n;++i) { // insertion sort of at most 8 samples
        std::size_t j=i;
        while(j && sorted[j-1U]>recent_[i]) {sorted[j]=sorted[j-1U];--j;}
        sorted[j]=recent_[i];
    }
    value_=provisional()?sorted[0]:(n%2U?sorted[n/2U]:0.5*(sorted[n/2U-1U]+sorted[n/2U]));
}

MtpMinPWindowController::MtpMinPWindowController(std::vector<std::uint32_t> owner_rows,float min_probability,
    MtpWindowCostEstimate::Model model,std::uint64_t reprobe_cycles,bool timing_independent,bool price_draft,
    bool seed_short_prompt_costs)
    :serial_(model),draft_step_(model),model_(model),min_probability_(min_probability),
     depth1_min_probability_(min_probability),
     timing_independent_(timing_independent),price_draft_(price_draft && !timing_independent),
     seed_short_prompt_costs_(price_draft_ && seed_short_prompt_costs),reprobe_cycles_(reprobe_cycles) {
    if(owner_rows.empty() || !std::is_sorted(owner_rows.begin(),owner_rows.end()) || owner_rows.front()<2U ||
        std::adjacent_find(owner_rows.begin(),owner_rows.end())!=owner_rows.end() ||
        !(min_probability>=0.0F && min_probability<=1.0F))
        throw std::invalid_argument("MTP window controller requires distinct ascending owners and a probability in [0, 1]");
    for(const auto rows:owner_rows) {Owner o;o.rows=rows;o.cost=MtpWindowCostEstimate(model);o.interval=reprobe_cycles;owners_.push_back(o);}
}
namespace {
std::size_t bin(float p) {return std::min<std::size_t>(9U,static_cast<std::size_t>(std::max(p,0.0F)*10.0F));}
}
void MtpMinPWindowController::set_depth1_min_probability(float p) {
    if(!(p>=0.0F && p<=1.0F)) throw std::invalid_argument("MTP depth-1 minimum probability must be in [0, 1]");
    depth1_min_probability_=p;
}
void MtpMinPWindowController::begin_session() {
    std::vector<std::uint32_t> rows;
    for(const auto& o:owners_) rows.push_back(o.rows);
    const bool external_adaptive=external_adaptive_;
    const float depth1_min_p=depth1_min_probability_;
    *this=MtpMinPWindowController(std::move(rows),min_probability_,model_,reprobe_cycles_,timing_independent_,
        price_draft_,seed_short_prompt_costs_);
    external_adaptive_=external_adaptive;
    depth1_min_probability_=depth1_min_p;
}
bool MtpMinPWindowController::set_price_draft_steps(bool enabled,bool seed_short_prompt_costs) {
    enabled=enabled && !timing_independent_;
    seed_short_prompt_costs=enabled && seed_short_prompt_costs;
    if(enabled==price_draft_ && seed_short_prompt_costs==seed_short_prompt_costs_) return false;
    price_draft_=enabled;
    seed_short_prompt_costs_=seed_short_prompt_costs;
    begin_session();
    return true;
}
double MtpMinPWindowController::short_prompt_cost_scale() const noexcept {
    const auto& base=owners_.front().cost;
    if(base.samples()) return base.value();
    return serial_.samples()?serial_.value():1.0;
}
double MtpMinPWindowController::measured_width_cost(const Owner& owner) const noexcept {
    const Owner *below=nullptr,*below2=nullptr,*above=nullptr;
    for(const auto& o:owners_) { // ascending rows
        if(&o==&owner || !o.cost.samples()) continue;
        if(o.rows<owner.rows) {below2=below;below=&o;}
        else if(!above) above=&o;
    }
    if(!below || (!below2 && !above)) return 0.0;
    const Owner& a=above?*below:*below2;
    const Owner& b=above?*above:*below;
    const auto slope=std::max(0.0,(b.cost.value()-a.cost.value())/static_cast<double>(b.rows-a.rows));
    return below->cost.value()+slope*static_cast<double>(owner.rows-below->rows);
}
double MtpMinPWindowController::owner_cost(const Owner& owner) const noexcept {
    if(!seed_short_prompt_costs_) return cost(owner.cost,owner.prior);
    const auto measured=measured_width_cost(owner);
    // One own sample (it may carry the window's first touch) cannot price the owner above the request's measured
    // width slope: the rate model may choose it once more and its second sample decides.
    if(owner.cost.samples()) return owner.cost.samples()==1U && measured>0.0?std::min(owner.cost.value(),measured):owner.cost.value();
    if(measured>0.0) return measured;
    // Relative prior until the request has timed two widths: each extra verifier row adds a quarter of the narrow
    // window cost.
    return short_prompt_cost_scale()*(1.0+0.25*(owner.rows-owners_.front().rows));
}
void MtpMinPWindowController::seed_costs(std::span<const CostPrior> priors) {
    if(price_draft_) return; // Persisted costs include the draft chain.
    const auto set=[](const MtpWindowCostEstimate& c,double& prior,double ms){
        if(!c.samples() && std::isfinite(ms) && ms>0.0) prior=ms;};
    for(const auto& p:priors) {
        if(p.rows==1U) {set(serial_,serial_prior_,p.ms);continue;}
        for(auto& o:owners_) if(o.rows==p.rows) set(o.cost,o.prior,p.ms);
    }
    prior_age_=0;
}
std::size_t MtpMinPWindowController::active_priors() const noexcept {
    std::size_t n=!serial_.samples() && serial_prior_>0.0 ? 1U : 0U;
    for(const auto& o:owners_) if(!o.cost.samples() && o.prior>0.0) ++n;
    return n;
}
std::vector<MtpMinPWindowController::CostPrior> MtpMinPWindowController::measured_costs(std::uint64_t min_samples) const {
    std::vector<CostPrior> out;
    const auto take=[&](std::uint32_t rows,const MtpWindowCostEstimate& c){
        if(c.samples() && c.samples()>=min_samples) out.push_back({rows,c.value(),c.samples()});};
    take(1U,serial_);
    for(const auto& o:owners_) take(o.rows,o.cost);
    return out;
}
void MtpMinPWindowController::reset_costs() {
    serial_=MtpWindowCostEstimate(model_);draft_step_=MtpWindowCostEstimate(model_);serial_prior_=0.0;
    for(auto& o:owners_) {o.cost=MtpWindowCostEstimate(model_);o.prior=0.0;}
}
bool MtpMinPWindowController::fresh() const noexcept {
    if(choices_ || serial_.samples() || draft_step_.samples()) return false;
    for(const auto& o:owners_) if(o.cost.samples() || o.warmed) return false;
    for(const auto t:tested_) if(t!=0.0) return false;
    return true;
}
// Calibrated acceptance: the bin's observed rate with a two-draft prior at p.
double MtpMinPWindowController::acceptance(float p) const {const auto b=bin(p);return (accepted_[b]+2.0*p)/(tested_[b]+2.0);}
void MtpMinPWindowController::calibrate(std::span<const float> p,std::size_t accepted_drafts,std::size_t verified_rows) {
    for(std::size_t j=0;j<p.size() && j<verified_rows && j<=accepted_drafts;++j){
        if(j>=external_first_ && j-external_first_<external_.size())continue;
        const auto b=bin(p[j]);tested_[b]+=1.0;if(j<accepted_drafts)accepted_[b]+=1.0;}
}
void MtpMinPWindowController::set_external_rows(std::size_t first,std::span<const double> acceptance,bool block_pass) {
    external_first_=first;external_.assign(acceptance.begin(),acceptance.end());
    external_pass_=block_pass && first==0U && !external_.empty();
}
// Expected emitted tokens of an R-row prefix window when draft j is accepted
// with its calibrated probability, given that every earlier draft was accepted.
double MtpMinPWindowController::expected_tokens(std::uint32_t rows,std::span<const float> p) const {
    double expected=1.0,run=1.0;
    for(std::uint32_t j=1;j<rows && j<=p.size();++j){
        const std::size_t r=j-1U;
        run*=r>=external_first_ && r-external_first_<external_.size()?external_[r-external_first_]:acceptance(p[r]);
        expected+=run;}
    return expected;
}
spec::MtpDraftSchedule MtpMinPWindowController::draft_schedule(std::uint32_t max_draft_steps) const {
    spec::MtpDraftSchedule plan;
    if (timing_independent_ || min_probability_ <= 0.0F || owners_.size() > plan.max_depth ||
        owners_.back().rows - 1U > plan.max_depth || !external_.empty()) return plan;
    plan.kind = price_draft_ ? spec::MtpDraftSchedule::Kind::priced_min_p : spec::MtpDraftSchedule::Kind::min_p;
    if (price_draft_) {
        plan.horizon = std::min(max_draft_steps, owners_.back().rows - 1U);
        plan.draft = draft_step_.value();
        if (seed_short_prompt_costs_) {
            if (!owners_.front().cost.samples()) plan.horizon = std::min(plan.horizon, owners_.front().rows - 1U);
            if (!draft_step_.samples()) plan.draft = 0.25*short_prompt_cost_scale();
        }
    }
    plan.serial = cost(serial_, serial_prior_);
    std::copy(accepted_.begin(), accepted_.end(), plan.accepted);
    std::copy(tested_.begin(), tested_.end(), plan.tested);
    for (const auto& owner : owners_)
        plan.owners[plan.count++] = {owner_cost(owner), owner.rows, single_sample(owner)};
    return plan;
}
bool MtpMinPWindowController::worth_drafting(std::span<const float> p,std::uint32_t max_draft_steps) const {
    const auto plan = draft_schedule(max_draft_steps);
    if (plan.kind != spec::MtpDraftSchedule::Kind::off && p.size() <= plan.max_depth)
        return plan.keep(static_cast<std::uint32_t>(p.size()), p.data(), nullptr);
    if(timing_independent_ || min_probability_<=0.0F || p.empty()) return true;
    const auto usable=p.size()+1U;
    double best=known(serial_,serial_prior_)?1.0/cost(serial_,serial_prior_):0.0;
    const Owner* next=nullptr;
    for(const auto& o:owners_) {
        if(o.rows<=usable) {if(const auto ms=owner_cost(o);ms>0.0) best=std::max(best,expected_tokens(o.rows,p)/ms);}
        else if(!next) next=&o;
    }
    if(!next) return false;
    const auto next_cost=owner_cost(*next);
    if(next_cost<=0.0 || single_sample(*next)) return true;
    std::vector<float> assumed(p.begin(),p.end());assumed.resize(next->rows-1U,p.back());
    return expected_tokens(next->rows,assumed)/next_cost>best;
}
bool MtpMinPWindowController::implausible(const Owner& o) const {
    if(!o.cost.samples() || o.cost.provisional()) return true;
    return std::any_of(owners_.begin(),owners_.end(),[&](const Owner& m){
        return m.rows>o.rows && m.cost.samples() && !m.cost.provisional() && m.cost.value()<o.cost.value();});
}
double MtpMinPWindowController::external_cost(std::size_t owner) const noexcept {
    const auto& o=owners_[owner];
    if(external_clean(o)) return o.cost.value();
    // The clean owners around it, nearest first (owners_ ascends by rows).
    const Owner *below=nullptr,*below2=nullptr,*above=nullptr,*above2=nullptr;
    for(const auto& m:owners_) {
        if(&m==&o || !external_clean(m)) continue;
        if(m.rows<o.rows) {below2=below;below=&m;}
        else if(!above) above=&m;
        else if(!above2) above2=&m;
    }
    const auto line=[&](const Owner& a,const Owner& b) { // a.rows < b.rows; a wider window never costs less
        const auto slope=std::max(0.0,(b.cost.value()-a.cost.value())/static_cast<double>(b.rows-a.rows));
        return a.cost.value()+slope*(static_cast<double>(o.rows)-static_cast<double>(a.rows));
    };
    const auto shape=[&](const Owner& m) {
        return m.cost.value()*(1.0+external_row_share*(static_cast<double>(o.rows)-1.0))/
            (1.0+external_row_share*(static_cast<double>(m.rows)-1.0));
    };
    double inferred=0.0;
    if(below && above) inferred=line(*below,*above);
    else if(below && below2) inferred=line(*below2,*below);
    // Below every clean owner the line may not undercut half of the row-share shape (a steep pair of samples).
    else if(above && above2) inferred=std::max(line(*above,*above2),0.5*shape(*above));
    else if(below) inferred=shape(*below);
    else if(above) inferred=shape(*above);
    // Its one sample (seeded costs) may carry the window's first touch: it only ever lowers the inference.
    if(o.cost.samples()) return inferred>0.0?std::min(o.cost.value(),inferred):o.cost.value();
    return inferred;
}
std::size_t MtpMinPWindowController::choose_external(std::span<const float> p,std::size_t cap,
    std::span<const std::uint8_t> fits) const {
    std::size_t widest=serial;
    for(std::size_t o=cap+1U;o-->0;) if(fits[o]) {widest=o;break;}
    if(widest==serial) return serial;
    // Warm-up: the source's acceptance is its prior and the later rows are unmeasured until a wide window ran.
    if(external_cycles_<=external_warm_cycles) return widest;
    const bool measured=std::any_of(owners_.begin(),owners_.end(),[this](const Owner& o){return external_clean(o);});
    std::size_t best=widest;double best_rate=-1.0;
    for(std::size_t o=0;o<=cap;++o) {
        if(!fits[o]) continue;
        // No clean sample anywhere: the row share ranks the owners (a common scale cancels in the comparison).
        const auto ms=measured?external_cost(o):1.0+external_row_share*(static_cast<double>(owners_[o].rows)-1.0);
        if(!(ms>0.0)) continue;
        // Ties keep the wider window: the same rate with more tokens per cycle.
        const auto rate=expected_tokens(owners_[o].rows,p)/ms;
        if(rate>=best_rate) {best=o;best_rate=rate;}
    }
    return best;
}
std::size_t MtpMinPWindowController::choose(std::span<const float> p,std::size_t candidates,std::span<const std::uint8_t> fits,double paid_draft_ms) {
    if(fits.size()!=owners_.size()) throw std::invalid_argument("MTP window controller fits mask differs from its owners");
    const auto n=owners_.size();
    const auto largest=[&]()->std::size_t{for(std::size_t o=n;o-->0;) if(fits[o]) return o;return serial;};
    if(min_probability_<=0.0F || p.size()!=candidates) return largest();
    const auto step_min_p = [&](std::uint32_t k) noexcept {
        return k == 0U ? depth1_min_probability_ : min_probability_;
    };
    if(timing_independent_) {
        // The smallest owner covering the confident drafts, else the largest that fits.
        std::uint32_t want=1;
        while(want-1U<p.size() && p[want-1U]>=step_min_p(want-1U)) ++want;
        if(want==1U) return serial;
        for(std::size_t o=0;o<n;++o) if(owners_[o].rows>=want && fits[o]) return o;
        return largest();
    }
    ++choices_;
    const auto use=[&](std::size_t o){if(o!=serial) owners_[o].last_used=choices_;return o;};
    const bool external_block = external_first_ == 0U && !external_.empty();
    const bool adaptive_block = external_block && external_pass_ && external_adaptive_;
    if(!adaptive_block && !seed_short_prompt_costs_ && model_==MtpWindowCostEstimate::Model::robust && reprobe_cycles_) {
        for(std::size_t o=n;o-->0;) {
            auto& owner=owners_[o];
            if(fits[o] && (!price_draft_ || candidates+1U>=owner.rows) && choices_-owner.last_used>owner.interval && implausible(owner)) {
                owner.interval*=2U;++owner.probes;return use(o);
            }
        }
    }
    std::uint32_t want=1;
    if(external_block) {
        want = static_cast<std::uint32_t>(candidates + 1U);
    } else {
        while(want-1U<p.size() && p[want-1U]>=step_min_p(want-1U)) ++want;
    }
    std::size_t cap=n-1U;
    for(std::size_t o=0;o<n;++o) if(owners_[o].rows>=want){cap=o;break;}
    const bool serial_only=want==1U;
    const auto paid=price_draft_ &&
        (!seed_short_prompt_costs_ || owners_.front().cost.samples() || serial_.samples())?paid_draft_ms:0.0;
    // Unmeasured options (without a prior) are tried once before the cost model ranks them.
    // So is an owner whose robust estimate is one timed sample: one slow first sample must not rank it out.
    // An external block proposer (already drafted in one pass) probes each unmeasured fitting width once
    // so the synthetic +25%/row short-prompt prior cannot lock it onto the narrowest owner forever.
    if(adaptive_block) {
        // One pass already drafted every row: the owners it can fill are ranked by tokens per ms at clean costs.
        ++external_cycles_;
        if(const auto chosen=choose_external(p,cap,fits);chosen!=serial) return use(chosen);
        return use(largest());
    }
    if(external_block) {
        for(std::size_t o=cap+1U; o-->0;)
            if(fits[o] && (!owners_[o].cost.samples() || single_sample(owners_[o]))) return use(o);
    }
    if(fits[cap] && (owner_cost(owners_[cap])<=0.0 || single_sample(owners_[cap]))) return use(cap);
    if(serial_only && !known(serial_,serial_prior_)) return serial;
    std::size_t best=serial;double best_rate=0.0;
    for(std::size_t o=0;o<n;++o) {
        const auto& owner=owners_[o];
        const auto ms=owner_cost(owner);
        if(owner.rows>owners_[cap].rows || !fits[o] || ms<=0.0) continue;
        const auto rate=expected_tokens(owner.rows,p)/(ms+paid);
        if(best==serial || rate>best_rate){best=o;best_rate=rate;}
    }
    if(price_draft_ && known(serial_,serial_prior_)) {
        const auto tokens=expected_tokens(static_cast<std::uint32_t>(candidates+1U),p);
        if(tokens/(cost(serial_,serial_prior_)*tokens+paid)>best_rate) return serial;
    } else if(serial_only && (best==serial || 1.0/cost(serial_,serial_prior_)>best_rate)) return serial;
    return use(best!=serial?best:largest());
}
void MtpMinPWindowController::observe(std::size_t owner,std::size_t emitted,double ms,
    std::uint32_t draft_steps,double draft_ms) {
    if(price_draft_) {
        if(draft_steps && draft_ms>0.0 && std::isfinite(draft_ms)) draft_step_.add(draft_ms/draft_steps);
        ms-=draft_ms;
        if(!std::isfinite(ms) || ms<=0.0) return;
    }
    if(++prior_age_>=prior_cycles) { // bootstrap only: every prior still in use expires
        serial_prior_=0.0;
        for(auto& o:owners_) o.prior=0.0;
    }
    if(!emitted) return;
    if(owner==serial) {serial_.add(ms/static_cast<double>(emitted));return;}
    auto& o=owners_.at(owner);
    if(o.warmed || seed_short_prompt_costs_) o.cost.add(ms);
    o.warmed=true;
}
std::vector<MtpMinPWindowController::OwnerStats> MtpMinPWindowController::owner_stats() const {
    std::vector<OwnerStats> out{{1U,serial_.samples(),cost(serial_,serial_prior_),0U}};
    for(const auto& o:owners_) out.push_back({o.rows,o.cost.samples(),owner_cost(o),o.probes});
    return out;
}
} // namespace strix

namespace strix {
namespace {
std::array<std::uint32_t,3> batch_key(std::span<const std::uint32_t> rows) {
    std::array<std::uint32_t,3> key{};
    for(auto r:rows) ++key[r==8U?2U:r==4U?1U:0U];
    return key;
}
}
MtpBatchWindowController::Rule MtpBatchWindowController::rule_from_env(bool baseline) {
    const char* v=::strix::levers::raw("STRIX_MTP_JOINT_PLAN");
    if(!v && !baseline && mtp_serve_row_budget_enabled()) return parse_rule("budget");
    return v?parse_rule(v):parse_rule(baseline?"production":"calibrated-c3");
}
std::uint32_t mtp_serve_row_budget_max_lanes() noexcept {
    static const std::uint32_t lanes=[]{
        try {return envcfg::number<std::uint32_t>("STRIX_SERVE_ROW_BUDGET_MAX_LANES",6U,0U,8U);} catch(...) {return 6U;}}();
    return lanes;
}
std::uint32_t mtp_serve_joint_group_lanes(std::uint64_t cycle) noexcept {
    // 0 = "ab" (alternate by cycle), else the lane count.
    static const std::uint32_t lanes=[]()->std::uint32_t{
        try {
            const char* raw=envcfg::text("STRIX_SERVE_JOINT_GROUP_LANES");
            if(raw && std::string_view(raw)=="ab") return 0U;
            // Default kMtpJointGroupLanesMax (64): above the lane bound one group (one weight read, one verify pass)
            // takes every request of the round up to 64. Same token ids as 8 per request; 9 lanes 171.8 against
            // 211.8 ms per cycle (joint16 receipt, 16-nov). Rounds of up to 16 requests group exactly as with the
            // former default 16. The earlier 9-lane stall was the wide launchers' session tables. 8 = old form.
            return envcfg::number<std::uint32_t>("STRIX_SERVE_JOINT_GROUP_LANES",kMtpJointGroupLanesMax,8U,kMtpJointGroupLanesMax);
        } catch(...) {return kMtpJointGroupLanesMax;}}();
    return lanes?lanes:(cycle&1U)?8U:kMtpJointGroupLanesMax;
}
const char* mtp_serve_row_measured_choice() noexcept {
    static const char* choice=[]()->const char* {
        const char* v=envcfg::text("STRIX_SERVE_ROW_MEASURED");
        if(!v || !*v || std::string_view(v)=="auto") return "auto";
        if(std::string_view(v)=="0" || std::string_view(v)=="1") return std::string_view(v)=="0"?"0":"1";
        return "list";}();
    return choice;
}
std::uint32_t mtp_serve_row_measured_lane_list(std::string_view text) noexcept {
    // "7,8": the listed lane counts (1..8); anything else in the list = none (the affine fit).
    std::uint32_t mask=0;
    for(std::size_t at=0;at<text.size();) {
        const auto end=std::min(text.find(',',at),text.size());
        const auto item=text.substr(at,end-at);
        if(item.size()!=1U || item[0]<'1' || item[0]>'8') return 0U;
        mask|=1U<<static_cast<std::uint32_t>(item[0]-'0');
        at=end+1U;
    }
    return mask;
}
std::uint32_t mtp_serve_row_measured_lanes() noexcept {
    static const std::uint32_t lanes=[]{
        const std::string_view c=mtp_serve_row_measured_choice();
        if(c=="list") {const char* v=envcfg::text("STRIX_SERVE_ROW_MEASURED");return mtp_serve_row_measured_lane_list(v?v:"");}
        return c=="auto"?kMtpRowMeasuredAutoLanes:c=="1"?0x1FEU:0U;}();
    return lanes;
}
bool mtp_serve_row_budget_enabled() noexcept {
    static const bool on=envcfg::flag("STRIX_SERVE_ROW_BUDGET",true,EnvFlagMatch::exact);
    return on;
}
MtpBatchWindowController::Rule MtpBatchWindowController::parse_rule(std::string_view text) {
    Rule rule;
    if(text.find("pooled")!=std::string_view::npos) rule.pooled=true;
    if(text.find("calibrated")!=std::string_view::npos) rule.calibrated=true;
    if(text.find("calibrated-c3")!=std::string_view::npos) rule.calibrated_min_members=3;
    if(text.find("cap4")!=std::string_view::npos) rule.cap=4;
    if(text.find("cap2")!=std::string_view::npos) rule.cap=2;
    if(text.find("budget")!=std::string_view::npos) rule.budget=true;
    if(rule.budget) rule.measured_lanes=text.find("measured")!=std::string_view::npos?0x1FEU:
        text.find("budget-fit")!=std::string_view::npos?0U:mtp_serve_row_measured_lanes();
    return rule;
}
std::size_t MtpBatchWindowController::calibration_bin(double p) {
    return std::min<std::size_t>(9U,static_cast<std::size_t>(std::max(p,0.0)*10.0));
}
double MtpBatchWindowController::expected(const Request& q,std::uint32_t rows,bool prior) const {
    const auto& h=history_.at(q.slot);
    double e=1.0,s=1.0,base=0.8;
    if(prior && rule_.pooled) {
        double seen=0.0,hits=0.0;
        for(std::size_t d=0;d<h.seen.size();++d) {seen+=h.seen[d];hits+=h.hits[d];}
        base=(hits+4.0*0.8)/(seen+4.0);
    }
    for(std::uint32_t d=0;d+1U<rows;++d) {
        if(!prior && d>=q.probabilities.size()) break;
        const double p=prior?base:std::clamp(static_cast<double>(q.probabilities[d]),0.0,1.0);
        if(!prior && rule_.calibrated && plan_members_>=rule_.calibrated_min_members && !q.external(d)) {
            const auto b=calibration_bin(p);
            const double global=(accepted_[b]+2.0*p)/(tested_[b]+2.0);
            s*=(h.accepted[b]+4.0*global)/(h.tested[b]+4.0);
        } else s*=(h.hits[d]+4.0*p)/(h.seen[d]+4.0);
        e+=s;
    }
    return e;
}
double MtpBatchWindowController::cost(std::span<const std::uint32_t> rows) const {
    const auto key=batch_key(rows);
    const auto found=costs_.find(key);
    if(found!=costs_.end() && found->second.samples()) return found->second.value();
    std::uint32_t total=0;for(auto r:rows) total+=r?r:2U;
    // Byte-shaped prior: shared weights plus incremental union/KV rows. Once a
    // topology is measured, extrapolate from the closest same-concurrency one.
    double estimate=28.0+2.0*total+3.0*static_cast<double>(rows.size());
    std::uint32_t distance=UINT32_MAX;
    for(const auto& [k,v]:costs_) {
        if(!v.samples() || k[0]+k[1]+k[2]!=rows.size()) continue;
        const auto t=2U*k[0]+4U*k[1]+8U*k[2];
        const auto delta=total>t?total-t:t-total;
        if(delta<distance) {distance=delta;estimate=v.value()*(28.0+2.0*total)/(28.0+2.0*t);}
    }
    return estimate;
}
std::vector<std::uint32_t> MtpBatchWindowController::search(std::span<const Request> requests,std::uint32_t budget,bool prior,
    PlanInfo* info) const {
    if(requests.empty() || requests.size()>8U || budget<2U*requests.size())
        throw std::invalid_argument("joint MTP windows require 1..8 requests and two physical rows each");
    for(const auto& q:requests) if(q.limit!=2U && q.limit!=4U && q.limit!=8U)
        throw std::invalid_argument("joint MTP window limit must be an admitted owner");
    std::vector<std::uint32_t> current(requests.size(),0U),best;
    double best_rate=-1.0,best_e=0.0,best_ms=0.0;
    const auto visit=[&](auto&& self,std::size_t at,std::uint32_t used,double e,std::uint32_t drafts)->void {
        if(at==requests.size()) {
            // Small primaries have exactly four or eight rows. A six-row plan
            // would split into two serial chunks and reread every weight.
            if(used<9U && used!=4U && used!=8U) return;
            const auto ms=cost(current)+(prior?(draft_.samples()?draft_.value():1.2)*drafts:0.0);
            const auto rate=e/ms;
            if(rate>best_rate) {best_rate=rate;best=current;best_e=e;best_ms=ms;}
            return;
        }
        const auto& q=requests[at];
        for(const auto r:{0U,2U,4U,8U}) {
            if(!prior && r==0U) continue;
            const auto physical=r?r:2U;
            if(physical>q.limit || used+physical+2U*(requests.size()-at-1U)>budget) continue;
            if(prior && r>rule_.cap) continue;
            current[at]=r;
            self(self,at+1U,used+physical,e+(r?expected(q,r,prior):1.0),drafts+(r?r-1U:0U));
        }
    };
    visit(visit,0U,0U,0.0,0U);
    if(info) *info={best_e,best_ms,false};
    // Three context/budget tails can each fit only R2. They cannot be padded to
    // eight rows: retain their admissible small chunks rather than fail a request.
    if(best.empty()) {
        best.assign(requests.size(),prior?0U:2U);
        if(info) *info=estimate(requests,best,prior);
    }
    return best;
}
MtpBatchWindowController::BudgetCost MtpBatchWindowController::budget_cost() const {
    static const BudgetCost pinned=[]{
        BudgetCost c;const char* v=envcfg::text("STRIX_SERVE_ROW_COST");
        if(v) {char* end=nullptr;const double f=std::strtod(v,&end);
            if(end && *end==',') {char* next=nullptr;const double r=std::strtod(end+1,&next);
                const double l=next && *next==','?std::strtod(next+1,nullptr):0.0;
                if(f>0.0 && r>0.0 && l>=0.0 && std::isfinite(f) && std::isfinite(r) && std::isfinite(l)) {
                    c.fixed_ms=f;c.row_ms=r;c.lane_ms=l;c.fitted=true;}}}
        return c;}();
    if(pinned.fitted) return {pinned.fixed_ms,pinned.row_ms,pinned.lane_ms,false};
    // Least squares of the measured topologies' cycle ms on (1, physical rows, lanes).
    double a[3][4]{};
    for(const auto& [k,v]:costs_) {
        if(!v.samples()) continue;
        const double x[3]{1.0,2.0*k[0]+4.0*k[1]+8.0*k[2],static_cast<double>(k[0]+k[1]+k[2])},y=v.value();
        for(int i=0;i<3;++i) {for(int j=0;j<3;++j) a[i][j]+=x[i]*x[j];a[i][3]+=x[i]*y;}
    }
    // Gaussian elimination with partial pivoting; a pivot that vanishes relative to its column's scale
    // means rows and lanes did not move independently, and the priors stay.
    for(int i=0;i<3;++i) {
        int pivot=i;
        for(int r=i+1;r<3;++r) if(std::abs(a[r][i])>std::abs(a[pivot][i])) pivot=r;
        const double scale=std::max({std::abs(a[0][i]),std::abs(a[1][i]),std::abs(a[2][i]),1.0});
        if(!(std::abs(a[pivot][i])>1e-9*scale)) return {};
        for(int j=0;j<4;++j) std::swap(a[i][j],a[pivot][j]);
        for(int r=0;r<3;++r) if(r!=i) {
            const double f=a[r][i]/a[i][i];
            for(int j=i;j<4;++j) a[r][j]-=f*a[i][j];
        }
    }
    const double fixed=a[0][3]/a[0][0],row=a[1][3]/a[1][1],lane=a[2][3]/a[2][2];
    if(!(row>0.0) || !(fixed>0.0) || !(lane>=0.0) || !std::isfinite(row) || !std::isfinite(fixed) || !std::isfinite(lane)) return {};
    return {fixed,row,lane,true};
}
std::vector<std::uint32_t> MtpBatchWindowController::budget_rows(std::span<const Request> q,std::uint32_t budget,bool prior,
    PlanInfo* info) const {
    // Above the lane bound the plan is fixed (no search), so a group may hold up to kMtpJointGroupLanesMax requests.
    const std::size_t most=q.size()>mtp_serve_row_budget_max_lanes()?kMtpJointGroupLanesMax:8U;
    if(q.empty() || q.size()>most || budget<2U*q.size())
        throw std::invalid_argument("joint MTP windows require 1..8 requests (64 above the lane bound) and two physical rows each");
    for(const auto& r:q) if(r.limit!=2U && r.limit!=4U && r.limit!=8U)
        throw std::invalid_argument("joint MTP window limit must be an admitted owner");
    if(measured_plans(q.size())) {
        auto measured=measured_rows(q,budget,prior,info);
        if(!measured.empty()) return measured;
    }
    // Regime selection: above the lane bound the measured cycle is faster with the fixed table's two rows per
    // request (the cost of a deeper row exceeds its yield there), so the budget plans only up to the bound.
    if(q.size()>mtp_serve_row_budget_max_lanes()) {
        std::vector<std::uint32_t> fixed(q.size(),2U);
        if(info) *info=estimate(q,fixed,prior);
        return fixed;
    }
    // accept[0] is the committed target row; row d + 2 is useful when draft d is accepted. Before drafting the
    // draft's chance is the 0.8 prior, afterwards its own probability, both blended with the slot's history
    // (the production rule's blend).
    std::vector<std::array<float,8>> accept(q.size());
    std::vector<serve::LaneDemand> lanes(q.size());
    for(std::size_t k=0;k<q.size();++k) {
        const auto& h=history_.at(q[k].slot);
        const std::uint32_t row_limit=prior?std::min(q[k].limit,std::max(rule_.cap,2U)):q[k].limit;
        accept[k][0]=1.0F;
        for(std::size_t d=0;d<7U;++d) {
            const double p=prior?0.8:d<q[k].probabilities.size()?std::clamp(static_cast<double>(q[k].probabilities[d]),0.0,1.0):0.0;
            accept[k][d+1U]=static_cast<float>((h.hits[d]+4.0*p)/(h.seen[d]+4.0));
        }
        lanes[k]={q[k].slot,row_limit,2U,row_limit,std::span<const float>(accept[k]),0.0};
    }
    const auto model=budget_cost();
    const double draft_ms=prior?(draft_.samples()?draft_.value():1.2):0.0;
    const serve::CycleCost cost{model.fixed_ms,model.row_ms,model.lane_ms,draft_ms};
    const serve::RowLimits limits{budget,{},static_cast<std::uint32_t>(q.size()),0.0};
    const auto plan=serve::plan_rows(lanes,cost,limits);
    // Owners hold 2, 4 or 8 rows: each lane keeps the largest owner inside its planned rows.
    std::vector<std::uint32_t> out(q.size(),2U);
    std::uint32_t used=0;
    for(std::size_t k=0;k<q.size();++k) {
        const auto r=k<plan.rows.size()?plan.rows[k]:2U;
        out[k]=r>=8U?8U:r>=4U?4U:2U;
        used+=out[k];
    }
    // Small primaries have exactly four or eight rows (see search): pad the most promising two-row lane, or
    // keep the two-row chunks when no lane can take four.
    if(used<9U && used!=4U && used!=8U) {
        std::size_t best=q.size();
        for(std::size_t k=0;k<q.size();++k) if(out[k]==2U && q[k].limit>=4U && (!prior || rule_.cap>=4U) && used+2U<=budget &&
            (best==q.size() || accept[k][1]>accept[best][1])) best=k;
        if(best!=q.size() && (used+2U==4U || used+2U==8U)) {out[best]=4U;used+=2U;}
        else {std::fill(out.begin(),out.end(),2U);used=2U*static_cast<std::uint32_t>(q.size());}
    }
    // Rows the owner sizes left unused: a lane moves to its next owner (2 -> 4 -> 8) while the budget holds it
    // and the added rows yield more tokens per millisecond than the cycle does; most promising lane first.
    const auto value=[&](std::size_t k,std::uint32_t from,std::uint32_t to) {
        double chance=1.0,tokens=0.0;
        for(std::uint32_t r=0;r<to;++r) {chance*=static_cast<double>(accept[k][r]);if(r>=from) tokens+=chance;}
        return tokens;
    };
    double tokens=0.0;
    for(std::size_t k=0;k<q.size();++k) tokens+=value(k,0U,out[k]);
    while(used>=8U) {
        const double ms=model.fixed_ms+model.row_ms*used+model.lane_ms*static_cast<double>(q.size())+draft_ms*(used-static_cast<double>(q.size()));
        std::size_t best=q.size();double best_gain=0.0;
        for(std::size_t k=0;k<q.size();++k) {
            const auto next=out[k]*2U;
            if(next>lanes[k].max_rows || used+out[k]>budget) continue;
            const double gain=value(k,out[k],next)/((model.row_ms+draft_ms)*out[k]);
            if(gain>tokens/ms && gain>best_gain) {best=k;best_gain=gain;}
        }
        if(best==q.size()) break;
        tokens+=value(best,out[best],out[best]*2U);used+=out[best];out[best]*=2U;
    }
    if(prior) {
        // Two physical rows are the minimum either way; the one draft that fills the second row is bought only
        // when its chance beats its cost at the plan's rate.
        const double rate=plan.expected_ms>0.0?plan.expected_tokens/plan.expected_ms:0.0;
        for(std::size_t k=0;k<q.size();++k) if(out[k]==2U && static_cast<double>(accept[k][1])<=draft_ms*rate) out[k]=0U;
    }
    if(info) *info=estimate(q,out,prior);
    return out;
}
std::vector<std::uint32_t> MtpBatchWindowController::measured_rows(std::span<const Request> q,std::uint32_t budget,bool prior,
    PlanInfo* info) const {
    // Exact maximum of expected tokens / (measured topology ms + predictor ms) over every owner assignment. A lane
    // takes 0 (no draft, two physical rows), 2, 4 or 8 rows; the cycle cost depends only on the counts (#R4, #R8,
    // drafting R2s), so a DP over lanes keeps each count triple's best tokens (9^3 states, ~23K steps at eight
    // lanes, against 4^8 leaves for a plain enumeration) and the triples are then ranked by tokens per ms. Only a
    // topology with >= 3 cycle samples prices: no slope is extrapolated across a dispatch or padding boundary.
    const std::size_t n=q.size();
    if(n==0U || n>8U) return {};
    constexpr std::size_t D=9U,S=D*D*D;
    constexpr std::uint32_t kRows[4]{0U,2U,4U,8U};
    constexpr std::size_t kStep[4]{0U,1U,D*D,D}; // state index (a4*D+a8)*D+a2: what each choice adds
    std::vector<double> best((n+1U)*S,-1.0);
    std::vector<std::uint8_t> pick((n+1U)*S,0U);
    best[0]=0.0;
    for(std::size_t k=0;k<n;++k) {
        double gain[4];
        for(std::size_t c=0;c<4U;++c) {
            const auto r=kRows[c];
            const bool ok=(prior || r!=0U) && std::max(r,2U)<=q[k].limit && !(prior && r>rule_.cap);
            gain[c]=ok?(r?expected(q[k],r,prior):1.0):-1.0;
        }
        for(std::size_t s=0;s<S;++s) {
            const double v=best[k*S+s];
            if(v<0.0) continue;
            for(std::size_t c=0;c<4U;++c) {
                if(gain[c]<0.0) continue;
                const auto t=(k+1U)*S+s+kStep[c];
                if(v+gain[c]>best[t]) {best[t]=v+gain[c];pick[t]=static_cast<std::uint8_t>(c);}
            }
        }
    }
    const double draft=prior?(draft_.samples()?draft_.value():1.2):0.0;
    double best_rate=-1.0,best_e=0.0,best_ms=0.0;
    std::size_t chosen=S;
    for(std::size_t s=0;s<S;++s) {
        const double e=best[n*S+s];
        if(e<0.0) continue;
        const std::uint32_t a4=static_cast<std::uint32_t>(s/(D*D)),a8=static_cast<std::uint32_t>((s/D)%D),a2=static_cast<std::uint32_t>(s%D);
        const std::uint32_t r2=static_cast<std::uint32_t>(n)-a4-a8,used=2U*r2+4U*a4+8U*a8;
        // Small primaries have exactly four or eight rows (see search).
        if(used>budget || (used<9U && used!=4U && used!=8U)) continue;
        const auto found=costs_.find({r2,a4,a8});
        if(found==costs_.end() || found->second.provisional()) continue;
        const double ms=found->second.value()+draft*static_cast<double>(a2+3U*a4+7U*a8);
        if(!(ms>0.0)) continue;
        // After drafting, the topology's tokens are scaled by what it delivered against the model (shrunk to 1 with
        // eight tokens each way): a model that over-promises deep owners stops buying them on its word alone.
        double yield=e;
        if(!prior) if(const auto y=yields_.find({r2,a4,a8});y!=yields_.end()) yield*=(y->second[1]+8.0)/(y->second[0]+8.0);
        if(yield/ms>best_rate) {best_rate=yield/ms;best_e=yield;best_ms=ms;chosen=s;}
    }
    if(chosen==S) return {};
    std::vector<std::uint32_t> out(n,2U);
    for(std::size_t k=n,s=chosen;k>0U;--k) {
        const auto c=pick[k*S+s];
        out[k-1U]=kRows[c];
        s-=kStep[c];
    }
    if(info) *info={best_e,best_ms,false};
    return out;
}
MtpBatchWindowController::PlanInfo MtpBatchWindowController::estimate(std::span<const Request> q,
    std::span<const std::uint32_t> rows,bool prior) const {
    double e=0.0;std::uint32_t drafts=0;
    for(std::size_t k=0;k<q.size();++k) {e+=rows[k]?expected(q[k],rows[k],prior):1.0;drafts+=rows[k]?rows[k]-1U:0U;}
    return {e,cost(rows)+(prior?(draft_.samples()?draft_.value():1.2)*drafts:0.0),false};
}
std::vector<std::uint32_t> MtpBatchWindowController::plan(std::span<const Request> q,std::uint32_t budget) {
    plan_members_=q.size();
    auto out=rule_.budget?budget_rows(q,budget,true,&last_):search(q,budget,true,&last_);
    probe_.clear();
    if(rule_.budget && q.size()>mtp_serve_row_budget_max_lanes() && !measured_plans(q.size())) return out;
    auto& plans=plans_.at(q.size());
    // Bounded exploration samples deeper windows even after a low-acceptance
    // region. It does not borrow another request's acceptance history.
    if(++plans<=9U || plans%32U==1U) {
        const auto depth=plans<=9U?(2U<<((plans-1U)%3U)):plans%96U<33U?8U:plans%96U<65U?4U:2U;
        std::uint32_t used=2U*static_cast<std::uint32_t>(q.size());
        std::fill(out.begin(),out.end(),2U);
        for(std::size_t n=0;n<q.size();++n) {
            // The measured rule rotates the first deep lane between probe rounds, so a mixed topology is not
            // always the same lanes' (the budget fills lane 0 first, as before).
            const auto k=measured_plans(q.size())?(n+(plans-1U)/3U)%q.size():n;
            auto r=std::min(depth,rule_.cap);while(r>q[k].limit || used+r-2U>budget) r/=2U;
            if(r>=2U) {out[k]=r;used+=r-2U;}
        }
        // Avoid a six-row chunk even during exploration (e.g. a context tail).
        if(used==6U) {
            bool padded=false;
            for(std::size_t k=0;k<q.size();++k) if(out[k]==2U && q[k].limit>=4U && rule_.cap>=4U && budget>=8U) {
                out[k]=4U;padded=true;break;
            }
            if(!padded) std::fill(out.begin(),out.end(),2U);
        }
        probe_=out;
        last_=estimate(q,out,true);
        last_.probe=true;
    }
    return out;
}
std::vector<std::uint32_t> MtpBatchWindowController::choose(std::span<const Request> q,std::uint32_t budget) const {
    if(!probe_.empty()) return probe_;
    return rule_.budget?budget_rows(q,budget,false):search(q,budget,false);
}
void MtpBatchWindowController::observe(std::span<const Request> q,std::span<const std::uint32_t> rows,
    std::span<const std::uint32_t> accepted,double draft_ms,double target_ms,std::uint32_t steps) {
    if(q.size()!=rows.size() || rows.size()!=accepted.size() || !(target_ms>0.0) || draft_ms<0.0)
        throw std::invalid_argument("joint MTP observation geometry or timing differs");
    costs_[batch_key(rows)].add(target_ms);
    {
        // Measured rule's yield calibration: the model's tokens for the executed rows (before this cycle updates the
        // histories) against the tokens they delivered (accepted drafts inside the rows + the committed row). q holds
        // the complete candidates choose() priced (context rows from external_first on included), so the expectation
        // and the delivered count describe the same rows. Aged like the topology timing (about the last eight cycles)
        // so a workload change is not outvoted by the whole history.
        auto& y=yields_[batch_key(rows)];
        y[0]*=kMtpYieldKeep;y[1]*=kMtpYieldKeep;
        for(std::size_t k=0;k<q.size();++k) {
            const auto r=std::max(rows[k],2U);
            y[0]+=expected(q[k],r,false);
            y[1]+=1.0+static_cast<double>(std::min(accepted[k],r-1U));
        }
    }
    if(steps && draft_ms>0.0) draft_.add(draft_ms/steps);
    for(std::size_t k=0;k<q.size();++k) {
        auto& h=history_.at(q[k].slot);
        // Predictor histories and bins exclude the context range.
        for(std::size_t d=0;d<q[k].probabilities.size() && d+1U<rows[k] && d<=accepted[k];++d) {
            if(q[k].external(d))continue;
            h.seen[d]+=1.0;if(d<accepted[k]) h.hits[d]+=1.0;
            // Calibration bins (read only by the calibrated rule): every verified predictor draft that was reached.
            const auto b=calibration_bin(std::clamp(static_cast<double>(q[k].probabilities[d]),0.0,1.0));
            h.tested[b]+=1.0;tested_[b]+=1.0;
            if(d<accepted[k]) {h.accepted[b]+=1.0;accepted_[b]+=1.0;}
        }
    }
}
} // namespace strix
