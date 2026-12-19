#include "models/muse_glimmer/reference.hpp"
#include "muse_glimmer_fixture.hpp"
#include "strix/models/muse_glimmer/plan.hpp"
#include "strix/spec/verify/greedy_prefix.hpp"
#include "strix/weight/formats/packed_four.hpp"
#include "strix/models/muse_glimmer/tp.hpp"
#include "strix/weight/formats/fractional_q4.hpp"
#include <array>
#include <bit>
#include <iostream>
#include <set>
#include <stdexcept>
#include <thread>
#ifdef MUSE_MEMORY_PAIR
#include "strix/dist/communicator.hpp"
#else
#include <barrier>
#endif

namespace {
void require(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

#ifndef MUSE_MEMORY_PAIR
// Host-only builds do not link the HIP communicator.
struct Rendezvous {
    std::barrier<> ready{2};
    std::span<const std::byte> data[2];
};
class Endpoint final : public strix::dist::Transport {
    Rendezvous& shared_;
    unsigned id_;
public:
    Endpoint(Rendezvous& shared, unsigned id) : shared_(shared), id_(id) {}
    void send(std::span<const std::byte>) override { throw std::logic_error("send"); }
    void receive(std::span<std::byte>) override { throw std::logic_error("receive"); }
    std::string name() const override { return "test pair"; }
    void exchange(std::span<const std::byte> out, std::span<std::byte> in) override {
        shared_.data[id_] = out;
        shared_.ready.arrive_and_wait();
        const auto peer = shared_.data[1-id_];
        require(peer.size() == in.size(),"frame size");
        std::copy(peer.begin(),peer.end(),in.begin());
        shared_.ready.arrive_and_wait();
    }
};
#endif

void loopback() {
#ifdef MUSE_MEMORY_PAIR
    auto links = strix::dist::memory_pair();
#else
    Rendezvous rendezvous;
    auto links = std::make_pair(std::make_unique<Endpoint>(rendezvous,0),std::make_unique<Endpoint>(rendezvous,1));
#endif
    auto rank = [](strix::dist::Transport& link, unsigned id) {
        strix::models::muse_glimmer::RowReduction reduction(link,id);
        std::array<float,6656> local{};
        for (unsigned step = 0; step < 104; ++step) {
            for (unsigned i = 0; i < local.size(); ++i)
                local[i] = static_cast<float>((id + 1) * (step + i));
            reduction.sum(local);
            for (unsigned i = 0; i < local.size(); ++i)
                require(local[i] == static_cast<float>(3 * (step + i)), "pair reduction");
        }
    };
    std::jthread worker(rank, std::ref(*links.second), 1U);
    rank(*links.first, 0U);
}
} // namespace

int main(int argc, char** argv) try {
    using namespace strix;
    using namespace models::muse_glimmer;
    {
        WindowPrices prices{};
        prices.fill(130.);
        prices[1]=100.;
        DraftBudget noise, productive;
        require(!noise.retire(prices,6,1) && noise.retire(prices,6,1),"empty draft guard");
        require(!productive.retire(prices,6,5),"initial savings");
        for (unsigned i=0;i<5;++i)
            require(!productive.retire(prices,6,1),"lost draft savings");
        prices[6]=600.;
        require(productive.retire(prices,6,1),"unprofitable drafting");
    }
    {
        muse_fixture::Fixture fixture;
        auto& checkpoint = fixture.checkpoint;
        require(!checkpoint.open().find("vision"),"vision exclusion");
        auto rejected = [&] {
            try { (void)checkpoint.open(); }
            catch (const std::runtime_error&) { return true; }
            return false;
        };
        checkpoint.specs.front().wire_dtype = "I8";
        require(rejected(),"wrong packed dtype");
        checkpoint.specs.front().wire_dtype = "U8";
        checkpoint.specs.front().extents = {128,2};
        require(rejected(),"wrong packed shape");
        checkpoint.specs.front().extents = {8,32};
        std::filesystem::resize_file(fixture.dir/"a.safetensors",32);
        require(rejected(),"truncated shard");
    }
    for (auto role : {Projection::query,Projection::key,Projection::value,Projection::attention_gate,
                      Projection::output,Projection::gate,Projection::up,Projection::down}) {
        const auto a = partition(role,0);
        const auto b = partition(role,1);
        require(a.columns % 256 == 0 && b.column % 256 == 0,"TP group boundary");
        require(a.reduce ? b.column == a.columns : b.row == a.rows,"TP ranges");
    }
    constexpr float magnitudes[]{0,.5F,1,1.5F,2,3,4,6};
    for (unsigned byte = 0; byte < 256; ++byte) {
        for (unsigned j = 0; j < 2; ++j) {
            const unsigned q = j ? byte / 16 : byte % 16;
            require(weight::nibble(byte,j) == q,"packing");
            const auto v = weight::nvfp4_weight(q,0x40,0.25F);
            const float ref = (q >= 8 ? -0.5F : 0.5F) * magnitudes[q % 8];
            require(std::bit_cast<unsigned>(v) == std::bit_cast<unsigned>(ref),"fp4");
            require(weight::fractional_q4(q,-7.25F,.125F) ==
                    (static_cast<float>(q) - 7.25F) / 8,"q4");
        }
    }
    require(weight::fractional_q4(1,.00390625F,1) == 1,"bf16 tie");
    {
        PackedSelector selector;
        for (unsigned i=0;i<selector.ids.size();++i) selector.ids[i]=255-i;
        for (unsigned i=0;i<16;++i) selector.edges[256+i*16+i]=100.F;
        std::array<spec::DraftFeatures,2> features{};
        selector.forecast(features,{});
        require(features[0].confidence==0.0625 && features[1].confidence>0.99,"selector forecasts");
        const auto rng=spec::ExactCounter({41,1,0});
        const auto chain=selector.propose(12,2,TokenSamplingPolicy{1.F},rng);
        require(chain.q.size()==2 && chain.q[0].support().size()==16 &&
                chain.q[0].mass(255)==spec::ExactDistribution::denominator/16 &&
                chain.tokens[1]+16==chain.tokens[0] &&
                chain.q[1].mass(chain.tokens[1])==spec::ExactDistribution::denominator,
                "sampled predecessor must choose its own conditional row");
        const auto greedy=selector.propose(12,2,{},rng);
        require(greedy.tokens==std::vector<unsigned>{255,239},"greedy selector path");
        std::array<float,37> flat{};
        const auto law=head_law(flat,{},TokenSamplingPolicy{1.F});
        require(law.support().size()==37,"full target support");
        bool fallback=false;
        for (unsigned i=0;i<256;++i) {
            const auto full=select_bonus(law,rng.key,i,false);
            require(full==select_bonus(law,rng.key,i,true),"deferred bonus identity");
            fallback|=full>=16;
        }
        require(fallback,"exercise bonus beyond first sixteen ids");
    }
    std::array<std::uint32_t,15> draft{};
    std::array<std::uint32_t,16> target{};
    require(spec::greedy_verified_rows(draft,target,16) == 16,"bonus");
    target[7] = 4;
    require(spec::greedy_verified_rows(draft,target,16) == 8,"correction");
    const auto tools = serve::parse_json(R"([{"function":{"name":"f","parameters":{"properties":{"n":{"type":"integer"}}}}}])");
    const auto turn = parse_turn(" to=self<|message|>private<|eom|><|start|>assistant to=user<|message|>ok<|eot|>",tools);
    require(turn.content == "ok" && turn.reasoning == "private" && turn.reasoning_complete,"channels");
    const std::string call = " to=f<|message|><atem:function_calls>\n<atem:invoke name=\"f\">\n"
                             "<atem:parameter name=\"n\">2</atem:parameter>\n</atem:invoke>\n</atem:function_calls>";
    require(parse_turn(call,tools).unfinished_call && parse_turn(call,tools).tool_calls.size() == 0,"open call");
    require(parse_turn(call+"<|eot|>",tools).tool_calls.dump() == R"([{"name":"f","arguments":{"n":2}}])","typed call");
    // A verification block crossing slot 2047 must restore evicted rows,
    // including both sides of the wrap, for every possible acceptance count.
    for (unsigned window : {2048U,0U}) for (unsigned kept=1; kept<=16; ++kept) {
        ReferenceCache cache;
        cache.width = 1;
        constexpr unsigned start = 2043;
        cache.prepare(window,start,1);
        for (unsigned i=0; i<start; ++i) {
            cache.keys[i] = static_cast<float>(i+1);
            cache.values[i] = -cache.keys[i];
        }
        auto expected = cache;
        cache.prepare(window,start+16,16);
        expected.prepare(window,start+kept,kept);
        for (unsigned i=0; i<16; ++i) {
            unsigned slot = window ? (start+i)%window : start+i;
            cache.keys[slot] = static_cast<float>(3000+i);
            cache.values[slot] = -cache.keys[slot];
            if (i<kept) {
                expected.keys[slot] = cache.keys[slot];
                expected.values[slot] = cache.values[slot];
            }
        }
        cache.rollback(window,start,kept,16);
        require(cache.keys==expected.keys && cache.values==expected.values,"speculative KV rollback");
    }
    for (const Layer layer : {Layer{2048,500000},Layer{0,0}}) {
        std::vector<float> q(4096), k(256), v(256), gate(4096), output(4096);
        std::vector<float> keys(2049 * 256), values(keys.size());
        q[0] = 1;
        values[0] = 4098;
        v[128] = 4096;
        auto original = q;
        layer.reference_row(2048,q,k,v,gate,keys,values,output);
        for (unsigned rank=0; rank<2; ++rank) {
            std::vector<float> local_keys(2049*128), local_values(local_keys.size()), part(2048);
            if (!rank) local_values[0] = 4098;
            layer.reference_row(2048,std::span<float>(original).subspan(rank*2048,2048),
                std::span<float>(k).subspan(rank*128,128),std::span<float>(v).subspan(rank*128,128),
                std::span<float>(gate).subspan(rank*2048,2048),local_keys,local_values,part);
            require(std::equal(part.begin(),part.end(),output.begin()+rank*2048),"TP2 GQA");
        }
        require(output[0] == (layer.window ? 0.F : 1.F),"ring eviction");
        require(output[2048] == (layer.window ? 1.F : 2048.F/2049.F),"GQA second group");
        require(layer.window ? q[64] != 0 : (q[64] == 0 && q[0] == 1),"split-half rotation");
    }
    require(gated(4,0) == 2,"gate");
    loopback();
    std::array<float,32> group{};
    auto kv = weight::FractionalKV::encode(group);
    require(kv.scale == 1 && kv.decode(31) == 0,"zero group");
    group.fill(-3.75F);
    kv = weight::FractionalKV::encode(group);
    require(kv.decode(0) == -3.75F && kv.decode(31) == -3.75F,"constant group");
    for (unsigned i = 0; i < 32; ++i) group[i] = static_cast<float>(i%16) - 7.25F;
    kv = weight::FractionalKV::encode(group);
    for (unsigned i = 0; i < 32; ++i) require(kv.decode(i) == group[i],"fractional KV");
    const std::array<float,5> input{-127,-1.5F,.5F,2.5F,127};
    std::array<std::int8_t,5> codes{};
    require(weight::dynamic_int8(input,codes) == 1 &&
            codes == std::array<std::int8_t,5>{-127,-2,0,2,127},"A8 ties");
    if (argc == 2) for (bool nv : {false,true}) {
        const auto dir = std::filesystem::path(argv[1]) /
            (nv ? "Muse-Glimmer-1.5-30B-NVFP4" : "Muse-Glimmer-1.5-30B-INT4");
        const auto bpe = tokenizer(dir);
        const std::string prompt = "<|begin_of_text|>Hello 12345<|eot|>";
        const auto ids = bpe->encode(prompt);
        require(ids.front() == 200000 && ids.back() == 200008 && bpe->decode(ids) == prompt,"BPE");
        const auto plan = inspect(dir);
        require(plan.nvfp4 == nv && plan.tensors.size() == (nv ? 1619U : 1463U),"inventory");
        std::set<std::string> files;
        for (const auto& entry : plan.tensors) files.insert(entry.second);
        require(files.size() == (nv ? 4U : 3U),"text shards");
        require(plan.layers[2].first_key(2048) == 1 && plan.layers[3].first_key(2048) == 0 &&
                plan.layers[3].theta == 0,"mask");
        require(std::abs(plan.logit(100) - 20 * std::tanh(5 / std::sqrt(26.0))) < 1e-5,"cap");
        for (const auto& cp : {target_checkpoint(dir,plan),draft_checkpoint(dir.string()+"-assistant",nv)}) {
            require(cp.specs.size() == cp.files.size(),"wire schema size");
            std::uint64_t total = 0;
            unsigned singleton = 0;
            for (const auto& spec : cp.specs) {
                require(cp.files.contains(spec.name),"schema role");
                auto bytes = weight::safetensors_dtype_bytes(spec.wire_dtype);
                for (auto extent : spec.extents) bytes *= extent;
                total += bytes;
                if (spec.wire_dtype=="F32" && spec.extents.size()==1) ++singleton;
            }
            if (cp.directory==dir) {
                require(total==(nv ? 15670316280ULL : 14364686336ULL),"text payload size");
                require(singleton==(nv ? 262U : 0U),"W4A16 global scale rank");
            } else require(singleton==0,"draft global scale rank");
            if (std::ranges::all_of(cp.files,[&](const auto& f) {
                return std::filesystem::is_regular_file(cp.directory/f.second);
            })) (void)cp.open();
        }
        const auto d = assistant(dir.string() + "-assistant",nv);
        require(d.block == 16 && d.softcap == 0,"draft");
        std::cout << dir << " text tensors " << plan.tensors.size() << '\n';
    }
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
