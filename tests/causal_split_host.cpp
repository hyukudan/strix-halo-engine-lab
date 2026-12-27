// Standalone: c++ -std=c++20 -Iinclude tests/causal_split_host.cpp
#include "strix/attn/causal_split.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>

namespace {
struct State {
    float peak=-1e30F, mass=0, sum=0;
    void add(float score, float value) {
        const float next=std::max(peak,score);
        const float old=std::exp(peak-next), weight=std::exp(score-next);
        sum=sum*old+value*weight;
        mass=mass*old+weight;
        peak=next;
    }
};

// One value component, two distinct queries sharing a key and value.
// Compare with separate single-query walks and an independent FP64 oracle.
template<unsigned Heads>
std::array<float,Heads> walk(unsigned first, unsigned pos, unsigned parts, unsigned head) {
    std::array<std::array<State,Heads>,32> partial{};
    unsigned cursor=first;
    for (unsigned z=0; z<parts; ++z) {
        const auto range=strix::attn::causal_range(first,pos,parts,z);
        for (unsigned p=range.first; p<=range.last; ++p) {
            if (p!=cursor++ || p>pos) std::abort();
            const float key=static_cast<float>(p%211)-105.F;
            const float value=static_cast<float>(p%37)/36.F;
            for (unsigned h=0; h<Heads; ++h)
                partial[z][h].add((head+h ? -1.F : 1.F)*key,value);
        }
    }
    if (cursor!=pos+1) std::abort();
    std::array<float,Heads> result{};
    for (unsigned h=0; h<Heads; ++h) {
        float top=-1e30F, mass=0, sum=0;
        for (unsigned z=0; z<parts; ++z) top=std::max(top,partial[z][h].peak);
        for (unsigned z=0; z<parts; ++z) {
            const State& s=partial[z][h];
            const float scale=std::exp(s.peak-top);
            sum+=scale*s.sum;
            mass+=scale*s.mass;
        }
        result[h]=sum/mass;
    }
    return result;
}
}

int main() {
    using strix::attn::causal_parts;
    constexpr unsigned lengths[]={1,113,512,513,2048,2049,4096,8192,8193,19504};
    constexpr unsigned expected[]={4,4,4,8,8,16,16,16,32,32};
    for (unsigned i=0; i<std::size(lengths); ++i) {
        if (causal_parts(lengths[i]-1,0)!=expected[i]) return 1;
        for (unsigned window : {0U,2048U}) for (unsigned r=0; r<16; ++r) {
            const unsigned pos=lengths[i]-1+r;
            const unsigned first=window && pos>=window ? pos+1-window : 0;
            const unsigned parts=causal_parts(pos,window);
            if (window && pos>=2047 && parts!=8) return 2;
            const auto fixed=walk<2>(first,pos,32,0);
            const auto adaptive=walk<2>(first,pos,parts,0);
            for (unsigned h=0; h<2; ++h) {
                if (fixed[h]!=walk<1>(first,pos,32,h)[0]) return 3;
                double sum=0, mass=0;
                for (unsigned p=first; p<=pos; ++p) {
                    const double w=std::exp((h ? -1. : 1.)*(p%211-105.));
                    mass+=w;
                    sum+=w*(p%37)/36.;
                }
                for (float v : {fixed[h],adaptive[h]})
                    if (!(std::abs(v-sum/mass)<1e-5)) return 4;
            }
        }
    }
}
