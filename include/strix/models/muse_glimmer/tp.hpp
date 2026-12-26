#pragma once

#include "strix/dist/transport.hpp"
#include "strix/pair/lockstep.hpp"
#include <algorithm>
#include <array>
#include <span>

namespace strix::models::muse_glimmer {

enum class Projection { query, key, value, attention_gate, output, up, gate, down };

struct Slice {
    unsigned row, rows, column, columns;
    bool reduce;
};

// Contiguous row ranges for column-parallel projections. Both row-parallel
// reductions cut K at a complete fractional_q4 group boundary.
inline Slice partition(Projection role, unsigned rank) {
    if (rank > 1) throw std::invalid_argument("Muse TP2 rank");
    switch (role) {
        case Projection::key:
        case Projection::value: return {rank * 128,128,0,6656,false};
        case Projection::query:
        case Projection::attention_gate: return {rank * 2048,2048,0,6656,false};
        case Projection::gate:
        case Projection::up: return {rank * 9984,9984,0,6656,false};
        case Projection::output: return {0,6656,rank * 2048,2048,true};
        case Projection::down: return {0,6656,rank * 9984,9984,true};
    }
    throw std::invalid_argument("Muse TP2 projection");
}

// Host reference for a single decode row. Send the sequence and partial
// together so checking the peer does not add another round trip.
class RowReduction {
    struct Frame {
        std::uint64_t round, ack, rank;
        std::array<float,6656> values;
    };
    dist::Transport& link_;
    pair::Lockstep sequence_;
    Frame out_{}, in_{};
public:
    RowReduction(dist::Transport& link, unsigned rank) : link_(link), sequence_(rank) {
        if (rank > 1) throw std::invalid_argument("Muse TP2 rank");
    }

    void sum(std::span<float,6656> partial) {
        const auto h = sequence_.header();
        out_.round = h.round;
        out_.ack = h.ack_round;
        out_.rank = h.rank;
        std::copy(partial.begin(),partial.end(),out_.values.begin());
        link_.exchange(std::as_bytes(std::span(&out_,1)), std::as_writable_bytes(std::span(&in_,1)));
        if (in_.rank > 1) throw pair::ProtocolError("invalid rank");
        sequence_.accept({in_.round,in_.ack,static_cast<std::uint32_t>(in_.rank)});
        for (unsigned i = 0; i < partial.size(); ++i)
            partial[i] = h.rank ? in_.values[i] + partial[i] : partial[i] + in_.values[i];
    }
};

} // namespace strix::models::muse_glimmer
