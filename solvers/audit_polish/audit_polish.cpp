#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <immintrin.h>
#include <iostream>
#include <limits>
#include <random>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <vector>
#include <omp.h>

namespace {
constexpr int first_length = 525;
constexpr int last_length = 635;
constexpr int spin_stride = 696; // Also supports self-tests outside the sweep.
constexpr int infinity = std::numeric_limits<int>::max();
constexpr int pool_width = 4;
constexpr int pair_width = 12;
using Spins = std::vector<int>;
using Random = std::mt19937;

enum class Kind { single, wall, adjacent, pair, symmetric, skew_single, skew_pair, shift, count };
constexpr std::array<const char*, static_cast<int>(Kind::count)> names{
    "1-flip", "wall-slide", "adjacent-swap", "2-flip", "symmetric-2-flip",
    "skew-mirror-flip", "skew-2-variable-flip", "elastic-shift"
};
const char* name(Kind kind) { return names[static_cast<int>(kind)]; }

Spins corr_reference(const Spins& spins) {
    Spins corr(spins.size());
    const int length = static_cast<int>(spins.size());
    for (int lag = 1; lag < length; ++lag) {
        int value = 0;
        for (int i = 0; i + lag < length; ++i) value += spins[i] * spins[i + lag];
        corr[lag] = value;
    }
    return corr;
}

int energy(const Spins& corr) {
    int value = 0;
    for (int c : corr) value += c * c;
    return value;
}

bool is_skew(const Spins& spins) {
    const int center = static_cast<int>(spins.size()) / 2;
    if (spins.size() % 2 == 0) return false;
    for (int offset = 1; offset <= center; ++offset) {
        if (spins[center + offset] != (offset % 2 ? -1 : 1) * spins[center - offset])
            return false;
    }
    return true;
}

Spins skew_from_left(Spins left) {
    const int center = static_cast<int>(left.size()) - 1;
    left.resize(2 * center + 1);
    for (int offset = 1; offset <= center; ++offset)
        left[center + offset] = (offset % 2 ? -1 : 1) * left[center - offset];
    return left;
}

struct Move {
    std::array<int, 4> positions{};
    int count = 0;
    int first = -1;
    int second = -1;
    Kind kind = Kind::single;

    void add(int position) { positions[count++] = position; }
};

struct State {
    std::array<int, 3 * spin_stride> padded{};
    std::array<int, spin_stride> corr{};
    int length;
    int e;

    explicit State(const Spins& spins) : length(static_cast<int>(spins.size())) {
        std::copy(spins.begin(), spins.end(), padded.begin() + spin_stride);
        const Spins initial = corr_reference(spins);
        std::copy(initial.begin(), initial.end(), corr.begin());
        e = energy(initial);
    }

    const int* bits() const { return padded.data() + spin_stride; }
    Spins spins() const { return Spins(bits(), bits() + length); }

    // Work in units of 2 for correlation changes. Each edge between flipped
    // vertices was counted twice in the single-bit terms, so restore it once.
    template<int count, bool apply>
    int change(const Move& move) {
        auto* s = padded.data() + spin_stride;
        std::array<const int*, count> sites;
        __m256i signs[count];
        for (int i = 0; i < count; ++i) {
            sites[i] = s + move.positions[i];
            signs[i] = _mm256_set1_epi32(-*sites[i]);
        }

        struct Correction { int lag; int value; };
        std::array<Correction, count * (count - 1) / 2> corrections{};
        int used = 0;
        for (int i = 0; i < count; ++i) {
            for (int j = i + 1; j < count; ++j) {
                const int lag = std::abs(move.positions[i] - move.positions[j]);
                const int units = 2 * *sites[i] * *sites[j];
                int index = 0;
                while (index < used && corrections[index].lag != lag) ++index;
                if (index == used) corrections[used++] = {lag, units};
                else corrections[index].value += units;
            }
        }

        const auto reverse = _mm256_setr_epi32(7, 6, 5, 4, 3, 2, 1, 0);
        auto total = _mm256_setzero_si256();
        for (int lag = 1; lag < length; lag += 8) {
            auto units = _mm256_setzero_si256();
            for (int i = 0; i < count; ++i) {
                const auto left = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sites[i] - lag - 7));
                const auto right = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sites[i] + lag));
                const auto neighbors = _mm256_add_epi32(_mm256_permutevar8x32_epi32(left, reverse), right);
                units = _mm256_add_epi32(units, _mm256_mullo_epi32(signs[i], neighbors));
            }
            auto* address = reinterpret_cast<__m256i*>(corr.data() + lag);
            const auto old = _mm256_loadu_si256(address);
            total = _mm256_add_epi32(total, _mm256_mullo_epi32(units, _mm256_add_epi32(old, units)));
            if constexpr (apply)
                _mm256_storeu_si256(address, _mm256_add_epi32(old, _mm256_add_epi32(units, units)));
        }
        alignas(32) int lanes[8];
        _mm256_store_si256(reinterpret_cast<__m256i*>(lanes), total);
        int delta = 0;
        for (int lane : lanes) delta += lane;
        for (int index = 0; index < used; ++index) {
            const auto [lag, units] = corrections[index];
            int uncorrected = corr[lag];
            if constexpr (apply) {
                corr[lag] += 2 * units;
            } else {
                for (int i = 0; i < count; ++i)
                    uncorrected -= 2 * *sites[i] * (sites[i][-lag] + sites[i][lag]);
            }
            delta += units * (uncorrected + units);
        }
        delta *= 4;
        if constexpr (apply) {
            for (int i = 0; i < count; ++i) s[move.positions[i]] *= -1;
            e += delta;
        }
        return delta;
    }

    template<bool apply>
    int evaluate(const Move& move) {
        switch (move.count) {
            case 1: return change<1, apply>(move);
            case 2: return change<2, apply>(move);
            case 3: return change<3, apply>(move);
            case 4: return change<4, apply>(move);
            default: return 0;
        }
    }
};

void add_variable(Move& move, int position, int length, bool skew) {
    move.add(position);
    const int mirror = length - 1 - position;
    if (skew && mirror != position) move.add(mirror);
}

Move variable_move(const State& state, int first, int second, bool skew, Kind kind) {
    Move move;
    move.first = first;
    move.second = second;
    move.kind = kind;
    add_variable(move, first, state.length, skew);
    if (second >= 0) add_variable(move, second, state.length, skew);
    return move;
}

Kind single_kind(const State& state, int i, bool skew) {
    const auto* s = state.bits();
    const bool left_wall = i > 0 && s[i - 1] != s[i];
    const bool right_wall = i + 1 < state.length && s[i] != s[i + 1];
    if (left_wall != right_wall && i > 0 && i + 1 < state.length) return Kind::wall;
    if (skew && i != state.length / 2) return Kind::skew_single;
    return Kind::single;
}

struct Candidate {
    Spins spins;
    int e = infinity;
    int root = 0;
    int parent = 0;
    int parent_energy = 0;
    std::string route;
};

std::string encode(const Spins& spins) {
    std::string bits;
    bits.reserve(spins.size());
    for (int bit : spins) bits.push_back(bit == 1 ? '1' : '0');
    return bits;
}

// LABS energy is invariant under reversal, global sign, and alternating sign.
// Use the closest of those representations when measuring pool diversity.
int distance(const Spins& a, const Spins& b, int cutoff) {
    const int length = static_cast<int>(a.size());
    int best = length;
    for (bool reverse : {false, true}) {
        int mismatches = 0;
        int alternating = 0;
        for (int i = 0; i < length; ++i) {
            const bool mismatch = a[i] != b[reverse ? length - 1 - i : i];
            mismatches += mismatch;
            alternating += mismatch != (i % 2 != 0);
        }
        best = std::min({best, mismatches, length - mismatches, alternating, length - alternating});
        if (best < cutoff) break;
    }
    return best;
}

using Pool = std::vector<Candidate>;

bool can_enter(const Pool& pool, int e, int width) {
    return width > 0 && (static_cast<int>(pool.size()) < width || e < pool.back().e);
}

bool admit(Pool& pool, Candidate candidate, int width, int separation) {
    if (!can_enter(pool, candidate.e, width)) return false;
    for (const auto& other : pool) {
        if (other.e <= candidate.e && distance(other.spins, candidate.spins, separation) < separation)
            return false;
    }
    pool.erase(std::remove_if(pool.begin(), pool.end(), [&](const Candidate& other) {
        return distance(other.spins, candidate.spins, separation) < separation;
    }), pool.end());
    const auto location = std::upper_bound(pool.begin(), pool.end(), candidate.e,
        [](int e, const Candidate& other) { return e < other.e; });
    pool.insert(location, std::move(candidate));
    if (static_cast<int>(pool.size()) > width) pool.pop_back();
    return true;
}

std::string canonical_bits(const Spins& spins) {
    std::string best = encode(spins);
    for (bool reverse : {false, true}) {
        for (bool alternating : {false, true}) {
            std::string bits;
            bits.reserve(spins.size());
            for (std::size_t i = 0; i < spins.size(); ++i) {
                const int sign = spins[reverse ? spins.size() - 1 - i : i];
                bits.push_back((sign == 1) != (alternating && i % 2 != 0) ? '1' : '0');
            }
            if (bits.front() == '1')
                for (char& bit : bits) bit = bit == '1' ? '0' : '1';
            best = std::min(best, bits);
        }
    }
    return best;
}

bool focus(int length) {
    return length == 531 || (540 <= length && length <= 542) || length == 545 ||
        (567 <= length && length <= 586) || (602 <= length && length <= 620);
}

struct Event {
    Candidate candidate;
    int before;
    std::string step;
    std::string mode;
};

struct Work {
    Pool pool;
    std::vector<Event> events;
    std::vector<Event> trials;
    std::unordered_set<std::string> trial_keys;
    std::array<std::uint64_t, static_cast<int>(Kind::count)> accepted{};
    std::uint64_t continuation_candidates = 0;
    std::uint64_t shift_candidates = 0;
    int relaxations = 0;
    int starts = 0;
    int threshold = infinity;

    void record(const Candidate& candidate, int before, std::string step, bool skew) {
        if (candidate.e < threshold)
            events.push_back({candidate, before, std::move(step), skew ? "skew" : "full"});
    }

    void trial(const Candidate& origin, Spins spins, int e, int before, Kind kind, bool skew) {
        if (!trial_keys.insert(encode(spins)).second) return;
        Candidate candidate{std::move(spins), e, origin.root, origin.parent, origin.parent_energy, origin.route};
        trials.push_back({std::move(candidate), before, std::string("trial:") + name(kind),
            skew ? "skew" : "full"});
    }
};

struct Choice {
    Move move;
    int delta = infinity;
};

Choice choose(State& state, bool skew, const std::vector<int>& tabu, int iteration,
              int aspiration, bool include_pairs, const Candidate& origin, Work& work) {
    const int variables = skew ? state.length / 2 + 1 : state.length;
    Choice best;
    std::array<std::pair<int, int>, pair_width> top;
    top.fill({infinity, -1});
    auto consider = [&](const Move& move, int delta) {
        if (state.e + delta < work.threshold) {
            Spins spins = state.spins();
            for (int index = 0; index < move.count; ++index) spins[move.positions[index]] *= -1;
            work.trial(origin, std::move(spins), state.e + delta, state.e, move.kind, skew);
        }
        const bool allowed = iteration >= tabu[move.first] &&
            (move.second < 0 || iteration >= tabu[move.second]);
        if (delta < best.delta && (allowed || state.e + delta < aspiration))
            best = {move, delta};
    };
    for (int i = 0; i < variables; ++i) {
        const Move move = variable_move(state, i, -1, skew, single_kind(state, i, skew));
        const int delta = state.evaluate<false>(move);
        consider(move, delta);
        if (include_pairs && delta < top.back().first) {
            const auto where = std::upper_bound(top.begin(), top.end(), std::pair<int, int>{delta, i});
            std::move_backward(where, top.end() - 1, top.end());
            *where = {delta, i};
        }
    }
    if (!include_pairs) return best;

    const auto* s = state.bits();
    auto pair = [&](int a, int b, Kind kind) {
        const Move move = variable_move(state, a, b, skew, kind);
        consider(move, state.evaluate<false>(move));
    };
    for (int i = 1; i < variables; ++i) {
        const Kind kind = s[i - 1] != s[i] ? Kind::adjacent : Kind::pair;
        pair(i - 1, i, skew && kind == Kind::pair ? Kind::skew_pair : kind);
    }
    if (!skew)
        for (int i = 0; i < state.length / 2; ++i)
            pair(i, state.length - 1 - i, Kind::symmetric);
    for (int i = 0; i < pair_width && top[i].second >= 0; ++i)
        for (int j = i + 1; j < pair_width && top[j].second >= 0; ++j) {
            const int a = std::min(top[i].second, top[j].second);
            const int b = std::max(top[i].second, top[j].second);
            if (b == a + 1 || (!skew && a + b == state.length - 1)) continue;
            pair(a, b, skew ? Kind::skew_pair : Kind::pair);
        }
    return best;
}

Spins shifted(Spins spins, int from, int to, bool skew) {
    if (skew) spins.resize(spins.size() / 2 + 1);
    const int bit = spins[from];
    spins.erase(spins.begin() + from);
    spins.insert(spins.begin() + to, bit);
    return skew ? skew_from_left(std::move(spins)) : std::move(spins);
}

struct Shift {
    int from = -1;
    int to = -1;
    int e;
};

Shift elastic(const State& original, bool skew, Random& rng, int pivots, const Candidate& origin, Work& work) {
    const int variables = skew ? original.length / 2 + 1 : original.length;
    const auto* s = original.bits();
    std::vector<int> positions(variables);
    for (int i = 0; i < variables; ++i) positions[i] = i;
    std::shuffle(positions.begin(), positions.end(), rng);
    std::stable_partition(positions.begin(), positions.end(), [&](int i) {
        return i == 0 || i == variables - 1 || s[i - 1] != s[i] || s[i] != s[i + 1];
    });
    positions.resize(std::min(pivots, variables));

    Shift best{-1, -1, original.e};
    // Moving the deleted spin to the next slot crosses one neighbor. It is
    // either a no-op or two flips (plus mirrors in the skew representation).
    for (int from : positions) {
        for (int direction : {-1, 1}) {
            State sweep = original;
            for (int i = from, j = i + direction; j >= 0 && j < variables; i = j, j += direction) {
                if (sweep.bits()[i] == sweep.bits()[j]) continue;
                const Move move = variable_move(sweep, i, j, skew, Kind::shift);
                sweep.evaluate<true>(move);
                ++work.shift_candidates;
                if (sweep.e < work.threshold)
                    work.trial(origin, sweep.spins(), sweep.e, original.e, Kind::shift, skew);
                if (sweep.e < best.e) best = {from, j, sweep.e};
            }
        }
    }
    return best;
}

Candidate relax(Candidate start, bool skew, int tabu_steps, int pivots, int restarts,
                Random& rng, Work& work) {
    ++work.relaxations;
    const int length = static_cast<int>(start.spins.size());
    const int variables = skew ? length / 2 + 1 : length;
    const auto mode = skew ? "skew" : "full";
    Candidate best = start;
    State current(best.spins);
    std::vector<int> inactive(variables, 0);
    auto mark = [&](int before, Kind kind, const std::string& phase) {
        ++work.accepted[static_cast<int>(kind)];
        if (current.e < best.e) {
            best.e = current.e;
            best.spins = current.spins();
            work.record(best, before, phase + ":" + name(kind), skew);
        } else if (current.e < work.threshold) {
            Candidate visited{current.spins(), current.e, start.root, start.parent,
                start.parent_energy, start.route};
            work.record(visited, before, phase + ":" + name(kind), skew);
        }
    };
    auto descend = [&](int steps, const std::string& phase) {
        for (int step = 0; step < steps; ++step) {
            const auto choice = choose(current, skew, inactive, 0, best.e, true, start, work);
            if (choice.delta >= 0) break;
            const int before = current.e;
            current.evaluate<true>(choice.move);
            mark(before, choice.move.kind, phase);
        }
    };
    auto shift_descent = [&](int samples, const std::string& phase) {
        const Shift shift = elastic(current, skew, rng, samples, start, work);
        if (shift.from < 0) return;
        const int before = current.e;
        current = State(shifted(current.spins(), shift.from, shift.to, skew));
        if (current.e != shift.e) throw std::runtime_error("Elastic sweep energy mismatch");
        mark(before, Kind::shift, phase);
        descend(32, phase);
    };
    descend(64, "descent");
    shift_descent(pivots, "descent");
    for (int restart = 0; restart <= restarts; ++restart) {
        current = State(best.spins);
        if (restart > 0) {
            // Perturb the incumbent in its current representation, then
            // locally optimize again before the next tabu trajectory.
            if (restart % 2 == 0) {
                const int from = static_cast<int>(rng() % variables);
                const int step = 2 + static_cast<int>(rng() % 14);
                const int to = from + step < variables ? from + step : from - step;
                const int before = current.e;
                current = State(shifted(current.spins(), from, to, skew));
                mark(before, Kind::shift, "ILS-perturb");
            }
            const int steps = 2 + restart % 4;
            for (int i = 0; i < steps; ++i) {
                const int position = static_cast<int>(rng() % variables);
                const int before = current.e;
                const Move move = variable_move(current, position, -1, skew,
                    single_kind(current, position, skew));
                current.evaluate<true>(move);
                mark(before, move.kind, "ILS-perturb");
            }
            descend(24, "ILS-descent");
            shift_descent(std::max(1, pivots / 2), "ILS-descent");
        }
        std::vector<int> tabu(variables, 0);
        std::uniform_int_distribution<int> tenure(length / 12, length / 5);
        for (int step = 0; step < tabu_steps; ++step) {
            const auto choice = choose(current, skew, tabu, step, best.e, step % 4 == 0, start, work);
            if (choice.delta == infinity) break;
            const int before = current.e;
            current.evaluate<true>(choice.move);
            tabu[choice.move.first] = step + 1 + tenure(rng);
            if (choice.move.second >= 0) tabu[choice.move.second] = step + 1 + tenure(rng);
            mark(before, choice.move.kind, "tabu");
        }
        current = State(best.spins);
        descend(32, "post-tabu");
    }
    if (best.e > start.e || (skew && !is_skew(best.spins)))
        throw std::runtime_error(std::string("Invalid relaxation result: ") + mode);
    return best;
}

Candidate exhaustive_polish(Candidate best, int steps, int pivots, Random& rng, Work& work) {
    State state(best.spins);
    for (int round = 0; round < 4; ++round) {
        Choice best_pair;
        best_pair.delta = 0;
        for (int i = 0; i < state.length; ++i) {
            for (int j = i + 1; j < state.length; ++j) {
                Move move = variable_move(state, i, j, false, Kind::pair);
                const int delta = state.evaluate<false>(move);
                if (state.e + delta < work.threshold) {
                    Spins bits = state.spins();
                    bits[i] *= -1;
                    bits[j] *= -1;
                    work.trial(best, std::move(bits), state.e + delta, state.e, Kind::pair, false);
                }
                if (delta < best_pair.delta) best_pair = {move, delta};
            }
        }
        if (!best_pair.delta) break;
        const int before = state.e;
        state.evaluate<true>(best_pair.move);
        ++work.accepted[static_cast<int>(Kind::pair)];
        best.e = state.e;
        best.spins = state.spins();
        work.record(best, before, "exhaustive:2-flip", false);
        best = relax(std::move(best), false, steps, pivots, 0, rng, work);
        state = State(best.spins);
    }
    return best;
}

Spins skew_projection(const Spins& spins, bool reverse) {
    const int variables = static_cast<int>(spins.size()) / 2 + 1;
    Spins left;
    if (reverse) left.assign(spins.rbegin(), spins.rbegin() + variables);
    else left.assign(spins.begin(), spins.begin() + variables);
    left = skew_from_left(std::move(left));
    if (reverse) std::reverse(left.begin(), left.end());
    return left;
}

struct Continuation {
    Pool raw_full;
    Pool raw_skew;
    Work& work;
    const Candidate& parent;
    int length;
    int width;

    void consider(const State& state, bool skew, const char* route) {
        ++work.continuation_candidates;
        Pool& pool = skew ? raw_skew : raw_full;
        const bool retained = can_enter(pool, state.e, width);
        if (!retained && state.e >= work.threshold) return;
        Candidate hit{state.spins(), state.e, parent.root,
            static_cast<int>(parent.spins.size()), parent.e, route};
        work.record(hit, parent.e, route, skew);
        if (retained) admit(pool, std::move(hit), width, 5);
    }
};

template<class Visit>
void insertion_sweep(const Spins& input, const Spins& block, bool skew, Visit visit) {
    Spins first = block;
    first.insert(first.end(), input.begin(), input.end());
    State state(skew ? skew_from_left(std::move(first)) : std::move(first));
    const int count = static_cast<int>(block.size());
    const int end = static_cast<int>(input.size());
    for (int i = 0; i <= end; ++i) {
        visit(state);
        if (i == end) break;
        Move move;
        int next = input[i];
        for (int j = 0; j <= count; ++j) {
            if (state.bits()[i + j] != next) add_variable(move, i + j, state.length, skew);
            if (j < count) next = block[j];
        }
        state.evaluate<true>(move);
    }
}

template<class Visit>
void deletion_sweep(const Spins& input, int count, bool skew, Visit visit) {
    Spins first(input.begin() + count, input.end());
    State state(skew ? skew_from_left(std::move(first)) : std::move(first));
    const int end = static_cast<int>(input.size()) - count;
    for (int i = 0; i <= end; ++i) {
        visit(state);
        if (i < end && state.bits()[i] != input[i])
            state.evaluate<true>(variable_move(state, i, -1, skew, Kind::single));
    }
}

void propagate(Continuation& out, int difference) {
    const Spins& input = out.parent.spins;
    auto full = [&](const State& state) { out.consider(state, false,
        difference == 1 ? "insert" : difference == -1 ? "delete" :
        difference == 2 ? "insert-pair" : "delete-pair"); };
    if (difference > 0) {
        for (int sign : {-1, 1}) {
            if (difference == 1) insertion_sweep(input, {sign}, false, full);
            else for (int second : {-1, 1}) insertion_sweep(input, {sign, second}, false, full);
        }
    } else {
        deletion_sweep(input, -difference, false, full);
    }

    if (out.length % 2 == 0) return;
    auto skew = [&](const State& state) { out.consider(state, true,
        difference == 2 ? "skew-insert" : difference == -2 ? "skew-delete" : "skew-project"); };
    if (std::abs(difference) == 2) {
        const int half = static_cast<int>(input.size()) / 2 + 1;
        for (bool reverse : {false, true}) {
            if (reverse && is_skew(input)) continue;
            const Spins left = reverse ? Spins(input.rbegin(), input.rbegin() + half)
                                       : Spins(input.begin(), input.begin() + half);
            if (difference == 2)
                for (int sign : {-1, 1}) insertion_sweep(left, {sign}, true, skew);
            else deletion_sweep(left, 1, true, skew);
        }
    } else {
        // Each projected half is itself unchanged or has one edit as we
        // sweep. Scores are exact even for an unrestricted parent.
        for (bool reverse : {false, true}) {
            Spins oriented = input;
            if (reverse) std::reverse(oriented.begin(), oriented.end());
            const int half = out.length / 2 + 1;
            if (difference == 1) {
                const Spins left(oriented.begin(), oriented.begin() + half - 1);
                for (int sign : {-1, 1}) insertion_sweep(left, {sign}, true, skew);
                skew(State(skew_from_left(Spins(oriented.begin(), oriented.begin() + half))));
            } else {
                const Spins left(oriented.begin(), oriented.begin() + half + 1);
                deletion_sweep(left, 1, true, skew);
            }
        }
    }
}

// For two unrestricted edits, keep an exact state for the touching pair.
// Advance the second edit across the suffix incrementally for each first
// position. Equal source spins only give a duplicate candidate.
void separated_insertions(Continuation& out) {
    const Spins& source = out.parent.spins;
    const int length = static_cast<int>(source.size());
    for (int first : {-1, 1}) {
        for (int second : {-1, 1}) {
            Spins initial{first, second};
            initial.insert(initial.end(), source.begin(), source.end());
            State touching(initial);
            for (int i = 0; i < length; ++i) {
                if (source[i] != first) {
                    State sweep = touching;
                    for (int j = i; j < length; ++j) {
                        if (source[j] == second) continue;
                        const Move move = variable_move(sweep, j + 1, j + 2, false, Kind::pair);
                        sweep.evaluate<true>(move);
                        out.consider(sweep, false, "insert-spaced-pair");
                    }
                }
                Move advance;
                if (first != source[i]) advance.add(i);
                if (second != first) advance.add(i + 1);
                if (source[i] != second) advance.add(i + 2);
                touching.evaluate<true>(advance);
            }
        }
    }
}

void separated_deletions(Continuation& out) {
    const Spins& source = out.parent.spins;
    const int length = static_cast<int>(source.size());
    State touching(Spins(source.begin() + 2, source.end()));
    for (int i = 0; i < length - 2; ++i) {
        if (source[i] != source[i + 1]) {
            State sweep = touching;
            for (int j = i; j < length - 2; ++j) {
                if (sweep.bits()[j] == source[j + 1]) continue;
                const Move move = variable_move(sweep, j, -1, false, Kind::single);
                sweep.evaluate<true>(move);
                out.consider(sweep, false, "delete-spaced-pair");
            }
        }
        if (touching.bits()[i] != source[i])
            touching.evaluate<true>(variable_move(touching, i, -1, false, Kind::single));
    }
}

bool test_continuation() {
    Random rng(0x1AB5E014u);
    for (int length = 6; length <= 14; ++length) {
        for (int iteration = 0; iteration < 20; ++iteration) {
            Spins input(length);
            for (int& sign : input) sign = rng() % 2 ? -1 : 1;
            const Candidate parent{input, energy(corr_reference(input)), length, length, 0, "test"};
            for (int change : {-2, 2}) {
                std::set<std::pair<int, std::string>> expected;
                auto add_expected = [&](const Spins& spins) {
                    expected.emplace(energy(corr_reference(spins)), encode(spins));
                };
                for (int i = 0; i <= length; ++i) {
                    if (change > 0) {
                        for (int first : {-1, 1}) for (int second : {-1, 1}) {
                            Spins one = input;
                            one.insert(one.begin() + i, first);
                            for (int j = i + 1; j <= length + 1; ++j) {
                                Spins two = one;
                                two.insert(two.begin() + j, second);
                                add_expected(two);
                            }
                        }
                    } else if (i < length - 1) {
                        Spins one = input;
                        one.erase(one.begin() + i);
                        for (int j = i; j < length - 1; ++j) {
                            Spins two = one;
                            two.erase(two.begin() + j);
                            add_expected(two);
                        }
                    }
                }
                Work work;
                Continuation sweep{{}, {}, work, parent, length + change, 0};
                propagate(sweep, change);
                if (change > 0) separated_insertions(sweep);
                else separated_deletions(sweep);
                std::set<std::pair<int, std::string>> observed;
                for (const auto& event : work.events) {
                    if (event.mode == "full")
                        observed.emplace(event.candidate.e, encode(event.candidate.spins));
                }
                if (observed != expected) return false;
            }
        }
    }
    return true;
}

int selftest() {
    int mismatches = 0;
    #pragma omp parallel for reduction(+:mismatches) schedule(static)
    for (int job = 0; job < 4; ++job) {
        const bool skew = job % 2 != 0;
        const int length = job < 2 ? 451 : 619;
        const int variables = skew ? length / 2 + 1 : length;
        Random rng(0x1AB5E000u + job);
        Spins reference(variables);
        for (int& spin : reference) spin = rng() % 2 ? -1 : 1;
        if (skew) reference = skew_from_left(std::move(reference));
        State state(reference);
        std::uniform_int_distribution<int> pick(0, variables - 1);
        for (int iteration = 0; iteration < 500; ++iteration) {
            const int a = pick(rng);
            int b = pick(rng);
            if (a == b) b = (b + 1) % variables;
            const int family = iteration % 5;
            if (family == 4) {
                const int direction = a < b ? 1 : -1;
                for (int i = a; i != b; i += direction) {
                    if (state.bits()[i] == state.bits()[i + direction]) continue;
                    state.evaluate<true>(variable_move(state, i, i + direction, skew, Kind::shift));
                }
                reference = shifted(std::move(reference), a, b, skew);
            } else {
                if (family == 2) b = a < variables - 1 ? a + 1 : a - 1;
                if (family == 3 && !skew) b = length - 1 - a;
                const int second = family == 0 || a == b ? -1 : b;
                const Move move = variable_move(state, a, second, skew, Kind::pair);
                const int predicted = state.evaluate<false>(move);
                for (int i = 0; i < move.count; ++i) reference[move.positions[i]] *= -1;
                if (predicted != state.evaluate<true>(move)) ++mismatches;
            }
            const auto exact_corr = corr_reference(reference);
            if (state.e != energy(exact_corr) || state.spins() != reference ||
                !std::equal(exact_corr.begin(), exact_corr.end(), state.corr.begin()) ||
                (skew && !is_skew(reference)))
                ++mismatches;
        }
    }
    const bool continuation_ok = test_continuation();
    std::cout << "Self-test: 2000 mixed moves, mismatches=" << mismatches
        << "; exhaustive unrestricted two-edit enumeration=" << (continuation_ok ? "PASS" : "FAIL") << '\n';
    return mismatches == 0 && continuation_ok ? 0 : 1;
}

struct Options {
    int waves = 12;
    int tabu_steps = 112;
    int width = 3;
    int pivots = 18;
    int wave_pivots = 0;
    int restarts = 1;
    int wave_restarts = 1;
    int min_length = first_length;
    int max_length = last_length;
    int stage_offset = 0;
    int separated_waves = 12;
    bool separated_best_only = false;
    bool exhaustive = false;
    bool resume = false;
    std::string seeds = "solvers/audit_polish/unified_seeds.tsv";
    std::string baseline = "data/sota_baseline_2026.tsv";
    std::string records = "results/wave2_cpu_records.tsv";
    std::string audit = "solvers/audit_polish/search_trace.tsv";
};

using LengthPools = std::array<Pool, last_length + 1>;
using Baselines = std::array<int, last_length + 1>;

Baselines load_baselines(const Options& options) {
    Baselines values{};
    std::ifstream input(options.baseline);
    if (!input) throw std::runtime_error("Cannot open baseline: " + options.baseline);
    std::string line;
    while (std::getline(input, line)) {
        if (line.empty() || line.front() == '#') continue;
        std::istringstream fields(line);
        int length, e;
        if (fields >> length >> e && length >= options.min_length && length <= options.max_length)
            values[length] = e;
    }
    for (int length = options.min_length; length <= options.max_length; ++length)
        if (values[length] <= 0) throw std::runtime_error("Missing baseline at L=" + std::to_string(length));
    return values;
}

LengthPools load_sequences(const std::string& path, const Options& options, const char* route) {
    LengthPools pools;
    std::ifstream input(path);
    if (!input) throw std::runtime_error("Cannot open sequences: " + path);
    std::string line;
    while (std::getline(input, line)) {
        if (line.empty() || line.front() == '#') continue;
        std::istringstream fields(line);
        int length, e;
        if (!(fields >> length >> e)) throw std::runtime_error("Malformed sequence row in " + path);
        if (length < options.min_length || length > options.max_length) continue;
        std::string field, bits;
        while (fields >> field) bits = std::move(field);
        if (static_cast<int>(bits.size()) != length || bits.find_first_not_of("01") != std::string::npos)
            throw std::runtime_error("Malformed sequence at L=" + std::to_string(length));
        Spins spins;
        spins.reserve(length);
        for (char bit : bits) spins.push_back(bit == '1' ? 1 : -1);
        if (energy(corr_reference(spins)) != e)
            throw std::runtime_error("Invalid input energy at L=" + std::to_string(length));
        pools[length].push_back({std::move(spins), e, length, length, e, route});
    }
    return pools;
}

struct Output {
    std::ofstream records;
    std::ofstream audit;
    std::array<std::set<std::string>, last_length + 1> saved;
    Baselines best;
    std::array<std::set<std::string>, last_length + 1> input_spins;
    std::array<std::uint64_t, static_cast<int>(Kind::count)> moves{};
    std::uint64_t rows = 0;
    std::uint64_t continuation = 0;
    std::uint64_t shifts = 0;
    int relaxations = 0;
    int starts = 0;
    int lengths = 0;

    Output(const Options& options, const Baselines& baseline, const LengthPools& previous, const LengthPools& seeds)
        : records(options.records, options.resume ? std::ios::app : std::ios::trunc),
          audit(options.audit, options.resume ? std::ios::app : std::ios::trunc), best(baseline) {
        if (!records || !audit) throw std::runtime_error("Cannot open output files");
        if (!options.resume) {
            records << "# L\tE\tF\tseq01\n";
            audit << "# stage\tL\tE\tprevious_state_E\troot_L\tparent_L\tparent_E"
                "\tcontinuation\tstep\tmode\tnew_length_best\n";
        }
        for (int length = options.min_length; length <= options.max_length; ++length) {
            for (const auto& seed : seeds[length]) input_spins[length].insert(encode(seed.spins));
            for (const auto& candidate : previous[length]) {
                if (candidate.e >= baseline[length])
                    throw std::runtime_error("Existing non-record at L=" + std::to_string(length));
                if (saved[length].insert(encode(candidate.spins)).second) ++rows;
                best[length] = std::min(best[length], candidate.e);
            }
            if (best[length] < baseline[length]) ++lengths;
        }
    }

    void ingest(const Work& work, int stage, int length) {
        for (std::size_t i = 0; i < moves.size(); ++i) moves[i] += work.accepted[i];
        shifts += work.shift_candidates;
        continuation += work.continuation_candidates;
        relaxations += work.relaxations;
        starts += work.starts;
        auto write = [&](const Event& event) {
            const Candidate& hit = event.candidate;
            const std::string bits = encode(hit.spins);
            if (input_spins[length].count(bits) || !saved[length].insert(bits).second) return;
            if (energy(corr_reference(hit.spins)) != hit.e)
                throw std::runtime_error("Record energy mismatch at L=" + std::to_string(length));
            const bool new_best = hit.e < best[length];
            const bool first = saved[length].size() == 1;
            if (first) ++lengths;
            ++rows;
            records << length << '\t' << hit.e << '\t'
                << std::fixed << std::setprecision(10) << length * length / (2.0 * hit.e)
                << '\t' << bits << '\n';
            audit << stage << '\t' << length << '\t' << hit.e << '\t' << event.before << '\t'
                << hit.root << '\t' << hit.parent << '\t' << hit.parent_energy << '\t'
                << hit.route << '\t' << event.step << '\t' << event.mode << '\t' << new_best << '\n';
            if (new_best) best[length] = hit.e;
        };
        for (const auto& event : work.events) write(event);
        for (const auto& event : work.trials) write(event);
        records.flush();
        audit.flush();
        if (!records || !audit) throw std::runtime_error("Failed writing results");
    }

    void report() const {
        std::cout << "Record rows=" << rows << " lengths=" << lengths
            << " relaxations=" << relaxations << " initial_seeds=" << starts
            << " continuation_candidates=" << continuation << " elastic_candidates=" << shifts << '\n';
        for (std::size_t i = 0; i < names.size(); ++i)
            std::cout << names[i] << '=' << moves[i] << (i + 1 == names.size() ? '\n' : ' ');
    }
};

void polish(Work& work, const Candidate& start, int steps, int pivots, int restarts,
            Random& rng, bool skew_only = false) {
    const bool skew = is_skew(start.spins);
    if (skew) {
        Candidate result = relax(start, true, steps, pivots, restarts, rng, work);
        Candidate full_start = result;
        admit(work.pool, std::move(result), pool_width, 5);
        if (skew_only) return;
        admit(work.pool, relax(std::move(full_start), false, steps, pivots, restarts, rng, work),
              pool_width, 5);
    } else if (!skew_only) {
        admit(work.pool, relax(start, false, steps, pivots, restarts, rng, work), pool_width, 5);
    }
}

LengthPools run(const Options& options) {
    const Baselines baseline = load_baselines(options);
    auto seeds = load_sequences(options.seeds, options, "seed");
    LengthPools previous;
    if (options.resume) previous = load_sequences(options.records, options, "resume");
    Output output(options, baseline, previous, seeds);
    LengthPools pools;
    LengthPools frontier;
    std::array<Work, last_length + 1> jobs;
    const auto start_time = std::chrono::steady_clock::now();
    auto elapsed = [&] {
        return std::chrono::duration<double>(std::chrono::steady_clock::now() - start_time).count();
    };
    for (int length = options.min_length; length <= options.max_length; ++length)
        if (seeds[length].empty()) throw std::runtime_error("Missing seed at L=" + std::to_string(length));

    #pragma omp parallel for schedule(dynamic, 1)
    for (int length = options.min_length; length <= options.max_length; ++length) {
        Work& work = jobs[length];
        work.threshold = baseline[length];
        Random rng(0x7a2d5501u + length + 1009u * options.stage_offset);
        std::unordered_set<std::string> seen;
        for (const auto& start : seeds[length]) {
            if (!seen.insert(canonical_bits(start.spins)).second) continue;
            ++work.starts;
            admit(work.pool, start, pool_width, 5);
            // Start the full trajectory from the seed itself, independently
            // of its skew trajectory and the two canonical half projections.
            admit(work.pool, relax(start, false, options.tabu_steps, options.pivots, options.restarts, rng, work),
                  pool_width, 5);
            if (length % 2 != 0) {
                if (is_skew(start.spins)) {
                    polish(work, start, options.tabu_steps, options.pivots, options.restarts, rng, true);
                } else {
                    for (bool reverse : {false, true}) {
                        Candidate projected = start;
                        projected.spins = skew_projection(start.spins, reverse);
                        projected.e = energy(corr_reference(projected.spins));
                        projected.route = reverse ? "right-seed-projection" : "left-seed-projection";
                        work.record(projected, start.e, projected.route, true);
                        polish(work, projected, options.tabu_steps, options.pivots, options.restarts, rng, true);
                    }
                }
            }
        }
        Pool resume;
        for (const auto& hit : previous[length]) admit(resume, hit, pool_width, 5);
        for (const auto& hit : resume) admit(work.pool, hit, pool_width, 5);
        if (options.exhaustive && (focus(length) || length >= 621) && !work.pool.empty()) {
            const Pool starts = work.pool;
            for (const auto& hit : starts) {
                Candidate perturbed = relax(hit, false, options.tabu_steps, options.pivots, 12, rng, work);
                admit(work.pool, exhaustive_polish(std::move(perturbed), options.tabu_steps,
                    options.pivots, rng, work),
                    pool_width, 5);
            }
        }
    }
    for (int length = options.min_length; length <= options.max_length; ++length) {
        output.ingest(jobs[length], options.stage_offset, length);
        pools[length] = std::move(jobs[length].pool);
        frontier[length] = pools[length];
    }
    std::cout << "Phase A completed in " << elapsed() << " s for L=" << options.min_length
        << ".." << options.max_length << '\n';
    output.report();

    for (int wave = 1; wave <= options.waves; ++wave) {
        #pragma omp parallel for schedule(dynamic, 1)
        for (int length = options.min_length; length <= options.max_length; ++length) {
            Work& work = jobs[length];
            work = {};
            work.threshold = baseline[length];
            Random rng(0x6c5e1337u + length + 1009u * (wave + options.stage_offset));
            Pool full, skew;
            const int width = options.width + (focus(length) ? 2 : 0);
            for (int offset : {-2, -1, 1, 2}) {
                const int parent_length = length + offset;
                if (parent_length < options.min_length || parent_length > options.max_length) continue;
                for (const auto& parent : frontier[parent_length]) {
                    Continuation search{{}, {}, work, parent, length, width};
                    propagate(search, -offset);
                    if (wave <= options.separated_waves &&
                        (!options.separated_best_only || &parent == &frontier[parent_length].front())) {
                        if (offset == -2) separated_insertions(search);
                        if (offset == 2) separated_deletions(search);
                    }
                    for (auto& hit : search.raw_full) admit(full, std::move(hit), width, 5);
                    for (auto& hit : search.raw_skew) admit(skew, std::move(hit), width, 5);
                }
            }
            const int steps = options.tabu_steps + (focus(length) ? 64 : 0);
            const int pivots = options.wave_pivots ? options.wave_pivots : std::max(1, options.pivots / 2);
            for (auto& hit : full) {
                admit(work.pool, relax(hit, false, steps, pivots, options.wave_restarts, rng, work), pool_width, 5);
            }
            for (const auto& hit : skew)
                polish(work, hit, steps, pivots, options.wave_restarts, rng, wave % 2 == 0);
            if (options.exhaustive && focus(length) && !work.pool.empty()) {
                Candidate best = exhaustive_polish(work.pool.front(), steps, pivots, rng, work);
                admit(work.pool, std::move(best), pool_width, 5);
            }
        }
        int changed = 0;
        int newly_admitted = 0;
        for (int length = options.min_length; length <= options.max_length; ++length) {
            output.ingest(jobs[length], wave + options.stage_offset, length);
            const Pool old = pools[length];
            for (auto& hit : jobs[length].pool) admit(pools[length], std::move(hit), pool_width, 5);
            frontier[length].clear();
            for (const auto& hit : pools[length]) {
                const bool present = std::any_of(old.begin(), old.end(), [&](const Candidate& previous_hit) {
                    return hit.e == previous_hit.e && distance(hit.spins, previous_hit.spins, 1) == 0;
                });
                if (!present) frontier[length].push_back(hit);
            }
            newly_admitted += static_cast<int>(frontier[length].size());
            if (!frontier[length].empty()) ++changed;
        }
        std::cout << "Wave " << wave << " completed in " << elapsed() << " s cumulative; changed_lengths="
                  << changed << " new_pool_entries=" << newly_admitted << '\n';
        output.report();
        if (changed == 0) break;
    }
    return pools;
}

} // namespace

int main(int argc, char** argv) {
    omp_set_dynamic(0);
    omp_set_num_threads(8);
    std::cout << std::unitbuf;
    try {
        if (argc == 2 && std::string(argv[1]) == "--selftest") return selftest();
        Options options;
        for (int i = 1; i < argc; ++i) {
            const std::string flag = argv[i];
            if (flag == "--resume") {
                options.resume = true;
                continue;
            }
            if (flag == "--separated-best-only") {
                options.separated_best_only = true;
                continue;
            }
            if (flag == "--exhaustive") {
                options.exhaustive = true;
                continue;
            }
            if (i + 1 == argc) throw std::runtime_error("Missing value for " + flag);
            const std::string argument = argv[++i];
            if (flag == "--waves") options.waves = std::stoi(argument);
            else if (flag == "--tabu") options.tabu_steps = std::stoi(argument);
            else if (flag == "--pivots") options.pivots = std::stoi(argument);
            else if (flag == "--wave-pivots") options.wave_pivots = std::stoi(argument);
            else if (flag == "--restarts") options.restarts = std::stoi(argument);
            else if (flag == "--wave-restarts") options.wave_restarts = std::stoi(argument);
            else if (flag == "--width") options.width = std::stoi(argument);
            else if (flag == "--min") options.min_length = std::stoi(argument);
            else if (flag == "--max") options.max_length = std::stoi(argument);
            else if (flag == "--stage-offset") options.stage_offset = std::stoi(argument);
            else if (flag == "--separated-waves") options.separated_waves = std::stoi(argument);
            else if (flag == "--records") options.records = argument;
            else if (flag == "--audit") options.audit = argument;
            else if (flag == "--seeds") options.seeds = argument;
            else throw std::runtime_error("Unknown option: " + flag);
        }
        if (options.min_length < first_length || options.max_length > last_length ||
            options.min_length > options.max_length || options.waves < 0 ||
            options.tabu_steps < 0 || options.pivots < 1 || options.width < 1 ||
            options.restarts < 0 || options.wave_restarts < 0 || options.wave_pivots < 0 ||
            options.separated_waves < 0)
            throw std::runtime_error("Invalid sweep options");
        run(options);
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "Error: " << error.what() << '\n';
        return 1;
    }
}
