// Exact scans of contiguous phase changes and circular shifts of intervals.
#include <algorithm>
#include <array>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <iterator>
#include <map>
#include <random>
#include <set>
#include <stdexcept>
#include <string>

namespace {
constexpr int stride = 640;

struct State {
    int length;
    int score = 0;
    int variables;
    std::array<int, 3 * stride> spins{};
    std::array<int, 3 * stride> reverse_spins{};
    std::array<int, stride> corr{};

    explicit State(const std::string& bits, bool skew)
        : length(static_cast<int>(bits.size())), variables(skew ? length / 2 + 1 : length) {
        for (int i = 0; i < length; ++i) {
            spins[stride + i] = bits[i] == '1' ? 1 : -1;
            reverse_spins[stride + length - 1 - i] = spins[stride + i];
        }
        for (int lag = 1; lag < length; ++lag) {
            for (int i = 0; i + lag < length; ++i)
                corr[lag] += spins[stride + i] * spins[stride + i + lag];
            score += corr[lag] * corr[lag];
        }
    }

    void flip_spin(int index) {
        int* ahead = spins.data() + stride + index;
        int* behind = reverse_spins.data() + stride + length - 1 - index;
        const int factor = -2 * *ahead;
        int delta = 0;
        for (int lag = 1; lag < length; ++lag) {
            const int change = factor * (ahead[lag] + behind[lag]);
            delta += change * (2 * corr[lag] + change);
            corr[lag] += change;
        }
        score += delta;
        *ahead = -*ahead;
        *behind = -*behind;
    }

    void set(int index, int sign) {
        if (spins[stride + index] == sign)
            return;
        flip_spin(index);
        const int mirror = length - 1 - index;
        if (variables < length && index != mirror)
            flip_spin(mirror);
    }

    int weighted_delta(int index, const std::array<int, stride>& weights) const {
        const int* ahead = spins.data() + stride + index;
        const int* behind = reverse_spins.data() + stride + length - 1 - index;
        const int factor = -2 * *ahead;
        int delta = 0;
        for (int lag = 1; lag < length; ++lag) {
            const int change = factor * (ahead[lag] + behind[lag]);
            delta += weights[lag] * change * (2 * corr[lag] + change);
        }
        return delta;
    }

    std::string bits() const {
        std::string decoded(length, '0');
        for (int i = 0; i < length; ++i)
            if (spins[stride + i] > 0)
                decoded[i] = '1';
        return decoded;
    }
};

struct Results {
    int baseline;
    int length;
    std::set<std::pair<int, std::string>> rows;

    void offer(const State& state) {
        if (state.score >= baseline && rows.size() >= 12 && state.score >= rows.rbegin()->first)
            return;
        rows.emplace(state.score, state.bits());
        if (rows.size() > 12 && rows.rbegin()->first >= baseline)
            rows.erase(std::prev(rows.end()));
    }

    void print() const {
        for (const auto& [e, bits] : rows) {
            if (State(bits, false).score != e)
                throw std::runtime_error("Phase edit energy mismatch");
            std::cout << length << '\t' << e << '\t' << std::setprecision(12)
                      << double(length * length) / (2.0 * e) << '\t' << bits << '\n';
        }
    }
};

bool skewed(const std::string& bits) {
    const int middle = static_cast<int>(bits.size()) / 2;
    if (bits.size() % 2 == 0)
        return false;
    for (int offset = 1; offset <= middle; ++offset)
        if ((bits[middle - offset] != bits[middle + offset]) != (offset % 2 != 0))
            return false;
    return true;
}

void scan(const State& source, Results& output) {
    const int* spins = source.spins.data() + stride;
    for (int first = 0; first < source.variables; ++first) {
        for (const int phase : {15, 5, 10, 3, 6, 12, 9, 1, 2, 4, 8}) {
            State state = source;
            for (int last = first; last < source.variables; ++last) {
                if (phase & (1 << (last % 4))) {
                    state.set(last, -spins[last]);
                    output.offer(state);
                }
            }
        }
        for (const int shift : {1, 2, 3, 4, 5, 6}) {
            State state = source;
            for (int last = first + shift; last < source.variables; ++last) {
                state.set(last - shift, spins[last]);
                for (int wrap = 0; wrap < shift; ++wrap)
                    state.set(last - shift + 1 + wrap, spins[first + wrap]);
                output.offer(state);
            }
        }
    }
}

void splice(const State& source, const State& donor, Results& output) {
    const int* before = source.spins.data() + stride;
    const int* after = donor.spins.data() + stride;
    for (int first = 0; first < source.variables; ++first) {
        if (before[first] == after[first])
            continue;
        State state = source;
        for (int last = first; last < source.variables; ++last) {
            if (before[last] != after[last]) {
                state.set(last, after[last]);
                output.offer(state);
            }
        }
    }
}

void descend(State& state, const std::array<int, stride>& weights, int cap, Results& output) {
    for (int move = 0; move < cap; ++move) {
        int chosen = -1;
        int improvement = 0;
        for (int i = 0; i < state.length; ++i) {
            const int delta = state.weighted_delta(i, weights);
            if (delta < improvement) {
                chosen = i;
                improvement = delta;
            }
        }
        if (chosen < 0)
            break;
        state.flip_spin(chosen);
        output.offer(state);
    }
}

void tilt(const State& seed, Results& output) {
    std::mt19937 rng(321428U + seed.length + seed.score);
    std::array<int, stride> neutral;
    neutral.fill(1);
    State anchor = seed;
    for (int trial = 0; trial < 64; ++trial) {
        std::array<int, stride> weights;
        const int span = 12 + int(rng() % 71);
        const int offset = int(rng() % span);
        const int amplitude = 2 + trial % 13;
        const int emphasis = trial % 8;
        int band = 0;
        for (int lag = 0; lag < seed.length; ++lag) {
            if (lag == 0 || (lag + offset) % span == 0)
                band = int(rng() % 17) - 8;
            weights[lag] = 28 + band + int(rng() % (2 * amplitude + 1)) - amplitude +
                           emphasis * std::min(6, std::abs(anchor.corr[lag]) / 12);
        }
        State state = trial % 4 == 0 ? seed : anchor;
        descend(state, weights, 40, output);
        descend(state, neutral, 70, output);
        if (state.score < anchor.score)
            anchor = state;
    }
}
}  // namespace

int main(int argc, char** argv) {
    const bool splice_mode = argc == 3 && std::string(argv[2]) == "--splice";
    const bool tilt_mode = argc == 3 && std::string(argv[2]) == "--tilt";
    if (argc != 2 && !splice_mode && !tilt_mode)
        throw std::runtime_error("Usage: phase_edits.exe seed_thresholds.txt [--splice|--tilt]");
    std::ifstream input(argv[1]);
    if (!input)
        throw std::runtime_error("Could not open seed file");
    std::map<int, Results> results;
    int baseline;
    std::string bits;
    while (input >> baseline >> bits) {
        const int length = static_cast<int>(bits.size());
        if (length < 2 || length >= stride || bits.find_first_not_of("01") != std::string::npos)
            throw std::runtime_error("Invalid seed");
        auto& output = results.try_emplace(length, Results{baseline, length, {}}).first->second;
        const State seed(bits, false);
        output.offer(seed);
        if (splice_mode) {
            std::string donor_bits;
            if (!(input >> donor_bits) || donor_bits.size() != bits.size() ||
                donor_bits.find_first_not_of("01") != std::string::npos)
                throw std::runtime_error("Invalid splice donor");
            State donor(donor_bits, false);
            splice(seed, donor, output);
            splice(donor, seed, output);
            if (skewed(bits))
                splice(State(bits, true), donor, output);
        } else if (tilt_mode) {
            tilt(seed, output);
        } else {
            scan(seed, output);
            scan(State(std::string(bits.rbegin(), bits.rend()), false), output);
            if (skewed(bits))
                scan(State(bits, true), output);
        }
        std::cerr << "L=" << length << " E=" << output.rows.begin()->first
                  << " base=" << baseline << '\n';
    }
    for (const auto& [length, output] : results)
        output.print();
}
