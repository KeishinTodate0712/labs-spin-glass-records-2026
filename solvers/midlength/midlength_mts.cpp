#include <algorithm>
#include <array>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <immintrin.h>
#include <iomanip>
#include <iostream>
#include <omp.h>
#include <random>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <vector>

using Seq = std::string;
using Clock = std::chrono::steady_clock;
using Rng = std::mt19937_64;
constexpr int Limit = 576; // Capacity rounded up to whole AVX2 vectors.
constexpr int Words = (Limit + 63) / 64;

int scalar_energy(const Seq& s) {
    int energy = 0;
    for (int lag = 1; lag < int(s.size()); ++lag) {
        int corr = 0;
        for (int i = lag; i < int(s.size()); ++i)
            corr += s[i] == s[i - lag] ? 1 : -1;
        energy += corr * corr;
    }
    return energy;
}

int packed_energy(const Seq& s, short* corr = nullptr) {
    unsigned long long bits[Words + 1]{};
    const int n = int(s.size());
    for (int i = 0; i < n; ++i)
        bits[i / 64] |= static_cast<unsigned long long>(s[i] == '1') << (i % 64);
    int energy = 0;
    for (int lag = 1; lag < n; ++lag) {
        const int whole = (n - lag) / 64;
        const int tail = (n - lag) % 64;
        const int skip = lag / 64;
        const int shift = lag % 64;
        int mismatches = 0;
        for (int w = 0; w <= whole; ++w) {
            auto aligned = bits[w + skip] >> shift;
            if (shift) aligned |= bits[w + skip + 1] << (64 - shift);
            auto differences = bits[w] ^ aligned;
            if (w == whole) differences &= (1ULL << tail) - 1;
            mismatches += int(_mm_popcnt_u64(differences));
        }
        const int c = n - lag - 2 * mismatches;
        if (corr) corr[lag - 1] = short(c);
        energy += c * c;
    }
    return energy;
}

int sum_lanes(__m256i sum) {
    const auto halves = _mm_add_epi32(_mm256_castsi256_si128(sum),
                                      _mm256_extracti128_si256(sum, 1));
    const auto pairs = _mm_hadd_epi32(halves, halves);
    return _mm_cvtsi128_si32(_mm_hadd_epi32(pairs, pairs));
}

__m256i load(const short* data) {
    return _mm256_loadu_si256(reinterpret_cast<const __m256i*>(data));
}

struct State {
    Seq seq;
    int n, padded, energy;
    short corr[Limit]{};
    short forward[3 * Limit]{}, reverse[3 * Limit]{};

    explicit State(const Seq& s): seq(s), n(int(s.size())),
        padded((n + 14) / 16 * 16), energy(0) {
        energy = packed_energy(s, corr);
        for (int i = 0; i < n; ++i) set(i);
    }

    int spin(int i) const { return 2 * (seq[i] - '0') - 1; }

    void set(int i) {
        forward[Limit + i] = short(spin(i));
        reverse[Limit + n - 1 - i] = short(spin(i));
    }

    // Half of the correlation change at lags k+1 for a single flip.
    __m256i change(int i, int k, __m256i sign) const {
        const auto left = load(reverse + Limit + n - i + k);
        const auto right = load(forward + Limit + i + 1 + k);
        return _mm256_sign_epi16(_mm256_add_epi16(left, right), sign);
    }

    void changes(int i, short* output) const {
        const auto sign = _mm256_set1_epi16(short(-spin(i)));
        for (int k = 0; k < padded; k += 16)
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(output + k), change(i, k, sign));
    }

    int delta(int i) const {
        auto sum = _mm256_setzero_si256();
        const auto sign = _mm256_set1_epi16(short(-spin(i)));
        for (int k = 0; k < padded; k += 16) {
            const auto r = change(i, k, sign);
            sum = _mm256_add_epi32(sum, _mm256_madd_epi16(r, _mm256_add_epi16(load(corr + k), r)));
        }
        return 4 * sum_lanes(sum);
    }

    int pair_delta(int a, int b, int singles, const short* ra, const short* rb) const {
        auto dot = _mm256_setzero_si256();
        for (int k = 0; k < padded; k += 16)
            dot = _mm256_add_epi32(dot, _mm256_madd_epi16(load(ra + k), load(rb + k)));
        const int k = b - a - 1;
        // The interaction of a and b is unchanged when both spins flip.
        const int correction = 2 * spin(a) * spin(b);
        return singles + 8 * sum_lanes(dot) +
            4 * correction * (corr[k] + 2 * (ra[k] + rb[k]) + correction);
    }

    int pair_delta(int a, int b) const {
        auto sum = _mm256_setzero_si256();
        const auto sign_a = _mm256_set1_epi16(short(-spin(a)));
        const auto sign_b = _mm256_set1_epi16(short(-spin(b)));
        for (int k = 0; k < padded; k += 16) {
            const auto r = _mm256_add_epi16(change(a, k, sign_a), change(b, k, sign_b));
            sum = _mm256_add_epi32(sum, _mm256_madd_epi16(r, _mm256_add_epi16(load(corr + k), r)));
        }
        const int k = b - a - 1;
        const int neighbors = -spin(a) * (reverse[Limit + n - a + k] + forward[Limit + a + 1 + k])
                            - spin(b) * (reverse[Limit + n - b + k] + forward[Limit + b + 1 + k]);
        const int correction = 2 * spin(a) * spin(b);
        return 4 * (sum_lanes(sum) + correction * (corr[k] + 2 * neighbors + correction));
    }

    void flip(int i, int delta_energy) {
        const auto sign = _mm256_set1_epi16(short(-spin(i)));
        for (int k = 0; k < padded; k += 16) {
            const auto r = change(i, k, sign);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(corr + k),
                _mm256_add_epi16(load(corr + k), _mm256_add_epi16(r, r)));
        }
        seq[i] = seq[i] == '1' ? '0' : '1';
        set(i);
        energy += delta_energy;
    }
};

struct Candidate {
    int energy;
    Seq seq;
    int origin;
};

Seq equivalent(const Seq& seq, bool reverse, bool alternate, bool invert) {
    Seq result = seq;
    if (reverse) std::reverse(result.begin(), result.end());
    for (size_t i = 0; i < result.size(); ++i)
        result[i] ^= char(invert ^ (alternate && (i % 2 != 0)));
    return result;
}

bool skew(const Seq& seq) {
    if (seq.size() % 2 == 0) return false;
    const size_t mid = seq.size() / 2;
    for (size_t i = 1; i <= mid; ++i)
        if ((seq[mid - i] ^ seq[mid + i]) != char(i % 2)) return false;
    return true;
}

Seq from_half(Seq half) {
    const int mid = int(half.size()) - 1;
    for (int d = 1; d <= mid; ++d) half += char(half[mid - d] ^ (d % 2));
    return half;
}

void keep(std::vector<Candidate>& pool, Candidate candidate, size_t width) {
    if (pool.size() == width && pool.back().energy < candidate.energy) return;
    const auto position = std::upper_bound(pool.begin(), pool.end(), candidate.energy,
        [](int energy, const Candidate& entry) { return energy < entry.energy; });
    if (position == pool.end() && pool.size() == width) return;
    if (std::any_of(pool.begin(), pool.end(), [&](const Candidate& old) {
        return old.energy == candidate.energy && old.seq == candidate.seq;
    })) return;
    pool.insert(position, std::move(candidate));
    if (pool.size() > width) pool.pop_back();
}

template<class Observe>
std::vector<Candidate> continuation(const Candidate& source, int target, Observe observe) {
    const int origin = int(source.seq.size());
    const int direction = target > origin ? 1 : -1;
    std::array<std::vector<Candidate>, 4> beam;
    beam[0].push_back(source);
    for (int step = 0; step < abs(target - origin); ++step) {
        for (const auto& entry : beam[step]) {
            const Seq& s = entry.seq;
            const int n = int(s.size());
            auto add = [&](Seq seq, int offset) {
                const int energy = packed_energy(seq);
                if (int(seq.size()) == target) observe(seq, energy);
                keep(beam[step + offset], {energy, std::move(seq), origin}, 4);
            };
            for (int i = 0; i < n + (direction > 0); ++i) {
                if (i && i < n && s[i] == s[i - 1] && direction < 0) continue;
                Seq edited = s;
                if (direction < 0) edited.erase(i, 1);
                else edited.insert(i, 1, '0');
                add(edited, 1);
                if (direction > 0) {
                    edited[i] = '1';
                    add(std::move(edited), 1);
                }
            }
            if (abs(target - n) < 2 || !skew(s)) continue;
            const Seq half = s.substr(0, n / 2 + 1);
            for (int i = 0; i < int(half.size()) + (direction > 0); ++i) {
                Seq edited = half;
                if (direction < 0) edited.erase(i, 1);
                else edited.insert(i, 1, '0');
                add(from_half(edited), 2);
                if (direction > 0) {
                    edited[i] = '1';
                    add(from_half(edited), 2);
                }
            }
        }
    }
    return beam[abs(target - origin)];
}

template<class Observe>
void edit_ends(const Candidate& source, int target, int trim_extra,
               std::vector<Candidate>& pool, Observe observe) {
    const int origin = int(source.seq.size());
    const int trim = std::max(0, origin - target) + trim_extra;
    const int add = target - origin + trim;
    for (int left = 0; left <= trim; ++left) {
        const Seq core = source.seq.substr(left, origin - trim);
        for (int prefix = 0; prefix <= add; ++prefix) {
            for (int bits = 0; bits < (1 << add); ++bits) {
                Seq seq = Seq(prefix, '0') + core + Seq(add - prefix, '0');
                for (int i = 0; i < add; ++i)
                    if (bits & (1 << i)) seq[i < prefix ? i : int(core.size()) + i] = '1';
                const int energy = packed_energy(seq);
                observe(seq, energy);
                keep(pool, {energy, std::move(seq), origin}, 8);
            }
        }
    }
}

Seq align(const Seq& anchor, const Seq& donor) {
    int best = INT_MAX;
    Seq aligned;
    for (int mode = 0; mode < 4; ++mode) {
        Seq oriented = equivalent(donor, mode & 1, mode & 2, false);
        int distance = 0;
        for (size_t i = 0; i < anchor.size(); ++i) distance += anchor[i] != oriented[i];
        const bool invert = distance > int(anchor.size()) / 2;
        if (invert) distance = int(anchor.size()) - distance;
        if (distance < best) {
            if (invert) for (char& bit : oriented) bit ^= 1;
            best = distance;
            aligned = std::move(oriented);
        }
    }
    return aligned;
}

Seq crossover(const Seq& anchor, const Seq& left, const Seq& right, Rng& rng) {
    const Seq a = align(anchor, left), b = align(anchor, right);
    Seq child = anchor;
    const int n = int(child.size());
    if (rng() % 3 == 0) {
        for (int i = 0; i < n; ++i)
            child[i] = (a[i] == b[i] || rng() % 4 == 0) ? a[i] : child[i];
    } else {
        const int width = 4 + int(rng() % 105);
        const int start = int(rng() % (n - width + 1));
        const int split = start + int(rng() % width);
        std::copy(a.begin() + start, a.begin() + split, child.begin() + start);
        std::copy(b.begin() + split, b.begin() + start + width, child.begin() + split);
    }
    return child;
}

struct Target { int length, baseline; };
struct Search {
    const Target target;
    const std::vector<std::vector<Candidate>>& sources;
    std::ofstream& output;
    int& write_errors;
    Rng rng;
    std::vector<Candidate> left, right, elite;
    std::unordered_set<Seq> emitted;
    int best = INT_MAX;
    long long iterations = 0;
    int cycles = 0;
    int initial = 0;

    Search(Target t, const std::vector<std::vector<Candidate>>& parent_sources,
           std::ofstream& file, int& errors, unsigned long long seed):
        target(t), sources(parent_sources), output(file), write_errors(errors), rng(seed + t.length) {}

    void observe(const Seq& seq, int energy, const char* method) {
        best = std::min(best, energy);
        if (energy >= target.baseline || !emitted.insert(seq).second) return;
        if (scalar_energy(seq) != energy) std::abort();
        #pragma omp critical(output_file)
        {
            output << target.length << '\t' << energy << '\t' << std::fixed
                   << std::setprecision(9) << double(target.length * target.length) / (2.0 * energy)
                   << '\t' << target.baseline << '\t' << method << '\t' << seq << '\n' << std::flush;
            if (!output) ++write_errors;
            std::printf("RECORD L=%d E=%d previous=%d %s\n", target.length, energy, target.baseline, method);
            std::fflush(stdout);
        }
    }

    void observe_move(const State& state, int a, int b, int delta, const char* method) {
        if (state.energy + delta >= target.baseline) return;
        Seq seq = state.seq;
        seq[a] ^= 1;
        if (b >= 0) seq[b] ^= 1;
        observe(seq, state.energy + delta, method);
    }

    void add_seeds() {
        const int n = target.length;
        const auto scored = [&](const Seq& seq, int energy) { observe(seq, energy, "continuation"); };
        for (int d = -8; d <= 8; ++d) {
            if (n + d < 0 || n + d > Limit) continue;
            for (const Candidate& source : sources[n + d]) {
                std::vector<Candidate> candidates;
                if (d == 0) candidates.push_back(source);
                if (d != 0 && abs(d) <= 3) candidates = continuation(source, n, scored);
                const int max_extra = abs(d) <= 2 ? 2 : int(abs(d) == 3);
                if (d >= -5) for (int extra = 0; extra <= max_extra; ++extra)
                    edit_ends(source, n, extra, candidates, scored);
                for (auto& entry : candidates) {
                    observe(entry.seq, entry.energy, "continuation");
                    keep(elite, entry, 48);
                    if (d < 0) keep(left, entry, 16);
                    if (d > 0) keep(right, entry, 16);
                }
            }
        }
        if (elite.empty()) throw std::runtime_error("No seeds for target");
        initial = best;
    }

    Candidate tabu(Seq seq, int steps, bool mirrored) {
        State state(seq);
        Candidate result{state.energy, std::move(seq), target.length};
        std::array<int, Limit> until{};
        observe(state.seq, state.energy, "crossover");
        const int center = (state.n - 1 + int(rng() & 1)) / 2;
        const int moves = mirrored ? center + 1 + int(state.n % 2 == 0 && center * 2 < state.n - 1) : state.n;
        const auto partner = [&](int i) {
            const int j = 2 * center - i;
            return mirrored && i < j && j < state.n ? j : -1;
        };
        for (int step = 0; step < steps; ++step) {
            int move = -1, delta = INT_MAX;
            const int first = int(rng() % moves);
            for (int j = 0; j < moves; ++j) {
                int i = first + j;
                if (i >= moves) i -= moves;
                // When the mirror center is left of the midpoint, the extra move
                // is the unpaired rightmost spin, not the next indexed spin.
                const int position = mirrored && i > center ? state.n - 1 : i;
                const int other = partner(position);
                const int cost = other < 0 ? state.delta(position) : state.pair_delta(position, other);
                observe_move(state, position, other, cost, mirrored ? "mirror_tabu" : "tabu");
                if (cost < delta && (step >= until[i] || state.energy + cost < result.energy)) {
                    move = i;
                    delta = cost;
                }
            }
            if (move < 0) break;
            const int tenure = (cycles % 4 == 0) ? 13 + int(rng() % 32) : 3 + int(rng() % 15);
            until[move] = step + tenure;
            const int position = mirrored && move > center ? state.n - 1 : move;
            const int other = partner(position);
            const int first_delta = other < 0 ? delta : state.delta(position);
            state.flip(position, first_delta);
            if (other >= 0) state.flip(other, delta - first_delta);
            ++iterations;
            observe(state.seq, state.energy, mirrored ? "mirror_tabu" : "tabu");
            if (state.energy < result.energy) result = {state.energy, state.seq, target.length};
        }
        return result;
    }

    Candidate restricted_polish(const Candidate& entry) {
        State state(entry.seq);
        std::vector<std::array<short, Limit>> changes(state.n);
        std::vector<int> single(state.n), order(state.n);
        for (int i = 0; i < state.n; ++i) {
            order[i] = i;
            single[i] = state.delta(i);
        }
        constexpr int width = 72;
        std::partial_sort(order.begin(), order.begin() + width, order.end(),
                          [&](int a, int b) { return single[a] < single[b]; });
        order.resize(width);
        for (int i = 0; i < 16; ++i) {
            order.push_back(i);
            order.push_back(state.n - 1 - i);
        }
        std::sort(order.begin(), order.end());
        order.erase(std::unique(order.begin(), order.end()), order.end());
        const int count = int(order.size());
        std::vector<int> pair_cross(count * count);
        for (int i : order) state.changes(i, changes[i].data());
        for (int a = 0; a < count; ++a) for (int b = a + 1; b < count; ++b) {
            auto dot = _mm256_setzero_si256();
            for (int k = 0; k < state.padded; k += 16)
                dot = _mm256_add_epi32(dot, _mm256_madd_epi16(load(changes[order[a]].data() + k),
                                                           load(changes[order[b]].data() + k)));
            pair_cross[a * count + b] = 8 * sum_lanes(dot);
        }
        Candidate best = entry;
        for (int a = 0; a < count; ++a) for (int b = a + 1; b < count; ++b) {
            const int i = order[a], j = order[b];
            const int base = state.energy + single[i] + single[j] + pair_cross[a * count + b];
            for (int c = b + 1; c < count; ++c) {
                const int k = order[c];
                int cost = base + single[k] + pair_cross[a * count + c] + pair_cross[b * count + c];
                const int d1 = j - i - 1, d2 = k - j - 1, d3 = k - i - 1;
                const int t1 = 2 * state.spin(i) * state.spin(j);
                const int t2 = 2 * state.spin(j) * state.spin(k);
                const int t3 = 2 * state.spin(i) * state.spin(k);
                auto correction = [&](int lag, int t) {
                    return 4 * t * (state.corr[lag] + 2 * (changes[i][lag] + changes[j][lag] +
                                                          changes[k][lag]) + t);
                };
                cost += correction(d3, t3);
                if (d1 == d2) cost += correction(d1, t1 + t2);
                else cost += correction(d1, t1) + correction(d2, t2);
                if (cost >= best.energy && cost >= target.baseline) continue;
                Seq seq = state.seq;
                seq[i] ^= 1;
                seq[j] ^= 1;
                seq[k] ^= 1;
                observe(seq, cost, "three_flip");
                if (cost < best.energy) best = {cost, std::move(seq), target.length};
            }
        }
        return best;
    }

    Candidate polish(const Candidate& entry, bool exhaustive) {
        State state(entry.seq);
        std::vector<std::array<short, Limit>> changes(state.n);
        std::vector<int> single(state.n);
        std::vector<int> order(state.n);
        for (int round = 0; round < 12; ++round) {
            int delta = 0, a = -1, b = -1;
            for (int i = 0; i < state.n; ++i) {
                single[i] = state.delta(i);
                observe_move(state, i, -1, single[i], "one_flip");
                if (single[i] < delta) {
                    a = i;
                    delta = single[i];
                }
                order[i] = i;
            }
            if (a < 0) {
                const int width = exhaustive ? state.n : std::min(state.n, 72);
                std::partial_sort(order.begin(), order.begin() + width, order.end(),
                                  [&](int x, int y) { return single[x] < single[y]; });
                for (int i = 0; i < width; ++i)
                    state.changes(order[i], changes[order[i]].data());
                for (int i = 0; i < width; ++i) for (int j = i + 1; j < width; ++j) {
                    const int x = std::min(order[i], order[j]), y = std::max(order[i], order[j]);
                    const int cost = state.pair_delta(x, y, single[x] + single[y],
                                                      changes[x].data(), changes[y].data());
                    observe_move(state, x, y, cost, "two_flip");
                    if (cost < delta) {
                        a = x;
                        b = y;
                        delta = cost;
                    }
                }
            }
            if (a < 0) break;
            state.flip(a, single[a]);
            if (b >= 0) state.flip(b, delta - single[a]);
            observe(state.seq, state.energy, b < 0 ? "one_flip" : "two_flip");
        }
        return {state.energy, state.seq, target.length};
    }

    Seq child() {
        auto select = [&](const std::vector<Candidate>& pool, size_t width) -> const Seq& {
            const auto& p = pool.empty() ? elite : pool;
            return p[rng() % std::min(width, p.size())].seq;
        };
        Seq seq = select(elite, cycles % 4 == 0 ? elite.size() : 10);
        if (cycles % 4 != 1) seq = crossover(seq, select(left, left.size() + 5),
                                             select(right, right.size() + 5), rng);
        const int variation = cycles % 6;
        for (int i = 0; i < variation; ++i) {
            int position = int(rng() % seq.size());
            if (cycles % 3 == 0) {
                position = int(rng() % 32);
                if (rng() & 1) position = int(seq.size()) - 1 - position;
            }
            seq[position] ^= 1;
        }
        return seq;
    }

    void run(double seconds) {
        const auto start = Clock::now();
        add_seeds();
        const auto seed_pool = elite;
        for (size_t i = 0; i < seed_pool.size(); ++i) {
            auto entry = polish(seed_pool[i], i < 20);
            if (i < 20) entry = polish(restricted_polish(entry), true);
            keep(elite, std::move(entry), 48);
        }
        do {
            const int budget = cycles % 5 == 0 ? 900 : (cycles % 3 == 0 ? 280 : 90);
            auto entry = tabu(child(), budget, cycles % 3 == 1);
            entry = polish(entry, cycles % 7 == 0);
            if (cycles % 11 == 0) entry = restricted_polish(entry);
            keep(elite, std::move(entry), 48);
            ++cycles;
        } while (std::chrono::duration<double>(Clock::now() - start).count() < seconds);
        #pragma omp critical(output_file)
        {
            std::printf("DONE L=%d baseline=%d initial=%d best=%d left=%zu right=%zu cycles=%d tabu_moves=%lld records=%zu\n",
                        target.length, target.baseline, initial, best, left.size(), right.size(), cycles,
                        iterations, emitted.size());
            std::fflush(stdout);
        }
    }
};

int selftest() {
    int failures = 0;
    #pragma omp parallel for reduction(+:failures) schedule(static)
    for (int task = 0; task < 12; ++task) {
        const int lengths[] = {63, 64, 65, 121, 200, 449, 450, 451, 458, 513, 527, 576};
        Rng rng(0x1ab5000 + task);
        Seq seq(lengths[task], '0');
        for (char& bit : seq) bit += char(rng() & 1);
        if (task % 3 == 2 && seq.size() % 2 == 1)
            seq = from_half(seq.substr(0, seq.size() / 2 + 1));
        State s(seq);
        int mismatches = 0;
        for (int test = 0; test < 450; ++test) {
            const int a = int(rng() % (s.n - 1));
            const int b = a + 1 + int(rng() % (s.n - a - 1));
            const int first = s.delta(a), second = s.delta(b);
            short ra[Limit]{}, rb[Limit]{};
            s.changes(a, ra);
            s.changes(b, rb);
            const int pair = s.pair_delta(a, b, first + second, ra, rb);
            if (s.pair_delta(a, b) != pair) ++mismatches;
            Seq expected = s.seq;
            expected[a] ^= 1;
            if (s.energy + first != scalar_energy(expected)) ++mismatches;
            expected[b] ^= 1;
            if (s.energy + pair != scalar_energy(expected)) ++mismatches;
            s.flip(a, first);
            if (test % 2 == 0) {
                if (s.delta(b) != pair - first) ++mismatches;
                s.flip(b, pair - first);
            }
            short checked[Limit]{};
            if (packed_energy(s.seq, checked) != s.energy || !std::equal(checked, checked + Limit, s.corr))
                ++mismatches;
        }
        failures += mismatches;
    }
    if (!skew("1111100110101") || packed_energy("1111100110101") != 6) ++failures;
    std::printf("SELFTEST %s (%d mismatches; 5,400 single and 5,400 double flips)\n",
                failures ? "FAIL" : "PASS", failures);
    return failures != 0;
}

int main(int argc, char** argv) {
    omp_set_dynamic(0);
    omp_set_num_threads(4);
    if (argc == 2 && Seq(argv[1]) == "--selftest") return selftest();
    if (argc != 6) {
        std::fprintf(stderr, "Usage: midlength_mts.exe seeds.tsv targets.tsv output.tsv seconds_per_length rng_seed\n");
        return 2;
    }
    try {
        const double seconds = std::stod(argv[4]);
        if (!std::isfinite(seconds) || seconds < 0) throw std::runtime_error("Invalid duration");
        const auto seed = std::stoull(argv[5]);
        std::ifstream seeds(argv[1]), targets_file(argv[2]);
        if (!seeds || !targets_file) throw std::runtime_error("Cannot open seed or target input");
        std::vector<std::vector<Candidate>> sources(Limit + 1);
        std::string line;
        while (std::getline(seeds, line)) {
            if (line.empty() || line[0] == '#') continue;
            int length, energy;
            Seq seq;
            std::istringstream row(line);
            if (!(row >> length >> energy >> seq) || length < 5 || length > Limit ||
                int(seq.size()) != length || seq.find_first_not_of("01") != Seq::npos ||
                packed_energy(seq) != energy)
                throw std::runtime_error("Invalid seed row");
            keep(sources[length], {energy, std::move(seq), length}, 12);
        }
        std::vector<Target> targets;
        Target t{};
        std::set<int> seen;
        while (std::getline(targets_file, line)) {
            if (line.empty() || line[0] == '#') continue;
            std::istringstream row(line);
            if (!(row >> t.length >> t.baseline) || t.length < 121 || t.length > Limit - 8 ||
                t.baseline <= 0 || !seen.insert(t.length).second || sources[t.length].empty())
                throw std::runtime_error("Invalid target row or missing seeds");
            targets.push_back(t);
        }
        if (targets.empty()) throw std::runtime_error("No search targets");
        std::ofstream output(argv[3], std::ios::app);
        if (!output) throw std::runtime_error("Cannot open output");
        if (output.tellp() == 0) output << "# L\tE\tF\tstrict_baseline_E\tmethod\tseq01\n" << std::flush;
        int errors = 0;
        #pragma omp parallel for schedule(dynamic, 1)
        for (int i = 0; i < int(targets.size()); ++i) {
            Search search(targets[i], sources, output, errors, seed);
            search.run(seconds);
        }
        return errors != 0;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "%s\n", error.what());
        return 2;
    }
}
