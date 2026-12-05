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
#include <numeric>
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

constexpr int First = 195, Last = 455, Low = 200, High = 449;
using Pool = std::vector<Candidate>;
using Archive = std::array<Pool, Last + 1>;

Seq canonical(const Seq& seq) {
    Seq result = seq;
    for (int mode = 0; mode < 4; ++mode) {
        Seq variant = equivalent(seq, mode & 1, mode & 2, false);
        if (variant.front() == '1') for (char& bit : variant) bit ^= 1;
        result = std::min(result, variant);
    }
    return result;
}

void admit(Pool& pool, Candidate entry, size_t width) {
    if (pool.size() == width && entry.energy >= pool.back().energy) return;
    entry.seq = canonical(entry.seq);
    keep(pool, std::move(entry), width);
}

template<class Add>
void blocks(const Candidate& source, int n, Add add) {
    const int m = int(source.seq.size()), d = n - m;
    if (d < 0) {
        for (int i = 0; i <= n; ++i) {
            Seq seq = source.seq;
            seq.erase(i, -d);
            add(seq, packed_energy(seq));
        }
    } else {
        for (int i = 0; i <= m; ++i) {
            Seq seq = source.seq;
            seq.insert(i, d, '0');
            for (int pattern = 0; pattern < (1 << d); ++pattern) {
                for (int j = 0; j < d; ++j) seq[i + j] = char('0' + ((pattern >> j) & 1));
                add(seq, packed_energy(seq));
            }
        }
    }
}

Candidate descend(const Candidate& entry, bool pairs) {
    State s(entry.seq);
    std::vector<std::array<short, Limit>> change(pairs ? s.n : 0);
    std::array<int, Limit> single{};
    for (;;) {
        int a = -1, b = -1, delta = 0;
        for (int i = 0; i < s.n; ++i) {
            single[i] = s.delta(i);
            if (single[i] < delta) {
                a = i;
                delta = single[i];
            }
        }
        if (a < 0 && pairs) {
            for (int i = 0; i < s.n; ++i) s.changes(i, change[i].data());
            for (int i = 0; i < s.n; ++i) for (int j = i + 1; j < s.n; ++j) {
                const int cost = s.pair_delta(i, j, single[i] + single[j],
                                              change[i].data(), change[j].data());
                if (cost < delta) {
                    a = i;
                    b = j;
                    delta = cost;
                }
            }
        }
        if (a < 0) return {s.energy, std::move(s.seq), entry.origin};
        s.flip(a, single[a]);
        if (b >= 0) s.flip(b, delta - single[a]);
    }
}

Candidate slide_walls(const Candidate& entry) {
    Candidate best = entry;
    const int n = int(entry.seq.size());
    for (bool alternate : {false, true}) {
        const Seq original = equivalent(entry.seq, false, alternate, false);
        for (int wall = 1; wall < n; ++wall) {
            if (original[wall - 1] == original[wall]) continue;
            for (int direction : {-1, 1}) {
                const int start = wall - (direction < 0);
                const char from = original[start];
                State moved(original);
                for (int i = start; i >= 0 && i < n && original[i] == from; i += direction) {
                    moved.flip(i, moved.delta(i));
                    if (moved.energy < best.energy) {
                        best = {moved.energy, equivalent(moved.seq, false, alternate, false),
                                entry.origin};
                    }
                }
            }
        }
    }
    return best;
}

Candidate elastic(const Candidate& entry, Rng& rng, int pivots) {
    Candidate best = entry;
    const int n = int(entry.seq.size());
    std::vector<int> order(n);
    std::iota(order.begin(), order.end(), 0);
    if (pivots < n) std::shuffle(order.begin(), order.end(), rng);
    order.resize(std::min(pivots, n));
    for (int removed : order) {
        for (char bit : {'0', '1'}) {
            for (int direction : {-1, 1}) {
                State moved(entry.seq);
                if (moved.seq[removed] != bit) moved.flip(removed, moved.delta(removed));
                for (int i = removed + direction; i >= 0 && i < n; i += direction) {
                    const int previous = i - direction;
                    // Sliding the reinserted bit past an unequal neighbor swaps the two spins.
                    if (moved.seq[i] == moved.seq[previous]) continue;
                    const int cost = moved.pair_delta(std::min(i, previous), std::max(i, previous));
                    const int first = moved.delta(previous);
                    moved.flip(previous, first);
                    moved.flip(i, cost - first);
                    if (moved.energy < best.energy) best = {moved.energy, moved.seq, entry.origin};
                }
            }
        }
    }
    return best;
}

Candidate tabu(const Candidate& entry, Rng& rng, int steps, int aspiration) {
    State s(entry.seq);
    Candidate best = entry;
    std::array<int, Limit> until{};
    std::uniform_int_distribution<int> tenure(s.n / 12, s.n / 5);
    for (int step = 1; step <= steps; ++step) {
        const int offset = int(rng() % s.n);
        int move = -1, cost = INT_MAX;
        for (int j = 0; j < s.n; ++j) {
            int i = offset + j;
            if (i >= s.n) i -= s.n;
            const int delta = s.delta(i);
            if (delta < cost && (step >= until[i] || s.energy + delta < std::min(aspiration, best.energy))) {
                move = i;
                cost = delta;
            }
        }
        if (move < 0) throw std::logic_error("Tabu tenure exceeds eligible moves");
        s.flip(move, cost);
        until[move] = step + 1 + tenure(rng);
        if (s.energy < best.energy) best = {s.energy, s.seq, entry.origin};
    }
    return best;
}

Candidate mirror_walk(Candidate entry, int center, Rng& rng, int steps) {
    State s(entry.seq);
    std::vector<std::pair<int, int>> variables;
    for (int i = 0; i < s.n; ++i) {
        const int j = 2 * center - i;
        if (i < j && j < s.n) variables.emplace_back(i, j);
        else if (j < 0 || j >= s.n || i == j) variables.emplace_back(i, -1);
    }
    const int size = int(variables.size());
    std::vector<int> until(size, -1);
    std::uniform_int_distribution<int> tenure(size / 12, size / 5);
    for (int step = 0; step < steps; ++step) {
        const int offset = int(rng() % size);
        int move = -1, best = INT_MAX;
        for (int k = 0; k < size; ++k) {
            const int j = (offset + k) % size;
            const auto [a, b] = variables[j];
            const int delta = b < 0 ? s.delta(a) : s.pair_delta(a, b);
            if (delta < best && (step >= until[j] || s.energy + delta < entry.energy)) {
                move = j;
                best = delta;
            }
        }
        if (move < 0) throw std::logic_error("No eligible mirror move");
        const auto [a, b] = variables[move];
        const int first = b < 0 ? best : s.delta(a);
        s.flip(a, first);
        if (b >= 0) s.flip(b, best - first);
        until[move] = step + 1 + tenure(rng);
        if (s.energy < entry.energy) entry = {s.energy, s.seq, entry.origin};
    }
    return entry;
}

Candidate three_flip(const Candidate& entry) {
    const State s(entry.seq);
    constexpr int width = 64;
    std::vector<int> order(s.n), costs(s.n);
    std::iota(order.begin(), order.end(), 0);
    for (int i : order) costs[i] = s.delta(i);
    std::partial_sort(order.begin(), order.begin() + width, order.end(),
                      [&](int a, int b) { return costs[a] < costs[b]; });
    order.resize(width);
    std::sort(order.begin(), order.end());
    std::array<std::array<short, Limit>, width> changes{};
    std::array<std::array<int, width>, width> cross{};
    for (int i = 0; i < width; ++i) s.changes(order[i], changes[i].data());
    for (int a = 0; a < width; ++a) for (int b = a + 1; b < width; ++b) {
        auto dot = _mm256_setzero_si256();
        for (int k = 0; k < s.padded; k += 16) {
            dot = _mm256_add_epi32(dot, _mm256_madd_epi16(load(changes[a].data() + k),
                                                       load(changes[b].data() + k)));
        }
        cross[a][b] = 8 * sum_lanes(dot);
    }
    Candidate best = entry;
    for (int a = 0; a < width; ++a) for (int b = a + 1; b < width; ++b) {
        const int i = order[a], j = order[b];
        const int base = entry.energy + costs[i] + costs[j] + cross[a][b];
        const int d1 = j - i - 1, t1 = 2 * s.spin(i) * s.spin(j);
        for (int c = b + 1; c < width; ++c) {
            const int k = order[c];
            const int d2 = k - j - 1, d3 = k - i - 1;
            const int t2 = 2 * s.spin(j) * s.spin(k), t3 = 2 * s.spin(i) * s.spin(k);
            auto fix = [&](int lag, int t) {
                return 4 * t * (s.corr[lag] + 2 * (changes[a][lag] + changes[b][lag]
                                                  + changes[c][lag]) + t);
            };
            int e = base + costs[k] + cross[a][c] + cross[b][c] + fix(d3, t3);
            e += d1 == d2 ? fix(d1, t1 + t2) : fix(d1, t1) + fix(d2, t2);
            if (e < best.energy) {
                best = {e, entry.seq, entry.origin};
                for (int pos : {i, j, k}) best.seq[pos] ^= 1;
            }
        }
    }
    return best;
}

template<class Observe>
void retarget_ends(const Candidate& parent, int n, Observe observe) {
    const Seq& seq = parent.seq;
    const int gap = n - int(seq.size());
    for (int left = std::min(0, gap) - 6; left <= std::max(0, gap) + 6; ++left) {
        const int right = gap - left;
        const int from = std::max(0, -left);
        const int count = int(seq.size()) - from - std::max(0, -right);
        const Seq core = seq.substr(from, count);
        for (int period = 0; period < 4; ++period) {
            Seq child(std::max(0, left), core.front());
            if (period & 1) for (int i = left - 1; i >= 0; i -= 2) child[i] ^= 1;
            child += core;
            for (int i = 0; i < right; ++i) {
                child += char(core.back() ^ ((period & 2) && i % 2 == 0));
            }
            observe(child, packed_energy(child));
        }
    }
}

struct Search {
    int n, baseline, incumbent, rounds = 0;
    Rng rng;
    std::ofstream& output;
    Pool elite, left, right;

    Search(int length, int ref, int old, unsigned long long seed, std::ofstream& file)
        : n(length), baseline(ref), incumbent(old), rng(seed + length), output(file) {}

    void record(const Candidate& c, const char* method) {
        if (c.energy >= incumbent || c.energy >= baseline) return;
        if (int(c.seq.size()) != n || scalar_energy(c.seq) != c.energy) std::abort();
        #pragma omp critical(mid_sweep_output)
        {
            output << n << '\t' << c.energy << '\t' << method << '\t' << c.seq << '\n'
                   << std::flush;
            if (!output) std::abort();
            std::printf("RECORD L=%d E=%d F=%.8f %s\n", n, c.energy, n * n / (2.0 * c.energy), method);
            std::fflush(stdout);
        }
        incumbent = c.energy;
    }

    void accept(Candidate entry, const char* method) {
        record(entry, method);
        admit(elite, std::move(entry), 24);
    }

    void continue_from(const Candidate& parent, bool initial) {
        const int d = n - int(parent.seq.size());
        auto observed = [&](const Seq& seq, int e) {
            if (e < incumbent && e < baseline) record({e, seq, parent.origin}, "continuation");
        };
        Pool entries;
        for (bool alternate : {false, true}) {
            const Candidate source{parent.energy, equivalent(parent.seq, false, alternate, false),
                                   int(parent.seq.size())};
            for (auto& c : continuation(source, n, observed)) keep(entries, std::move(c), 12);
            if (std::abs(d) > 1) {
                blocks(source, n, [&](const Seq& seq, int e) {
                    observed(seq, e);
                    keep(entries, {e, seq, source.origin}, 12);
                });
            }
            if (initial && std::abs(d) <= 2) {
                Pool endpoints;
                edit_ends(source, n, 1, endpoints, observed);
                for (auto& c : endpoints) keep(entries, std::move(c), 12);
            }
        }
        for (auto& c : entries) {
            if (std::abs(d) <= 2) admit(d > 0 ? left : right, c, 16);
            accept(std::move(c), "continuation");
        }
    }

    void bootstrap(const Archive& sources) {
        for (const auto& c : sources[n]) accept(c, "input_seed");
        for (int d : {-1, 1, -2, 2, -3, 3, -4, 4, -5, 5}) {
            const auto& neighbors = sources[n + d];
            for (size_t i = 0; i < neighbors.size(); ++i) {
                const auto& parent = neighbors[i];
                if (i >= 3 && parent.energy > neighbors.front().energy) break;
                if (std::abs(d) <= 3) {
                    continue_from(parent, true);
                } else {
                    Pool entries;
                    edit_ends(parent, n, 0, entries, [&](const Seq& seq, int e) {
                        if (e < incumbent && e < baseline) record({e, seq, n + d}, "endpoint_edit");
                    });
                    for (auto& c : entries) accept(std::move(c), "endpoint_edit");
                }
            }
        }
        if (elite.empty() || left.empty() || right.empty()) std::abort();
        const Pool start = elite;
        for (size_t i = 0; i < std::min<size_t>(start.size(), 8); ++i) {
            accept(descend(start[i], i < 3), "initial_descent");
        }
        local_moves(n);
        explore(2);
    }

    void local_moves(int pivots) {
        for (int pass = 0; pass < 3; ++pass) {
            const Candidate previous = elite.front();
            const Candidate slide = slide_walls(previous);
            const Candidate shift = elastic(slide, rng, pass == 0 ? pivots : std::min(pivots, 24));
            if (shift.energy >= previous.energy) break;
            record(slide, "wall_slide");
            record(shift, "elastic_shift");
            accept(descend(shift, true), "structural_descent");
        }
    }

    void wide(const Archive& sources) {
        const int first = std::max(First, n - 42), last = std::min(Last, n + 42);
        Pool candidates;
        for (int len = first; len <= last; ++len) {
            if (len == n) continue;
            const Pool& parent_pool = sources[len];
            const size_t count = std::abs(len - n) < 10 ? 4 : 2;
            for (size_t i = 0; i < std::min(count, parent_pool.size()); ++i) {
                retarget_ends(parent_pool[i], n, [&](const Seq& seq, int e) {
                    if (e < incumbent && e < baseline) record({e, seq, len}, "wide_endpoint");
                    if (e < elite.front().energy + 8 * n) admit(candidates, {e, seq, len}, 36);
                });
            }
        }
        for (size_t i = 0; i < candidates.size(); ++i) {
            const Candidate& entry = candidates[i];
            const bool pairs = i < 16 || entry.energy <= elite.front().energy + 2 * n;
            Candidate c = descend(entry, pairs);
            if (i < 8) {
                const Candidate triple = three_flip(c);
                if (triple.energy < c.energy) c = descend(triple, true);
            }
            if (entry.origin != n) admit(entry.origin < n ? left : right, c, 16);
            accept(std::move(c), "wide_descent");
        }
        deep(0);
    }

    void deep(int wave) {
        const Pool top = elite;
        const size_t size = std::min<size_t>(top.size(), wave == 0 ? 10 : 4);
        for (size_t i = 0; i < size; ++i) {
            const auto& c = top[(i + 3 * wave) % top.size()];
            const Candidate slide = slide_walls(c);
            Candidate shifted = elastic(slide, rng, wave == 0 && i == 0 ? n : 40);
            shifted = descend(shifted, true);
            accept(shifted, "extended_elastic");
            const Candidate triple = three_flip(shifted);
            if (triple.energy < shifted.energy) accept(descend(triple, true), "three_flip");
        }
        for (int trial = 0; trial < 8; ++trial) {
            const Candidate& anchor = top[rng() % std::min<size_t>(top.size(), 12)];
            Seq child = anchor.seq;
            const int width = 2 + int(rng() % 7);
            int a = int(rng() % (n - width + 1)), b = int(rng() % (n - width + 1));
            if (trial % 2 == 0) {
                const int end_width = std::min(70, n / 3);
                a = int(rng() % end_width);
                b = n - width - int(rng() % end_width);
            }
            const Seq block = child.substr(a, width);
            child.erase(a, width);
            child.insert(b, block);
            Candidate candidate{packed_energy(child), std::move(child), anchor.origin};
            candidate = tabu(candidate, rng, 48 + int(rng() % 96), incumbent);
            candidate = descend(candidate, true);
            accept(std::move(candidate), "block_transfer");
        }
    }

    void mirror(int wave) {
        const Pool top = elite;
        const int rounds_here = wave == 0 ? 20 : 12;
        for (int trial = 0; trial < rounds_here; ++trial) {
            const Pool& pool = trial % 5 == 0 ? left : (trial % 5 == 1 ? right : top);
            const Candidate& anchor = pool[wave == 0 && trial < 6 ? 0 : rng() % pool.size()];
            const int low = (n - 1) / 2, high = n / 2;
            const int center = trial % 3 == 0 ? low - 1 : (trial % 3 == 1 ? high + 1 : low + int(rng() % (high - low + 1)));
            Candidate entry = anchor;
            if (trial % 4 != 3) {
                int violations = 0;
                const bool take_left = trial % 2 == 0;
                for (int d = 1; d <= std::min(center, n - 1 - center); ++d) {
                    const int from = center + (take_left ? -d : d);
                    const int to = 2 * center - from;
                    const char spin = char(entry.seq[from] ^ (d % 2));
                    if (entry.seq[to] != spin) {
                        entry.seq[to] = spin;
                        ++violations;
                    }
                }
                if (violations > n / 13) entry = anchor;
                else entry.energy = packed_energy(entry.seq);
            }
            entry = mirror_walk(std::move(entry), center, rng, trial % 6 == 0 ? 280 : 100);
            record(entry, "mirrored_tabu");
            entry = descend(entry, trial % 3 == 0 || entry.energy <= elite.front().energy + n);
            accept(std::move(entry), "mirrored_descent");
        }
    }

    void explore(int trials) {
        auto select = [&](const Pool& pool, size_t width) -> const Seq& {
            return pool[rng() % std::min(width, pool.size())].seq;
        };
        for (int trial = 0; trial < trials; ++trial, ++rounds) {
            const Seq& anchor = select(elite, rounds % 5 == 0 ? 24 : 8);
            Seq child = rounds % 3 == 2 ? anchor : crossover(anchor, select(left, 16), select(right, 16), rng);
            if (rounds % 4 == 3) {
                const int edits = 2 + int(rng() % 7);
                for (int i = 0; i < edits; ++i) child[rng() % n] ^= 1;
            }
            Candidate entry{packed_energy(child), std::move(child), n};
            accept(entry, "crossover");
            entry = tabu(entry, rng, rounds % 5 == 0 ? 240 : 96, incumbent);
            record(entry, "tabu");
            entry = descend(entry, rounds % 3 == 0 || entry.energy < elite.front().energy + 80);
            accept(entry, "memetic_descent");
        }
    }
};

int selftest() {
    int failures = 0;
    #pragma omp parallel for reduction(+:failures)
    for (int trial = 0; trial < 24; ++trial) {
        Rng rng(548719 + trial);
        const int n = First + trial * 11;
        Seq seq(n, '0');
        for (char& bit : seq) bit ^= char(rng() & 1);
        State state(seq);
        for (int i = 0; i < 100; ++i) {
            const int a = int(rng() % (n - 1)), b = a + 1 + int(rng() % (n - a - 1));
            const int first = state.delta(a);
            const int pair = state.pair_delta(a, b);
            short ra[Limit]{}, rb[Limit]{};
            state.changes(a, ra);
            state.changes(b, rb);
            failures += pair != state.pair_delta(a, b, first + state.delta(b), ra, rb);
            state.flip(a, first);
            failures += scalar_energy(state.seq) != state.energy;
            state.flip(b, pair - first);
            failures += scalar_energy(state.seq) != state.energy;
        }
        const Candidate entry{state.energy, state.seq, n};
        for (const auto& c : {elastic(entry, rng, 24), slide_walls(entry), descend(entry, true),
                              tabu(entry, rng, 48, entry.energy), three_flip(entry),
                              mirror_walk(entry, n / 2 - 1, rng, 48)}) {
            failures += scalar_energy(c.seq) != c.energy || c.energy > entry.energy;
        }
        failures += scalar_energy(canonical(seq)) != scalar_energy(seq);
    }
    std::printf("SELFTEST %s (%d discrepancies)\n", failures ? "FAIL" : "PASS", failures);
    return failures != 0;
}

template<class Read>
void read_rows(const char* filename, Read read) {
    std::ifstream file(filename);
    if (!file) throw std::runtime_error(std::string("Cannot open ") + filename);
    for (std::string line; std::getline(file, line);) {
        if (line.empty() || line[0] == '#') continue;
        std::istringstream row(line);
        read(row);
    }
}

int main(int argc, char** argv) try {
    omp_set_dynamic(0);
    omp_set_num_threads(8);
    if (argc == 2 && Seq(argv[1]) == "--selftest") return selftest();
    const bool mirror = argc == 8 && Seq(argv[7]) == "--mirror";
    const bool wide = argc == 8 && Seq(argv[7]) == "--wide";
    if (argc != 7 && !wide && !mirror) {
        std::fprintf(stderr, "Usage: mid_sweep.exe seeds.tsv baseline.tsv prior_v10.tsv trace.tsv seconds seed [--wide|--mirror]\n");
        return 2;
    }
    const double seconds = std::stod(argv[5]);
    const auto seed = std::stoull(argv[6]);
    if (!std::isfinite(seconds) || seconds < 0) throw std::runtime_error("Invalid duration");
    const auto started = Clock::now();
    auto remaining = [&]() {
        return seconds - std::chrono::duration<double>(Clock::now() - started).count();
    };
    Archive sources;
    read_rows(argv[1], [&](std::istream& row) {
        int n, e;
        Seq seq;
        if (!(row >> n >> e >> seq) || n < First || n > Last || int(seq.size()) != n ||
            seq.find_first_not_of("01") != Seq::npos || packed_energy(seq) != e)
            throw std::runtime_error("Invalid seed");
        sources[n].push_back({e, std::move(seq), n});
    });
    for (int n = First; n <= Last; ++n) {
        auto& entries = sources[n];
        if (entries.empty()) throw std::runtime_error("Missing sources at L=" + std::to_string(n));
        std::sort(entries.begin(), entries.end(), [](const Candidate& a, const Candidate& b) {
            return a.energy < b.energy;
        });
    }
    std::array<int, Last + 1> baseline{}, prior{};
    read_rows(argv[2], [&](std::istream& row) {
        int n, e;
        if (!(row >> n >> e) || n < Low || n > High || e <= 0 || baseline[n] != 0)
            throw std::runtime_error("Invalid baseline");
        baseline[n] = e;
    });
    read_rows(argv[3], [&](std::istream& row) {
        int n, e;
        if (!(row >> n >> e) || n < Low || n > High || e <= 0 || prior[n] != 0)
            throw std::runtime_error("Invalid v1.0.0 incumbent");
        prior[n] = e;
    });
    std::ofstream output(argv[4]);
    if (!output) throw std::runtime_error("Cannot open trace output");
    output << "# L\tE\tmethod\tseq01\n" << std::flush;
    std::vector<Search> work;
    std::vector<int> order;
    for (int n = Low; n <= High; ++n) {
        if (!baseline[n]) throw std::runtime_error("Missing baseline at L=" + std::to_string(n));
        work.emplace_back(n, baseline[n], prior[n] ? std::min(prior[n], baseline[n]) : baseline[n],
                          seed, output);
        order.push_back(n - Low);
    }
    auto priority = [&](int index) {
        const int n = work[index].n;
        const double factor = n * n / (2.0 * baseline[n]);
        double neighbors = 0;
        for (int j : {-2, -1, 1, 2}) {
            const int k = std::clamp(n + j, Low, High);
            neighbors += k * k / (2.0 * baseline[k]);
        }
        return neighbors / 4 - factor + (prior[n] ? 0.30 : 0.0) + (n % 2 == 0 ? 0.20 : 0.0);
    };
    std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return priority(a) > priority(b); });
    std::printf("BOOTSTRAP %zu lengths using %d OpenMP threads\n", work.size(), omp_get_max_threads());
    std::fflush(stdout);
    #pragma omp parallel for schedule(dynamic, 1)
    for (int i = 0; i < int(order.size()); ++i) work[order[i]].bootstrap(sources);
    std::printf("BOOTSTRAP COMPLETE elapsed=%.1f\n", seconds - remaining());
    std::fflush(stdout);
    if (wide) {
        #pragma omp parallel for schedule(dynamic, 1)
        for (int i = 0; i < int(order.size()); ++i) work[order[i]].wide(sources);
        std::printf("WIDE COMPLETE lengths=%zu elapsed=%.1f\n", work.size(), seconds - remaining());
        std::fflush(stdout);
    }
    Archive snapshot;
    int wave = 0;
    for (; remaining() > 0; ++wave) {
        for (int n = First; n <= Last; ++n) {
            const Pool& pool = n >= Low && n <= High ? work[n - Low].elite : sources[n];
            snapshot[n].assign(pool.begin(), pool.begin() + std::min<size_t>(2, pool.size()));
        }
        int completed = 0;
        #pragma omp parallel for schedule(dynamic, 1) reduction(+:completed)
        for (int i = 0; i < int(order.size()); ++i) {
            if (remaining() <= 0) continue;
            Search& search = work[order[i]];
            const bool propagate = mirror ? wave % 4 == 1
                : wide ? wave % 5 == 0 : wave < 3 || wave % 3 == 0;
            if (propagate) {
                for (int d : {-1, 1, -2, 2, -3, 3}) {
                    const auto& pool = snapshot[search.n + d];
                    search.continue_from(pool[wave % pool.size()], false);
                }
                const Pool top(search.elite.begin(), search.elite.begin() + std::min<size_t>(3, search.elite.size()));
                for (const auto& c : top) search.accept(descend(c, true), "wave_descent");
            }
            if (mirror) {
                search.mirror(wave);
            } else {
                if (wave % 2 == 0) search.local_moves(40);
                search.explore(6 + (search.n % 2 == 0 ? 3 : 0) + (prior[search.n] ? 4 : 0));
                if (wide) search.deep(wave + 1);
            }
            ++completed;
        }
        std::printf("WAVE %d complete lengths=%d elapsed=%.1f\n", wave + 1, completed,
                    seconds - remaining());
        std::fflush(stdout);
    }
    return 0;
} catch (const std::exception& error) {
    std::fprintf(stderr, "%s\n", error.what());
    return 2;
}

