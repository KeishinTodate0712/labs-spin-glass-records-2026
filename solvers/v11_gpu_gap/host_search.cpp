// Exact full-mode 1/2-flip descent and exhaustive one/two-edit continuation.
#include <algorithm>
#include <array>
#include <cstdlib>
#include <iomanip>
#include <immintrin.h>
#include <iostream>
#include <random>
#include <set>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace {
constexpr int capacity = 640;
using Hit = std::pair<int, std::string>;

struct State {
    int length;
    int energy = 0;
    std::array<int, 3 * capacity> forward{};
    std::array<int, 3 * capacity> backward{};
    std::array<int, capacity> corr{};

    explicit State(std::string_view bits) : length(static_cast<int>(bits.size())) {
        if (length < 2 || length >= capacity || bits.find_first_not_of("01") != bits.npos)
            throw std::runtime_error("Invalid seed sequence");
        for (int i = 0; i < length; ++i) {
            forward[capacity + i] = bits[i] == '1' ? 1 : -1;
            backward[capacity + length - 1 - i] = forward[capacity + i];
        }
        const int* s = forward.data() + capacity;
        for (int lag = 1; lag < length; ++lag) {
            int sum = 0;
            for (int i = 0; i < length - lag; ++i)
                sum += s[i] * s[i + lag];
            corr[lag] = sum;
            energy += sum * sum;
        }
    }

    int spin(int index) const { return forward[capacity + index]; }

    template <bool apply>
    int single_delta(int index) {
        int* right = forward.data() + capacity + index;
        int* left = backward.data() + capacity + length - 1 - index;
        const int factor = -2 * *right;
        int lag = 1;
        const __m256i multiplier = _mm256_set1_epi32(factor);
        __m256i subtotal = _mm256_setzero_si256();
        for (; lag + 7 < length; lag += 8) {
            auto load = [](const int* data) {
                return _mm256_loadu_si256(reinterpret_cast<const __m256i*>(data));
            };
            const auto changes = _mm256_mullo_epi32(multiplier, _mm256_add_epi32(load(right + lag), load(left + lag)));
            const auto before = load(corr.data() + lag);
            const auto after = _mm256_add_epi32(before, changes);
            subtotal = _mm256_add_epi32(subtotal, _mm256_mullo_epi32(changes, _mm256_add_epi32(before, after)));
            if constexpr (apply)
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(corr.data() + lag), after);
        }
        alignas(32) std::array<int, 8> sums;
        _mm256_store_si256(reinterpret_cast<__m256i*>(sums.data()), subtotal);
        int delta = 0;
        for (int value : sums) delta += value;
        for (; lag < length; ++lag) {
            const int change = factor * (right[lag] + left[lag]);
            delta += change * (2 * corr[lag] + change);
            if constexpr (apply) corr[lag] += change;
        }
        if constexpr (apply) {
            *right = -*right;
            *left = -*left;
            energy += delta;
        }
        return delta;
    }

    void set(int index, int value) {
        if (spin(index) != value) single_delta<true>(index);
    }

    std::string bits() const {
        std::string result(length, '0');
        for (int i = 0; i < length; ++i)
            if (spin(i) > 0) result[i] = '1';
        return result;
    }

    int convolution(int sum) const {
        const int lo = std::max(0, sum - length + 1);
        const int hi = std::min(length - 1, sum);
        const int* a = forward.data() + capacity + lo;
        const int* b = backward.data() + capacity + length - 1 - hi;
        int value = 0;
        for (int k = 0; k <= hi - lo; ++k)
            value += a[k] * b[k];
        return value;
    }

    int pair_delta(int a, int b, int delta_a, int delta_b, int conv) const {
        const int distance = b - a;
        const int product = spin(a) * spin(b);
        // The dot product of single-flip lag changes separates into the
        // same-direction autocorrelation and opposite-direction convolution.
        const int cross = 8 * product * (corr[distance] + conv - 2 * product);
        const int changed_lag = corr[distance]
            - 2 * spin(a) * (spin(a - distance) + spin(b))
            - 2 * spin(b) * (spin(a) + spin(b + distance));
        // The interaction of the two flipped spins was counted twice as a
        // change in this lag. Flipping both preserves their product.
        const int correction = 4 * product;
        return delta_a + delta_b + cross + correction * (2 * changed_lag + correction);
    }
};

void print(int energy, const std::string& bits) {
    const int length = static_cast<int>(bits.size());
    const int exact = State(bits).energy;
    if (exact != energy) throw std::runtime_error("Incremental host energy mismatch");
    std::cout << length << '\t' << energy << '\t' << std::setprecision(12)
              << length * length / (2.0 * energy) << '\t' << bits << '\n';
}

void polish(State& state) {
    const int length = state.length;
    std::array<int, capacity> deltas{};
    std::array<int, 2 * capacity> convolution{};
    while (true) {
        int first = -1;
        int second = -1;
        int best = 0;
        for (int i = 0; i < length; ++i) {
            deltas[i] = state.single_delta<false>(i);
            if (deltas[i] < best) {
                best = deltas[i];
                first = i;
            }
        }
        if (first < 0) {
            for (int sum = 1; sum < 2 * length - 2; ++sum)
                convolution[sum] = state.convolution(sum);
            for (int i = 0; i < length; ++i) {
                for (int j = i + 1; j < length; ++j) {
                    const int delta = state.pair_delta(i, j, deltas[i], deltas[j], convolution[i + j]);
                    if (delta < best) {
                        best = delta;
                        first = i;
                        second = j;
                    }
                }
            }
        }
        if (first < 0) return;
        const int before = state.energy;
        state.single_delta<true>(first);
        if (second >= 0) state.single_delta<true>(second);
        if (state.energy != before + best) throw std::runtime_error("Incorrect descent delta");
    }
}

struct Archive {
    int threshold;
    int width;
    std::set<Hit> hits;

    void offer(const State& state) {
        if (state.energy >= threshold && static_cast<int>(hits.size()) >= width &&
            state.energy > hits.rbegin()->first) return;
        hits.emplace(state.energy, state.bits());
        if (static_cast<int>(hits.size()) > width && hits.rbegin()->first >= threshold)
            hits.erase(std::prev(hits.end()));
    }
};

void scan_windows(const std::vector<int>& data, int length, Archive& archive) {
    const int rotations = static_cast<int>(data.size()) - length;
    const std::vector<int> reverse(data.rbegin(), data.rend());
    std::string bits(length, '0');
    for (int i = 0; i < length; ++i) if (data[i] > 0) bits[i] = '1';
    const State initial(bits);
    auto corr = initial.corr;
    int energy = initial.energy;
    for (int offset = 0; offset < rotations; ++offset) {
        const int* left = data.data() + offset;
        const int* right = reverse.data() + rotations - offset - 1;
        if (energy < archive.threshold || static_cast<int>(archive.hits.size()) < archive.width ||
            energy <= archive.hits.rbegin()->first) {
            for (int i = 0; i < length; ++i) bits[i] = left[i] > 0 ? '1' : '0';
            const State state(bits);
            if (state.energy != energy) throw std::runtime_error("Sliding-window energy mismatch");
            archive.offer(state);
        }
        const auto old_sign = _mm256_set1_epi32(left[0]);
        const auto new_sign = _mm256_set1_epi32(left[length]);
        auto subtotal = _mm256_setzero_si256();
        int lag = 1;
        for (; lag + 7 < length; lag += 8) {
            auto* address = reinterpret_cast<__m256i*>(corr.data() + lag);
            const auto old_bits = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(left + lag));
            const auto new_bits = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(right + lag));
            auto value = _mm256_loadu_si256(address);
            value = _mm256_add_epi32(value, _mm256_sub_epi32(_mm256_sign_epi32(new_bits, new_sign),
                                                           _mm256_sign_epi32(old_bits, old_sign)));
            _mm256_storeu_si256(address, value);
            subtotal = _mm256_add_epi32(subtotal, _mm256_mullo_epi32(value, value));
        }
        alignas(32) std::array<int, 8> sums;
        _mm256_store_si256(reinterpret_cast<__m256i*>(sums.data()), subtotal);
        energy = 0;
        for (int value : sums) energy += value;
        for (; lag < length; ++lag) {
            corr[lag] += left[length] * right[lag] - left[0] * left[lag];
            energy += corr[lag] * corr[lag];
        }
    }
}

bool prime(int n) {
    if (n < 2) return false;
    for (int divisor = 2; divisor * divisor <= n; ++divisor)
        if (n % divisor == 0) return false;
    return true;
}

std::vector<int> modulation_masks(int width, int shift) {
    const int mask = (1 << width) - 1;
    const int odd = 0xAAAA & mask;
    const auto rotate = [&](int bits, int offset) {
        return ((bits << offset) | (bits >> (width - offset))) & mask;
    };
    std::vector<int> selected;
    for (int bits = 1; bits < mask; ++bits) {
        if (_mm_popcnt_u32(bits ^ rotate(bits, shift)) != width / 2) continue;
        int reversed = 0;
        for (int index = 0; index < width; ++index)
            reversed |= ((bits >> index) & 1) << (width - 1 - index);
        bool first = true;
        for (int rotation = 0; rotation < width && first; ++rotation) {
            for (int variant : {bits, reversed, bits ^ odd, reversed ^ odd}) {
                const int rolled = rotate(variant, rotation);
                if (std::min(rolled, rolled ^ mask) < bits) first = false;
            }
        }
        if (first) selected.push_back(bits);
    }
    return selected;
}

void character_search(int length, Archive& archive) {
    for (int p = length / 2 - 32; p <= length / 2 + 39; ++p) {
        if (!prime(p)) continue;
        std::vector<int> symbol(p, -1);
        for (int i = 1; i < p; ++i) symbol[i * i % p] = 1;
        for (int fill : {-1, 1}) {
            symbol[0] = fill;
            for (int width : {4, 8, 12}) {
                const auto masks = modulation_masks(width, p % width);
                for (int mask : masks) {
                    std::vector<int> data(width * p + length);
                    for (int j = 0; j < static_cast<int>(data.size()); ++j)
                        data[j] = ((mask >> (j % width)) & 1) ? -symbol[j % p] : symbol[j % p];
                    scan_windows(data, length, archive);
                }
            }
            // Interleave Legendre rotations on the even and odd positions.
            // The central separation reproduces the usual ++-- parent.
            for (int offset = p / 2 - 10; offset <= p / 2 + 11; ++offset) {
                std::vector<int> data(2 * p + length);
                for (int j = 0; j < static_cast<int>(data.size()); ++j) {
                    const int half = j / 2;
                    const int value = symbol[(half + ((j & 1) ? offset : 0)) % p];
                    data[j] = (half & 1) ? -value : value;
                }
                scan_windows(data, length, archive);
            }
        }
    }
}

void structural_edits(const State& source, Archive& archive) {
    const int length = source.length;
    archive.offer(source);
    for (int first = 0; first < length; ++first) {
        for (const int phase : {15, 5, 10, 3, 6, 12, 9, 1, 2, 4, 8}) {
            State state = source;
            for (int last = first; last < length; ++last) {
                if (!(phase & (1 << (last % 4)))) continue;
                state.single_delta<true>(last);
                archive.offer(state);
            }
        }
        for (const int shift : {1, 2, 3, 4}) {
            State state = source;
            for (int last = first + shift; last < length; ++last) {
                state.set(last - shift, source.spin(last));
                for (int i = 0; i < shift; ++i)
                    state.set(last - shift + 1 + i, source.spin(first + i));
                archive.offer(state);
            }
        }
    }
    constexpr int end_width = 9;
    if (length <= 2 * end_width) return;
    std::array<int, 2 * end_width> ends{};
    for (int i = 0; i < end_width; ++i) {
        ends[i] = i;
        ends[i + end_width] = length - end_width + i;
    }
    State state = source;
    // Consecutive Gray-code subsets differ at the lowest set bit of the step.
    for (unsigned step = 1; step < (1U << ends.size()); ++step) {
        unsigned long bit;
        _BitScanForward(&bit, step);
        state.single_delta<true>(ends[bit]);
        archive.offer(state);
    }
}

void splice(const State& source, const State& donor, Archive& archive) {
    if (source.length != donor.length) throw std::runtime_error("Splice parent length mismatch");
    archive.offer(source);
    archive.offer(donor);
    std::vector<int> differences;
    for (int i = 0; i < source.length; ++i)
        if (source.spin(i) != donor.spin(i)) differences.push_back(i);
    for (std::size_t first = 0; first < differences.size(); ++first) {
        State state = source;
        for (std::size_t last = first; last < differences.size(); ++last) {
            state.single_delta<true>(differences[last]);
            archive.offer(state);
        }
    }
}

void elastic_edits(const State& source, Archive& archive) {
    archive.offer(source);
    // A deletion and insertion move a wall between two aligned copies.
    // Sweep the insertion through the suffix for both possible new signs.
    for (bool reverse : {false, true}) {
        std::string parent = source.bits();
        if (reverse) std::reverse(parent.begin(), parent.end());
        const State original(parent);
        for (int count : {1, 2}) {
            for (int first = 0; first + count <= source.length; ++first) {
                for (int mask = 0; mask < (1 << count); ++mask) {
                    State state = original;
                    for (int i = 0; i < count; ++i)
                        state.set(first + i, ((mask >> i) & 1) ? 1 : -1);
                    archive.offer(state);
                    for (int pos = first; pos + count < source.length; ++pos) {
                        state.set(pos, original.spin(pos + count));
                        for (int i = 0; i < count; ++i)
                            state.set(pos + 1 + i, ((mask >> i) & 1) ? 1 : -1);
                        archive.offer(state);
                    }
                }
            }
        }
    }
}

void tilted_descent(State& state, const std::array<int, capacity>& weights) {
    for (int step = 0; step < 18; ++step) {
        int best = 0;
        int chosen = -1;
        for (int i = 0; i < state.length; ++i) {
            int delta = 0;
            const int* right = state.forward.data() + capacity + i;
            const int* left = state.backward.data() + capacity + state.length - 1 - i;
            const int factor = -2 * state.spin(i);
            for (int lag = 1; lag < state.length; ++lag) {
                const int change = factor * (right[lag] + left[lag]);
                delta += weights[lag] * change * (2 * state.corr[lag] + change);
            }
            if (delta < best) {
                best = delta;
                chosen = i;
            }
        }
        if (chosen < 0) break;
        state.single_delta<true>(chosen);
    }
}

void tilted_search(const State& seed, int trials, Archive& archive) {
    std::mt19937 rng(static_cast<unsigned>(seed.length * 102331 + seed.energy));
    State anchor = seed;
    for (int i = 0; i < trials; ++i) {
        State state = i % 4 == 0 ? seed : anchor;
        std::array<int, capacity> weights{};
        const unsigned span = 7 + rng() % 84;
        const unsigned offset = rng() % span;
        const int amplitude = 4 + i % 15;
        int band = 0;
        for (int lag = 1; lag < state.length; ++lag) {
            if (lag == 1 || (lag + offset) % span == 0) band = int(rng() % 19) - 9;
            const int noise = int(rng() % (2 * amplitude + 1)) - amplitude;
            weights[lag] = 40 + band + noise + (i % 6) * std::min(9, std::abs(state.corr[lag]) / 5);
        }
        const int moves = i % 7 == 0 ? 0 : 1 + i % 6;
        for (int j = 0; j < moves; ++j) state.single_delta<true>(rng() % state.length);
        tilted_descent(state, weights);
        polish(state);
        archive.offer(state);
        if (state.energy < anchor.energy) anchor = state;
    }
}

void block_search(State source, Archive& archive) {
    constexpr int width = 17;
    const int length = source.length;
    if (length < width) return;
    std::mt19937 rng(static_cast<unsigned>(source.energy * 17 + length));
    using Site = std::pair<int, int>;
    for (int sweep = 0; sweep < 2; ++sweep) {
        std::vector<Site> preferred;
        std::array<int, capacity> delta{};
        std::array<int, 2 * capacity> conv{};
        for (int i = 0; i < length; ++i) {
            delta[i] = source.single_delta<false>(i);
            preferred.emplace_back(delta[i], i);
        }
        std::sort(preferred.begin(), preferred.end());
        for (int i = 1; i < 2 * length - 2; ++i) conv[i] = source.convolution(i);
        std::set<std::array<int, width>> tested;
        const int previous = source.energy;
        for (int trial = 0; trial < 20; ++trial) {
            std::vector<Site> order = preferred;
            if (trial > 0) {
                const int anchor = preferred[(trial - 1) % 13].second;
                const int noise = 35 + 22 * (trial % 9);
                for (auto& [value, i] : order) {
                    const int a = std::min(i, anchor), b = std::max(i, anchor);
                    value = i == anchor ? -1000000 : source.pair_delta(a, b, delta[a], delta[b], conv[a + b])
                        + static_cast<int>(rng() % noise);
                }
                std::partial_sort(order.begin(), order.begin() + width, order.end());
            }
            std::array<int, width> sites{};
            for (int i = 0; i < width; ++i) sites[i] = order[i].second;
            std::sort(sites.begin(), sites.end());
            if (!tested.insert(sites).second) continue;
            State state = source;
            for (unsigned step = 1; step < (1U << width); ++step) {
                unsigned long bit;
                _BitScanForward(&bit, step);
                state.single_delta<true>(sites[bit]);
                archive.offer(state);
            }
        }
        if (archive.hits.empty() || archive.hits.begin()->first >= previous) break;
        source = State(archive.hits.begin()->second);
        polish(source);
        archive.offer(source);
    }
}

void continuations(const std::string& source, int length, Archive& archive) {
    const State parent(source);
    const int gap = length - parent.length;
    if (gap == 1) {
        for (const char fill : {'0', '1'}) {
            State state(fill + source);
            const int inserted = state.spin(0);
            archive.offer(state);
            for (int i = 0; i < parent.length; ++i) {
                if (parent.spin(i) == inserted) continue;
                state.set(i, parent.spin(i));
                state.set(i + 1, inserted);
                archive.offer(state);
            }
        }
    } else if (gap == 2) {
        for (const char first : {'0', '1'}) {
            for (const char second : {'0', '1'}) {
                State touching(std::string{first, second} + source);
                const int a = touching.spin(0);
                const int b = touching.spin(1);
                for (int i = 0; i <= parent.length; ++i) {
                    if (i == 0 || parent.spin(i - 1) != a) {
                        State sweep = touching;
                        archive.offer(sweep);
                        for (int j = i; j < parent.length; ++j) {
                            if (parent.spin(j) == b) continue;
                            sweep.set(j + 1, parent.spin(j));
                            sweep.set(j + 2, b);
                            archive.offer(sweep);
                        }
                    }
                    if (i == parent.length) break;
                    touching.set(i, parent.spin(i));
                    touching.set(i + 1, a);
                    touching.set(i + 2, b);
                }
            }
        }
    } else if (gap == -1) {
        State state(source.substr(1));
        archive.offer(state);
        for (int i = 0; i < length; ++i) {
            state.set(i, parent.spin(i));
            archive.offer(state);
        }
    } else if (gap == -2) {
        State touching(source.substr(2));
        for (int i = 0; i <= length; ++i) {
            if (i == 0 || parent.spin(i - 1) != parent.spin(i)) {
                State sweep = touching;
                archive.offer(sweep);
                for (int j = i; j < length; ++j) {
                    if (sweep.spin(j) == parent.spin(j + 1)) continue;
                    sweep.set(j, parent.spin(j + 1));
                    archive.offer(sweep);
                }
            }
            if (i < length) touching.set(i, parent.spin(i));
        }
    } else {
        throw std::runtime_error("Continuation requires one or two length edits");
    }
}

void selftest() {
    std::mt19937 rng(20261205);
    for (int trial = 0; trial < 100; ++trial) {
        std::string bits(6 + rng() % 20, '0');
        for (char& bit : bits) bit += rng() % 2;
        State state(bits);
        std::vector<int> longer(bits.size() + 33);
        for (auto& sign : longer) sign = (rng() & 1) ? 1 : -1;
        Archive windows{1000000, 1, {}};
        scan_windows(longer, state.length, windows);
        for (int a = 0; a < state.length; ++a) {
            for (int b = a + 1; b < state.length; ++b) {
                State changed = state;
                changed.single_delta<true>(a);
                changed.single_delta<true>(b);
                const int delta = state.pair_delta(a, b, state.single_delta<false>(a),
                    state.single_delta<false>(b), state.convolution(a + b));
                if (state.energy + delta != changed.energy || changed.energy != State(changed.bits()).energy)
                    throw std::runtime_error("Two-flip selftest mismatch");
            }
        }
        for (int gap : {-2, -1, 1, 2}) {
            Archive exact{1000000, 1, {}}, actual{1000000, 1, {}};
            auto one = [](const std::string& before, bool insert) {
                std::set<std::string> after;
                for (std::size_t i = 0; i < before.size(); ++i) {
                    if (!insert) after.insert(before.substr(0, i) + before.substr(i + 1));
                }
                if (insert) {
                    for (std::size_t i = 0; i <= before.size(); ++i)
                        for (char fill : {'0', '1'})
                            after.insert(before.substr(0, i) + fill + before.substr(i));
                }
                return after;
            };
            for (const auto& edited : one(bits, gap > 0)) {
                if (gap == -1 || gap == 1) exact.offer(State(edited));
                else for (const auto& twice : one(edited, gap > 0)) exact.offer(State(twice));
            }
            continuations(bits, state.length + gap, actual);
            if (actual.hits != exact.hits) throw std::runtime_error("Continuation selftest mismatch");
        }
    }
    std::cout << "Host selftest passed\n";
}
}  // namespace

int main(int argc, char** argv) {
    try {
        if (argc != 2) throw std::runtime_error("Usage: host_search polish|continue|structure|tilt|block|character|splice|elastic|selftest");
        const std::string_view operation(argv[1]);
        std::string bits;
        int length, threshold;
        if (operation == "selftest") {
            selftest();
        } else if (operation == "polish") {
            while (std::cin >> bits) {
                State state(bits);
                polish(state);
                print(state.energy, state.bits());
            }
        } else if (operation == "continue") {
            while (std::cin >> length >> threshold >> bits) {
                Archive candidates{threshold, 48, {}};
                continuations(bits, length, candidates);
                for (const auto& [e, seq] : candidates.hits) print(e, seq);
            }
        } else if (operation == "character") {
            while (std::cin >> length >> threshold) {
                if (length < 80 || length >= capacity) throw std::runtime_error("Invalid character length");
                Archive candidates{threshold, 48, {}};
                character_search(length, candidates);
                for (const auto& [e, seq] : candidates.hits) print(e, seq);
            }
        } else if (operation == "splice") {
            std::string donor;
            while (std::cin >> threshold >> bits >> donor) {
                Archive candidates{threshold, 16, {}};
                const State first(bits), second(donor);
                splice(first, second, candidates);
                splice(second, first, candidates);
                for (const auto& [e, seq] : candidates.hits) print(e, seq);
            }
        } else if (operation == "structure" || operation == "tilt" || operation == "block" || operation == "elastic") {
            while (std::cin >> threshold >> bits) {
                Archive candidates{threshold, 16, {}};
                const State state(bits);
                if (operation == "structure") structural_edits(state, candidates);
                else if (operation == "tilt") tilted_search(state, 64, candidates);
                else if (operation == "elastic") elastic_edits(state, candidates);
                else block_search(state, candidates);
                for (const auto& [e, seq] : candidates.hits) print(e, seq);
            }
        } else {
            throw std::runtime_error("Unknown host operation");
        }
    } catch (const std::exception& error) {
        std::cerr << "host_search: " << error.what() << '\n';
        return 1;
    }
}
