#include <algorithm>
#include <array>
#include <cstdint>
#include <iostream>
#include <limits>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>
#include <immintrin.h>
#include <omp.h>

namespace {
constexpr int max_length = 635;
constexpr int max_modulus = 2503;
constexpr int max_modulated_period = 1300;
constexpr int max_jacobi_modulus = 1300;

enum Family { legendre, modified_legendre, jacobi, modified_jacobi, endpoint, family_count };
const std::array<const char*, family_count> names{
    "Legendre", "modified-Legendre", "JKS-Jacobi", "modified-Jacobi", "Legendre-endpoint"
};

struct Parent {
    Family family;
    int modulus;
    std::string fill;
    char modulation;
    int rotations;
    std::vector<int> forward;
    std::vector<int> backward;
};

struct Winner {
    int energy = std::numeric_limits<int>::max();
    int parent = -1;
    int rotation = 0;
    int attached = 0; // +/-1 appends, +/-2 prepends.
};

std::vector<int> square_free_factors(int n) {
    std::vector<int> factors;
    for (int p = 3; p * p <= n; p += 2) {
        if (n % p != 0) continue;
        factors.push_back(p);
        n /= p;
        if (n % p == 0) return {};
    }
    if (n != 1) factors.push_back(n);
    return factors;
}

std::vector<Parent> build() {
    std::vector<Parent> parents;
    const std::array<int, 4> n_pattern{1, 1, -1, -1};
    const std::array<int, 4> p_pattern{1, 1, -1, 1};
    for (int n = 3; n <= max_modulus; n += 2) {
        const auto factors = square_free_factors(n);
        if (factors.empty() || (factors.size() > 1 && n > max_jacobi_modulus)) continue;
        std::vector<std::vector<int>> symbols;
        for (int prime : factors) {
            std::vector<int> symbol(prime, -1);
            for (int r = 1; r < prime; ++r) symbol[r * r % prime] = 1;
            symbol[0] = 0;
            symbols.push_back(std::move(symbol));
        }
        std::set<std::vector<int>> seen;
        auto add = [&](const std::vector<int>& bits, const std::string& fill, bool standard) {
            if (!seen.insert(bits).second) return;
            for (char mode : {'I', 'N', 'P'}) {
                const int period = mode == 'I' ? n : 4 * n;
                const int rotations = mode == 'N' ? 2 * n : period;
                if (mode != 'I' && period > max_modulated_period) continue;
                const Family family = symbols.size() == 1
                    ? (standard && mode == 'I' ? legendre : modified_legendre)
                    : (standard && mode == 'I' ? jacobi : modified_jacobi);
                Parent parent{family, n, fill, mode, rotations, {}, {}};
                parent.forward.resize(period + max_length);
                for (int j = 0; j < static_cast<int>(parent.forward.size()); ++j) {
                    const int sign = mode == 'I' ? 1 : (mode == 'N' ? n_pattern : p_pattern)[j % 4];
                    parent.forward[j] = bits[j % n] * sign;
                }
                parent.backward.assign(parent.forward.rbegin(), parent.forward.rend());
                parents.push_back(std::move(parent));
            }
        };
        for (int mask = 0; mask < (1 << symbols.size()); ++mask) {
            std::vector<int> bits(n, 1);
            for (int j = 0; j < n; ++j)
                for (std::size_t factor = 0; factor < symbols.size(); ++factor) {
                    const auto& symbol = symbols[factor];
                    const int value = symbol[j % symbol.size()];
                    bits[j] *= value ? value : ((mask & (1 << factor)) ? -1 : 1);
                }
            add(bits, "factor-mask=" + std::to_string(mask), mask == 0);
        }
        if (symbols.size() == 1) continue;
        for (int fill : {-1, 1}) {
            std::vector<int> bits(n, 1);
            for (int j = 0; j < n; ++j) {
                for (const auto& symbol : symbols) bits[j] *= symbol[j % symbol.size()];
                if (!bits[j]) bits[j] = fill;
            }
            add(bits, fill == 1 ? "uniform=+1" : "uniform=-1", false);
        }
        if (symbols.size() != 2) continue;
        for (int first : {-1, 1})
            for (int at_zero : {-1, 1}) {
                std::vector<int> bits(n);
                for (int j = 0; j < n; ++j) {
                    const int a = symbols[0][j % factors[0]];
                    const int b = symbols[1][j % factors[1]];
                    bits[j] = a && b ? a * b : (!a && !b ? at_zero : (!a ? first : -first));
                }
                add(bits, "twin=" + std::to_string(first) + "," + std::to_string(at_zero), false);
            }
        std::array<std::vector<int>, 4> xh;
        for (auto& bits : xh) bits.resize(n, 1);
        std::array<std::vector<int>, 2> inverse;
        for (int f = 0; f < 2; ++f) {
            const int prime = factors[f];
            inverse[f].resize(prime, 1);
            for (int i = 2; i < prime; ++i)
                inverse[f][i] = prime - (prime / i) * inverse[f][prime % i] % prime;
        }
        for (int j = 1; j < n; ++j) {
            const int a = symbols[0][j % factors[0]];
            const int b = symbols[1][j % factors[1]];
            if (a && b) {
                for (auto& bits : xh) bits[j] = a * b;
                continue;
            }
            const int f = a ? 0 : 1;
            const int r = factors[f];
            const int d = factors[1 - f];
            const int k = j / d;
            const int parity = inverse[f][n % 4 == 3 ? k : std::min(k, r - k)];
            const int character = symbols[f][k];
            const int at_minus_one = d % 4 == 1 ? 1 : -1;
            xh[0][j] = parity % 2 ? -1 : 1;
            xh[1][j] = k <= (r - 1) / 2 ? character : at_minus_one * character;
            xh[2][j] = k % 2 ? at_minus_one * character : character;
            xh[3][j] = character;
        }
        if (n == 15 && (xh[0] != std::vector<int>{1,1,1,-1,1,-1,-1,-1,1,1,1,-1,1,-1,-1} ||
            xh[1] != std::vector<int>{1,1,1,1,1,1,-1,-1,1,1,-1,-1,-1,-1,-1} ||
            xh[2] != std::vector<int>{1,1,1,-1,1,1,-1,-1,1,1,-1,-1,1,-1,-1}))
            throw std::runtime_error("Xiong–Hall Table IV check failed");
        for (int i = 0; i < 4; ++i)
            add(xh[i], std::string("XH-") + "xyzJ"[i], false);
    }
    return parents;
}

int exact_energy(const int* data, int length) {
    int e = 0;
    for (int lag = 1; lag < length; ++lag) {
        int c = 0;
        for (int i = 0; i < length - lag; ++i) c += data[i] * data[i + lag];
        e += c * c;
    }
    return e;
}

template<bool attach = false>
void sweep(const Parent& parent, int index, int length, Winner& winner) {
    std::array<int, max_length> corr{};
    const int* data = parent.forward.data();
    int e = 0;
    for (int lag = 1; lag < length; ++lag) {
        int c = 0;
        for (int i = 0; i < length - lag; ++i) c += data[i] * data[i + lag];
        corr[lag] = c;
        e += c * c;
    }
    for (int r = 0; r < parent.rotations; ++r) {
        if constexpr (attach) {
            const int* left = data + r;
            const int* rev = parent.backward.data() + parent.backward.size() - r - length;
            int last_dot = 0;
            int first_dot = 0;
            for (int k = 1; k < length; ++k) {
                last_dot += corr[k] * rev[k - 1];
                first_dot += corr[k] * left[k - 1];
            }
            const int after = e + length - 2 * std::abs(last_dot);
            const int before = e + length - 2 * std::abs(first_dot);
            if (after < winner.energy) winner = {after, index, r, last_dot > 0 ? -1 : 1};
            if (before < winner.energy) winner = {before, index, r, first_dot > 0 ? -2 : 2};
        } else if (e < winner.energy) {
            winner = {e, index, r};
        }
        if (r + 1 == parent.rotations) break;
        const int* left = data + r;
        const int* rev = parent.backward.data() + parent.backward.size() - 1 - (r + length);
        // Sliding the window removes one correlation term at its old left
        // endpoint and adds one at its new right endpoint for every lag.
        const auto old_sign = _mm256_set1_epi32(left[0]);
        const auto new_sign = _mm256_set1_epi32(left[length]);
        auto sum = _mm256_setzero_si256();
        int lag = 1;
        for (; lag + 7 < length; lag += 8) {
            const auto old_bits = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(left + lag));
            const auto new_bits = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(rev + lag));
            auto* address = reinterpret_cast<__m256i*>(corr.data() + lag);
            auto c = _mm256_loadu_si256(address);
            c = _mm256_add_epi32(c, _mm256_sub_epi32(
                _mm256_sign_epi32(new_bits, new_sign), _mm256_sign_epi32(old_bits, old_sign)));
            sum = _mm256_add_epi32(sum, _mm256_mullo_epi32(c, c));
            _mm256_storeu_si256(address, c);
        }
        int lanes[8];
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(lanes), sum);
        e = 0;
        for (int lane : lanes) e += lane;
        for (; lag < length; ++lag) {
            corr[lag] += left[length] * rev[lag] - left[0] * left[lag];
            e += corr[lag] * corr[lag];
        }
    }
}

bool check_sweep(const std::vector<Parent>& parents) {
    for (int index = 0; index < static_cast<int>(parents.size()); index += 103) {
        const Parent& parent = parents[index];
        for (int length : {13, 48, 77}) {
            Winner fast;
            sweep(parent, index, length, fast);
            int direct = std::numeric_limits<int>::max();
            for (int r = 0; r < parent.rotations; ++r)
                direct = std::min(direct, exact_energy(parent.forward.data() + r, length));
            if (fast.energy != direct) return false;
        }
        Winner attached;
        sweep<true>(parent, index, 19, attached);
        int direct = std::numeric_limits<int>::max();
        std::array<int, 20> window{};
        for (int r = 0; r < parent.rotations; ++r) {
            const int* bits = parent.forward.data() + r;
            for (int end : {0, 19}) {
                std::copy_n(bits, 19, window.begin() + (end == 0));
                for (int sign : {-1, 1}) {
                    window[end] = sign;
                    direct = std::min(direct, exact_energy(window.data(), 20));
                }
            }
        }
        if (attached.energy != direct) return false;
    }
    return true;
}
} // namespace

int main() try {
    omp_set_dynamic(0);
    omp_set_num_threads(4);
    const auto parents = build();
    if (!check_sweep(parents)) throw std::runtime_error("Sliding window verification failed");
    std::uint64_t windows = 0;
    for (const Parent& parent : parents) windows += parent.rotations;
    std::cerr << "Verified sliding windows, families=" << parents.size() << " windows_per_length=" << windows << '\n';

    std::vector<int> lengths{204, 218, 232, 242, 248, 256, 270, 272, 274, 278, 280, 282, 286, 288, 361, 449};
    for (int length = 450; length <= max_length; ++length) lengths.push_back(length);
    std::vector<std::array<Winner, family_count>> winners(lengths.size());
    #pragma omp parallel for schedule(dynamic, 1)
    for (int i = 0; i < static_cast<int>(lengths.size()); ++i) {
        for (int index = 0; index < static_cast<int>(parents.size()); ++index) {
            const Parent& parent = parents[index];
            sweep(parent, index, lengths[i], winners[i][parent.family]);
            if (parent.family == legendre || (parent.family == modified_legendre && parent.modulation == 'I'))
                sweep<true>(parent, index, lengths[i] - 1, winners[i][endpoint]);
        }
    }

    std::cout << "# L\tE\tfamily\tmodulus\tfill\tmodulation\trotation\tseq01\n";
    for (std::size_t i = 0; i < lengths.size(); ++i)
        for (int family = 0; family < family_count; ++family) {
            const Winner& winner = winners[i][family];
            const Parent& parent = parents[winner.parent];
            const int* bits = parent.forward.data() + winner.rotation;
            const int window_length = lengths[i] - (winner.attached != 0);
            std::vector<int> emitted(bits, bits + window_length);
            if (winner.attached) {
                const int sign = winner.attached > 0 ? 1 : -1;
                if (std::abs(winner.attached) == 1) emitted.push_back(sign);
                else emitted.insert(emitted.begin(), sign);
            }
            if (winner.energy != exact_energy(emitted.data(), lengths[i]))
                throw std::runtime_error("Output energy verification failed");
            std::cout << lengths[i] << '\t' << winner.energy << '\t' << names[family]
                      << '\t' << parent.modulus << '\t' << parent.fill;
            if (winner.attached) std::cout << ",endpoint=" << winner.attached;
            std::cout << '\t' << parent.modulation
                      << '\t' << winner.rotation << '\t';
            for (int sign : emitted) std::cout << (sign == 1 ? '1' : '0');
            std::cout << '\n';
        }
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
