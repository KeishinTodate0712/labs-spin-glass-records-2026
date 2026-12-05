#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <numeric>
#include <random>
#include <set>
#include <sstream>
#include <string>
#include <vector>
#include <omp.h>
using namespace std;
using Spins = vector<int>;
const int M = 640;
const string prefix = "solvers/legendre_escape/";
const string result = "results/legendre_escape_records.tsv";

int correlations(const int *x, int n, int *c) {
    int energy = 0;
    for (int k = 1; k < n; ++k) {
        int dot = 0;
        for (int i = 0; i < n - k; ++i)
            dot += x[i] * x[i + k];
        c[k] = dot;
        energy += dot * dot;
    }
    return energy;
}
int exact(const Spins &x) {
    int c[M]{};
    return correlations(x.data(), int(x.size()), c);
}
string bits(const Spins &x) {
    string s;
    for (int a : x)
        s += a > 0 ? '1' : '0';
    return s;
}
Spins decode(const string &s) {
    Spins x;
    for (char a : s)
        x.push_back(a == '1' ? 1 : -1);
    return x;
}
string canonical(const Spins &x) {
    string best;
    for (int rev : {0, 1})
        for (int alt : {0, 1}) {
            string s = bits(x);
            if (rev)
                reverse(s.begin(), s.end());
            bool invert = s[0] == '1';
            for (int j = 0; j < int(s.size()); ++j)
                if (invert ^ (alt && (j & 1)))
                    s[j] ^= 1;
            if (best.empty() || s < best)
                best = s;
        }
    return best;
}
struct Seed {
    int e, period;
    string method;
    Spins x;
    string key;
};
struct Search {
    int n, base;
    vector<Seed> top;
    map<int, Seed> by_period;
    set<string> hits;
    long long rotations = 0, tails = 0, tests = 0;
    int cutoff() const { return top.size() < 10 ? 1000000000 : top.back().e; }
    void offer(const int *x, int e, int p, const string &method, bool track_period = false) {
        bool competitive = top.size() < 10 || e < cutoff();
        bool hit = e < base;
        bool leader = track_period && (!by_period.count(p) || e < by_period[p].e);
        if (!competitive && !hit && !leader)
            return;
        Spins seq(x, x + n);
        Seed s{e, p, method, seq, canonical(seq)};
        if (leader)
            by_period[p] = s;
        if (hit && hits.insert(s.key).second) {
            if (exact(seq) != e) {
                cerr << "record energy mismatch" << endl;
                abort();
            }
#pragma omp critical(record_io)
            {
                ofstream out(result, ios::app);
                out << n << '\t' << e << '\t' << setprecision(10) << double(n * n) / (2 * e) << '\t'
                    << method << '\t' << bits(seq) << endl;
                if (!out)
                    abort();
            }
        }
        if (competitive &&
            none_of(top.begin(), top.end(), [&](const Seed &a) { return a.key == s.key; })) {
            top.push_back(move(s));
            stable_sort(top.begin(), top.end(),
                        [](const Seed &a, const Seed &b) { return a.e < b.e; });
            if (top.size() > 10)
                top.pop_back();
        }
    }
};
bool prime(int p) {
    if (p < 2)
        return false;
    for (int j = 2; j * j <= p; ++j)
        if (p % j == 0)
            return false;
    return true;
}
Spins character(int p, int zero) {
    Spins a(p, -1);
    for (int i = 1; i < p; ++i)
        a[i * i % p] = 1;
    a[0] = zero;
    return a;
}

// For a core of length m and a six-bit tail b, C = Ccore + sum_j b[j] B_j + Ctail.
// B_j[k] = core[m+j-k] when the index is in the core. B_i.B_j = Ccore[|i-j|].
void tail_scores(Search &s, const int *x, const int *c, int energy, int p, const string &method,
                 int limit, bool check = false) {
    constexpr int h = 6;
    int m = s.n - h, linear[h]{};
    // Even with an arbitrary tail each lag changes by at most six products.
    int cheap = 0;
    for (int k = 1; k < m; ++k) {
        int v = max(0, abs(c[k]) - h);
        cheap += v * v;
    }
    if (!check && cheap > limit)
        return;
    for (int j = 0; j < h; ++j) {
        int sum = 0;
        for (int k = j + 1; k < m; ++k)
            sum += c[k] * x[m + j - k];
        linear[j] = 2 * sum;
    }
    int fixed = energy + h * m, lower = fixed;
    for (int j : linear)
        lower -= abs(j);
    for (int d = 1; d < h; ++d)
        lower -= 2 * (h - d) * (abs(c[d]) * 2 + h);
    if (!check && lower > limit)
        return;
    int tail[h], seq[M];
    copy(x, x + m, seq);
    for (int mask = 0; mask < 64; ++mask) {
        int e = fixed;
        for (int i = 0; i < h; ++i) {
            tail[i] = ((mask >> i) & 1) ? 1 : -1;
            e += linear[i] * tail[i];
        }
        for (int d = 1; d < h; ++d) {
            int ct = 0, cross = 0;
            for (int i = 0; i < h - d; ++i)
                ct += tail[i] * tail[i + d];
            for (int i = 0; i < d; ++i)
                cross += tail[i] * x[m + i - d];
            e += ct * (4 * c[d] + 2 * cross + ct);
        }
        if (check || e <= max(s.base, s.cutoff())) {
            copy(tail, tail + h, seq + m);
            if (check) {
                if (exact(Spins(seq, seq + s.n)) != e)
                    abort();
            } else
                s.offer(seq, e, p, method);
        }
    }
    s.tails += 64;
}
// Sliding a window removes its first product and adds its last product at each lag.
void sweep(Search &s, const Spins &period, int p, const string &label, bool tail,
           int rotate_count = 0) {
    int q = int(period.size()), n = s.n, m = tail ? n - 6 : n;
    Spins x(q + n + 1), rev(q + n + 1);
    for (int i = 0; i < int(x.size()); ++i)
        x[i] = period[i % q];
    reverse_copy(x.begin(), x.end(), rev.begin());
    int c[M]{};
    int e = correlations(x.data(), m, c);
    for (int r = 0; r < (rotate_count ? rotate_count : q); ++r) {
        if (tail)
            tail_scores(s, x.data() + r, c, e, p, label, max(s.cutoff(), s.base));
        else
            s.offer(x.data() + r, e, p, label, true);
        int first = x[r], last = x[r + m], en = 0;
        const int *back = rev.data() + x.size() - 1 - r - m;
        for (int k = 1; k < m; ++k) {
            int v = c[k] - first * x[r + k] + last * back[k];
            c[k] = v;
            en += v * v;
        }
        e = en;
        ++s.rotations;
    }
}
void algebra(Search &s) {
    int n = s.n;
    for (int p = 3; p * 100 <= 135 * n; p += 2)
        if (prime(p) && 100 * p >= 65 * n)
            for (int z : {1, -1})
                sweep(s, character(p, z), p, "legendre_" + to_string(p) + "_" + to_string(z),
                      false);
    for (int p = 3; p * 100 <= 135 * n; p += 2)
        if (prime(p) && 100 * p >= 65 * n)
            for (int z : {1, -1})
                sweep(s, character(p, z), p, "tail6_" + to_string(p) + "_" + to_string(z), true);
    for (int a = 3; a * a * 100 <= 135 * n; a += 2)
        if (prime(a)) {
            for (int b = a + 2; 100 * a * b <= 135 * n; b += 2)
                if (100 * a * b >= 65 * n && prime(b)) {
                    Spins u = character(a, 0), v = character(b, 0), x(a * b);
                    for (int style = 0; style < 4; ++style)
                        for (int z : {-1, 1}) {
                            for (int i = 0; i < a * b; ++i) {
                                int aa = u[i % a], bb = v[i % b];
                                if (aa && bb)
                                    x[i] = aa * bb;
                                else if (!i)
                                    x[i] = z;
                                else if (!aa)
                                    x[i] = (style & 1) ? bb : 1;
                                else
                                    x[i] = (style & 2) ? aa : -1;
                            }
                            sweep(s, x, a * b,
                                  "jacobi_" + to_string(a) + "x" + to_string(b) + "_" +
                                      to_string(style) + "_" + to_string(z),
                                  false);
                        }
                }
        }
    for (int p = 3; p <= n; p += 2)
        if (prime(p) && abs(2 * p - n) < n / 5) {
            for (int z : {1, -1}) {
                auto a = character(p, z);
                for (int slip : {0, 1, p / 4, p / 2})
                    for (int sign : {-1, 1}) {
                        if (!slip && sign == 1)
                            continue;
                        Spins x = a;
                        for (int i = 0; i < p; ++i)
                            x.push_back(sign * a[(i + slip) % p]);
                        sweep(s, x, p,
                              "concat_" + to_string(p) + "_" + to_string(slip) + "_" +
                                  to_string(sign),
                              false);
                    }
            }
        }
}
vector<Search> targets() {
    vector<Search> v;
    ifstream in("data/sota_baseline_2026.tsv");
    string line;
    while (getline(in, line)) {
        istringstream row(line);
        int n, e;
        if (!(row >> n >> e))
            continue;
        if ((n >= 537 && n <= 566) || (n >= 587 && n <= 630)) {
            Search s{};
            s.n = n;
            s.base = e;
            v.push_back(move(s));
        }
    }
    if (v.size() != 74)
        abort();
    return v;
}
void write_seeds(const Search &s) {
    ofstream out(prefix + "seeds_" + to_string(s.n) + ".tsv");
    auto write = [&](const Seed &a, const string &kind) {
        out << kind << '\t' << a.e << '\t' << a.period << '\t' << a.method << '\t' << bits(a.x)
            << '\n';
    };
    for (auto &a : s.top)
        write(a, "top");
    vector<Seed> others;
    for (auto &pair : s.by_period)
        others.push_back(pair.second);
    sort(others.begin(), others.end(), [](const Seed &a, const Seed &b) { return a.e < b.e; });
    for (size_t i = 0; i < min<size_t>(others.size(), 12); ++i)
        write(others[i], "period");
    if (!out)
        abort();
}
#include "expanded.hpp"

#include "physics.hpp"
#include "block.hpp"

int main(int argc, char **argv) {
    omp_set_dynamic(0);
    omp_set_num_threads(4);
    if (argc < 2)
        return 2;
    string mode = argv[1];
    if (mode == "test") {
        mt19937 rng(1901);
        for (int n : {14, 35, 144, 537, 588, 630}) {
            Search s{};
            s.n = n;
            Spins x(n);
            for (int &v : x)
                v = (rng() & 1) ? -1 : 1;
            int c[M]{};
            int e = correlations(x.data(), n - 6, c);
            tail_scores(s, x.data(), c, e, 0, "", 0, true);
        }
        cout << "Tail polynomial: 384 direct O(L^2) comparisons, zero mismatches." << endl;

        test_physics();
        test_blocks();

        return 0;
    }
    vector<Search> jobs = targets();
    if (mode == "algebra" || mode == "expanded" || mode == "phase" || mode == "interleave" ||
        mode == "mask") {
        restore_hits(jobs);
        auto families = mode == "mask" ? masks() : vector<MaskFamily>();
        if (!ifstream(result)) {
            ofstream out(result);
            out << "# L\tE\tF\tmethod\tseq01\n";
            if (!out)
                return 3;
        }
#pragma omp parallel for schedule(dynamic, 1)
        for (int i = 0; i < int(jobs.size()); ++i) {
            Search &s = jobs[i];
            if (mode == "expanded") {
                restore(s);
                expanded(s);
            } else if (mode == "phase") {
                restore(s);
                phase_tails(s);
            } else if (mode == "interleave") {
                restore(s);
                quartic(s);
                interleaved(s);
            } else if (mode == "mask") {
                restore(s);
                multipliers(s, families);
            } else
                algebra(s);
            write_seeds(s);
#pragma omp critical(log_io)
            cout << "algebra L=" << s.n << " best=" << s.top[0].e << " base=" << s.base
                 << " rotations=" << s.rotations << " tails_scored=" << s.tails
                 << " hits=" << s.hits.size() << endl;
        }
        return 0;
    }

    if (mode == "interval") {
        intervals(jobs);
        return 0;
    }
    if (mode == "gap") {
        gap_search(jobs);
        return 0;
    }
    if (mode == "blocks") {
        blocks(jobs, argc > 2 ? atoi(argv[2]) : 16);
        return 0;
    }
    if (mode == "splice") {
        continuation(jobs, argc > 2 ? atoi(argv[2]) : 3);
        return 0;
    }
    if (mode == "physics") {
        run_physics(jobs, argc > 2 ? atoi(argv[2]) : 1);
        return 0;
    }

    return 2;
}
