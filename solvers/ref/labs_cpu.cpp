// labs_cpu.cpp -- bit-exact CPU reference LABS engine (OpenMP, MSVC)
// Build: cl /O2 /openmp /arch:AVX2 /EHsc labs_cpu.cpp /Fe:labs_cpu.exe
// Usage:
//   labs_cpu.exe --selftest
//   labs_cpu.exe --bench <L> <seconds> [--mode full|skew]
//
// Energy (scout/06_labs_spin_glass/verify.py convention):
//   E = sum_{k=1}^{L-1} C_k^2,  C_k = sum_{i=0}^{L-1-k} s_i * s_{i+k},  s_i in {+1,-1}
//   Fitness F = (L^2 - E) / 4.   All arithmetic is exact integer arithmetic.
//
// Modes:
//   full : flip any single variable i in [0, L).
//   skew : L = 2m-1 (odd). Free vars i in [0, m-1]. Flipping i flips positions
//          i and L-1-i together (center i=c flips alone), preserving
//          s[c+j] = (-1)^j s[c-j] about c = m-1; odd-lag C_k stay 0.
//          Implemented with the exact 2-flip delta (a=i, b=L-1-i).

#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <cstdint>
#include <vector>
#include <random>
#include <chrono>
#include <omp.h>

typedef std::vector<int8_t>  Spin;   // +/-1
typedef std::vector<int>     Corr;   // C[0..L-1], C[k] = autocorrelation at lag k

// ---------------------------------------------------------------- reference
static long long energy_ref(const Spin& s) {
    const int L = (int)s.size();
    long long E = 0;
    for (int k = 1; k < L; ++k) {
        long long C = 0;
        for (int i = 0; i + k < L; ++i) C += (long long)s[i] * s[i + k];
        E += C * C;
    }
    return E;
}

static void corr_ref(Corr& C, const Spin& s) {
    const int L = (int)s.size();
    C.assign(L, 0);
    for (int k = 1; k < L; ++k) {
        int Ck = 0;
        for (int i = 0; i + k < L; ++i) Ck += (int)s[i] * s[i + k];
        C[k] = Ck;
    }
}

// ------------------------------------------------------- incremental (exact)
// Exact O(L) delta for flipping position a alone.
static long long delta1(const Corr& C, const Spin& s, int a) {
    const int L = (int)s.size();
    long long dE = 0;
    for (int k = 1; k < L; ++k) {
        int A = 0;
        if (k <= a)         A += s[a - k];
        if (k <= L - 1 - a) A += s[a + k];
        long long dC = -2LL * s[a] * A;
        dE += 2LL * C[k] * dC + dC * dC;
    }
    return dE;
}

// Exact O(L) delta for flipping positions a and b (a < b) simultaneously.
static long long delta2(const Corr& C, const Spin& s, int a, int b) {
    const int L = (int)s.size();
    long long dE = 0;
    for (int k = 1; k < L; ++k) {
        int Aa = 0, Ab = 0;
        if (k <= a)         Aa += s[a - k];
        if (k <= L - 1 - a) Aa += s[a + k];
        if (k <= b)         Ab += s[b - k];
        if (k <= L - 1 - b) Ab += s[b + k];
        long long dC = -2LL * s[a] * Aa - 2LL * s[b] * Ab;
        if (k == b - a) dC += 4LL * s[a] * s[b];   // pair (a,b) counted twice above
        dE += 2LL * C[k] * dC + dC * dC;
    }
    return dE;
}

static void apply1(Corr& C, Spin& s, int a) {
    const int L = (int)s.size();
    for (int k = 1; k < L; ++k) {
        int A = 0;
        if (k <= a)         A += s[a - k];
        if (k <= L - 1 - a) A += s[a + k];
        C[k] += -2 * (int)s[a] * A;
    }
    s[a] = (int8_t)-s[a];
}

static void apply2(Corr& C, Spin& s, int a, int b) {
    const int L = (int)s.size();
    for (int k = 1; k < L; ++k) {
        int Aa = 0, Ab = 0;
        if (k <= a)         Aa += s[a - k];
        if (k <= L - 1 - a) Aa += s[a + k];
        if (k <= b)         Ab += s[b - k];
        if (k <= L - 1 - b) Ab += s[b + k];
        int dC = -2 * (int)s[a] * Aa - 2 * (int)s[b] * Ab;
        if (k == b - a) dC += 4 * (int)s[a] * s[b];
        C[k] += dC;
    }
    s[a] = (int8_t)-s[a];
    s[b] = (int8_t)-s[b];
}

static bool skew_ok(const Spin& s) {
    const int L = (int)s.size(), c = (L - 1) / 2;
    for (int j = 0; j <= c; ++j) {
        int want = (j & 1) ? -s[c - j] : s[c - j];
        if (s[c + j] != want) return false;
    }
    return true;
}

// --------------------------------------------------------------- tabu search
struct Best { Spin s; long long E; };

static void tabu_search(int L, bool skew, uint64_t seed, double seconds,
                        long long& flips_out, Best& best_out) {
    const int m = skew ? (L + 1) / 2 : L;      // number of free vars
    const int c = (L - 1) / 2;                 // skew center
    const int tenure = 7;
    std::mt19937_64 rng(seed);
    std::uniform_int_distribution<int> coin(0, 1);

    Spin s(L);
    if (skew) {  // valid skew walk: free vars 0..c, mirror s[c+j] = (-1)^j s[c-j]
        for (int i = 0; i <= c; ++i) s[i] = coin(rng) ? 1 : -1;
        for (int j = 1; j <= c; ++j)
            s[c + j] = (int8_t)((j & 1) ? -s[c - j] : s[c - j]);
    } else {
        for (int i = 0; i < L; ++i) s[i] = coin(rng) ? 1 : -1;
    }
    Corr C; corr_ref(C, s);
    long long E = energy_ref(s);

    std::vector<int> tabuUntil(L, 0);
    Best best; best.s = s; best.E = E;

    auto t0 = std::chrono::steady_clock::now();
    long long iter = 0, flips = 0;
    for (;;) {
        if ((iter & 15) == 0) {
            double el = std::chrono::duration<double>(
                            std::chrono::steady_clock::now() - t0).count();
            if (el >= seconds) break;
        }
        // evaluate all candidates, pick best non-tabu (aspiration: beats best)
        long long bestD = 0; int bestI = -1;
        for (int i = 0; i < m; ++i) {
            long long d;
            if (skew && i != c) d = delta2(C, s, i, L - 1 - i);
            else                d = delta1(C, s, i);
            bool ok = (iter >= tabuUntil[i]) || (E + d < best.E);
            if (ok && (bestI < 0 || d < bestD)) { bestD = d; bestI = i; }
        }
        if (bestI < 0) break;  // all tabu (cannot happen with aspiration)
        if (skew && bestI != c) apply2(C, s, bestI, L - 1 - bestI);
        else                    apply1(C, s, bestI);
        E += bestD;
        flips += (skew && bestI != c) ? 2 : 1;
        tabuUntil[bestI] = (int)(iter + tenure);
        if (E < best.E) { best.s = s; best.E = E; }
        ++iter;
    }
    // report exact recomputed energy of the best walk found
    best.E = energy_ref(best.s);
    flips_out = flips;
    best_out = best;
}

int main(int argc, char** argv) {
    if (argc >= 2 && !strcmp(argv[1], "--selftest")) {
        const int Ls[2] = {451, 577};
        int mism = 0;
        #pragma omp parallel for reduction(+:mism) schedule(static)
        for (int t = 0; t < 4; ++t) {
            int L = Ls[t >> 1];
            bool skew = (t & 1) != 0;
            const int m = skew ? (L + 1) / 2 : L, c = (L - 1) / 2;
            std::mt19937_64 rng(0x1AB5E000ull + t);
            std::uniform_int_distribution<int> coin(0, 1);
            Spin s(L);
            if (skew) {  // random valid skew walk: free vars 0..c, mirror with sign
                for (int i = 0; i <= c; ++i) s[i] = coin(rng) ? 1 : -1;
                for (int j = 1; j <= c; ++j)
                    s[c + j] = (int8_t)((j & 1) ? -s[c - j] : s[c - j]);
            } else {
                for (int i = 0; i < L; ++i) s[i] = coin(rng) ? 1 : -1;
            }
            Corr C; corr_ref(C, s);
            long long E = energy_ref(s);
            int bad = 0;
            std::uniform_int_distribution<int> pick(0, m - 1);
            for (int f = 0; f < 5000; ++f) {
                int i = pick(rng);
                long long d;
                if (skew && i != c) { d = delta2(C, s, i, L - 1 - i); apply2(C, s, i, L - 1 - i); }
                else                { d = delta1(C, s, i);            apply1(C, s, i); }
                E += d;
                if (E != energy_ref(s)) ++bad;                    // exact vs O(L^2)
                if (skew && !skew_ok(s)) ++bad;                   // invariant holds
            }
            #pragma omp critical
            {
                mism += bad;
                printf("SELFTEST L=%d %s: 5000 flips, mismatches=%d %s\n",
                       L, skew ? "skew" : "full", bad, bad ? "FAIL" : "PASS");
            }
        }
        printf("SELFTEST %s (%d mismatches)\n", mism == 0 ? "PASS" : "FAIL", mism);
        return mism == 0 ? 0 : 1;
    }

    if (argc >= 4 && !strcmp(argv[1], "--bench")) {
        int L = atoi(argv[2]);
        double seconds = atof(argv[3]);
        bool skew = false;
        for (int i = 4; i + 1 < argc; ++i)
            if (!strcmp(argv[i], "--mode")) skew = !strcmp(argv[i + 1], "skew");
        if (skew && L % 2 == 0) { printf("skew mode needs odd L\n"); return 1; }
        omp_set_num_threads(24);
        const int NT = omp_get_max_threads();
        std::vector<long long> flips(NT, 0);
        std::vector<Best> bests(NT);
        auto t0 = std::chrono::steady_clock::now();
        #pragma omp parallel
        {
            int tid = omp_get_thread_num();
            tabu_search(L, skew, 0xC0FFEE0000000000ull + tid, seconds,
                        flips[tid], bests[tid]);
        }
        double el = std::chrono::duration<double>(
                        std::chrono::steady_clock::now() - t0).count();
        long long totFlips = 0; Best best = bests[0];
        for (int t = 0; t < NT; ++t) {
            totFlips += flips[t];
            if (bests[t].E < best.E) best = bests[t];
        }
        double mfps = totFlips / el;
        double F = ((double)L * L - (double)best.E) / 4.0;
        printf("L=%d mode=%s threads=%d time=%.2fs flips=%lld Mflips/sec=%.3f "
               "best E=%lld F=%.2f\n",
               L, skew ? "skew" : "full", NT, el, totFlips, mfps / 1e6,
               best.E, F);
        return 0;
    }

    printf("usage: labs_cpu.exe --selftest | --bench <L> <seconds> [--mode full|skew]\n");
    return 1;
}
