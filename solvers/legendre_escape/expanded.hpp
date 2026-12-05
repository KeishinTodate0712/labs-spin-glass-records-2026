void restore(Search &s) {
    ifstream f(prefix + "seeds_" + to_string(s.n) + ".tsv");
    string kind, method, b;
    int e, p;
    while (f >> kind >> e >> p >> method >> b) {
        auto x = decode(b);
        if (int(x.size()) != s.n || exact(x) != e)
            abort();
        Seed seed{e, p, method, x, canonical(x)};
        if (kind == "top")
            s.top.push_back(seed);
        else
            s.by_period[p] = seed;
    }
    if (s.top.size() != 10)
        abort();
}
void restore_hits(vector<Search> &jobs) {
    ifstream f(result);
    string line;
    while (getline(f, line)) {
        istringstream in(line);
        int n, e;
        string merit, method, b;
        if (!(in >> n >> e >> merit >> method >> b))
            continue;
        for (auto &s : jobs)
            if (s.n == n)
                s.hits.insert(canonical(decode(b)));
    }
}
void expanded(Search &s) {
    int n = s.n;
    for (int p = 3; 100 * p <= 135 * n; p += 2)
        if (prime(p) && 100 * p >= 17 * n) {
            for (int z : {1, -1}) {
                auto a = character(p, z);
                for (int kind = 0; kind < 2; ++kind) {
                    Spins x(4 * p);
                    int signs[4] = {1, 1, -1, kind == 0 ? -1 : 1};
                    for (int i = 0; i < 4 * p; ++i)
                        x[i] = a[i % p] * signs[i % 4];
                    sweep(s, x, p,
                          "period4_" + to_string(kind) + "_" + to_string(p) + "_" + to_string(z),
                          false);
                }
            }
        }
    // Independent symbols at successive zeros, including the case of a repeated zero in the
    // extension.
    for (int p = 3; 100 * p <= 135 * n; p += 2)
        if (prime(p) && 100 * p >= 65 * n) {
            auto a = character(p, 1);
            Spins x = a;
            x.insert(x.end(), a.begin(), a.end());
            x[p] = -1;
            sweep(s, x, p, "alternating_zero_" + to_string(p), false);
        }
    for (int a = 3; 100 * a * a <= 135 * n; a += 2)
        if (prime(a)) {
            for (int b = a + 2; 100 * a * b <= 135 * n; b += 2)
                if (prime(b) && 100 * a * b >= 65 * n) {
                    auto u = character(a, 0), v = character(b, 0);
                    Spins x(a * b);
                    // At multiples of each factor use one of +/-1, +/- the surviving character.
                    for (int ra = 0; ra < 4; ++ra)
                        for (int rb = 0; rb < 4; ++rb)
                            for (int z : {-1, 1}) {
                                if ((ra == 0 || ra == 2) && (rb == 1 || rb == 2))
                                    continue; // first-pass variants
                                for (int i = 0; i < a * b; ++i) {
                                    int aa = u[i % a], bb = v[i % b];
                                    if (aa && bb)
                                        x[i] = aa * bb;
                                    else if (!i)
                                        x[i] = z;
                                    else if (!aa)
                                        x[i] = (ra < 2 ? 1 : bb) * (ra % 2 ? -1 : 1);
                                    else
                                        x[i] = (rb < 2 ? 1 : aa) * (rb % 2 ? -1 : 1);
                                }
                                sweep(s, x, a * b,
                                      "jacobi_ext_" + to_string(a) + "x" + to_string(b) + "_" +
                                          to_string(ra) + "_" + to_string(rb) + "_" + to_string(z),
                                      false);
                            }
                }
        }
}
void phase_tails(Search &s) {
    int n = s.n;
    for (int p = 3; 100 * p <= 65 * n; p += 2)
        if (prime(p) && 100 * p >= 18 * n) {
            for (int kind = 0; kind < 2; ++kind) {
                if (kind == 0 && (100 * p < 38 * n || 100 * p > 60 * n))
                    continue;
                if (kind == 1 && (100 * p < 18 * n || 100 * p > 34 * n))
                    continue;
                auto a = character(p, 1);
                Spins x(4 * p);
                int signs[4] = {1, 1, -1, kind ? 1 : -1};
                for (int i = 0; i < 4 * p; ++i)
                    x[i] = a[i % p] * signs[i % 4];
                for (int mask = 0; mask < 16; ++mask) {
                    for (int j = 0; j < 4; ++j)
                        x[j * p] = (mask & (1 << j)) ? 1 : -1;
                    string label = "phasezeros_" + to_string(p) + "_" + to_string(kind) + "_" +
                                   to_string(mask);
                    sweep(s, x, p, label, false);
                    sweep(s, x, p, "tail_" + label, true);
                }
            }
        }
}
void interleaved(Search &s) {
    // Separate rotations for the even and odd subsequences. A common shift is
    // covered by the outer rotation; d enumerates their relative displacement.
    int n = s.n;
    for (int p = 3; 100 * p <= 55 * n; p += 2)
        if (prime(p) && 100 * p >= 40 * n) {
            for (int z : {1, -1}) {
                auto a = character(p, z);
                Spins x(4 * p);
                for (int d = 0; d < p; ++d) {
                    for (int alt = 0; alt <= 1; ++alt) {
                        for (int i = 0; i < 2 * p; ++i) {
                            int sign = (alt && (i & 1)) ? -1 : 1;
                            x[2 * i] = sign * a[i % p];
                            x[2 * i + 1] = sign * a[(i + d) % p];
                        }
                        string method = "interleave_" + to_string(p) + "_" + to_string(z) + "_" +
                                        to_string(d) + "_" + to_string(alt);
                        // Rotations by 2p change at most a global sign.
                        sweep(s, x, p, method, false, 2 * p);
                    }
                }
            }
        }
}
void quartic(Search &s) {
    int n = s.n;
    for (int p = 5; 100 * p <= 125 * n; p += 4)
        if (prime(p) && 100 * p >= 19 * n) {
            int g = 2;
            vector<int> log(p);
            for (; g < p; ++g) {
                int x = 1, k = 0;
                do {
                    log[x] = k++;
                    x = (x * g) % p;
                } while (x != 1);
                if (k == p - 1)
                    break;
            }
            for (int phase = 0; phase < 2; ++phase)
                for (int zero : {1, -1}) {
                    Spins a(p);
                    a[0] = zero;
                    for (int i = 1; i < p; ++i)
                        a[i] = ((log[i] + phase) % 4 < 2) ? 1 : -1;
                    string method =
                        "quartic_" + to_string(p) + "_" + to_string(phase) + "_" + to_string(zero);
                    if (100 * p >= 65 * n)
                        sweep(s, a, p, method, false);
                    for (int kind = 0; kind < 2; ++kind) {
                        if (kind == 0 && (100 * p < 39 * n || 100 * p > 60 * n))
                            continue;
                        if (kind == 1 && (100 * p < 19 * n || 100 * p > 32 * n))
                            continue;
                        Spins x(4 * p);
                        int sign[4] = {1, 1, -1, kind ? 1 : -1};
                        for (int i = 0; i < 4 * p; ++i)
                            x[i] = a[i % p] * sign[i % 4];
                        sweep(s, x, p, method + "_phase" + to_string(kind), false);
                    }
                }
        }
}
struct MaskFamily {
    int width, neg;
    Spins mask;
};
vector<MaskFamily> masks() {
    vector<MaskFamily> out;
    for (int n : {3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16})
        for (int neg : {0, 1}) {
            map<pair<int, int>, Spins> ranked;
            set<int> seen;
            for (int mask = 0; mask < (1 << n); ++mask) {
                if (seen.count(mask))
                    continue;
                Spins x(neg ? 2 * n : n);
                for (int j = 0; j < int(x.size()); ++j)
                    x[j] = ((mask >> (j % n)) & 1 ? 1 : -1) * ((neg && j >= n) ? -1 : 1);
                int period = int(x.size());
                bool primitive = true;
                for (int k = 1; k < period; ++k)
                    if (!(period % k)) {
                        bool same = true;
                        for (int j = k; j < period; ++j)
                            if (x[j] != x[j - k]) {
                                same = false;
                                break;
                            }
                        if (same) {
                            primitive = false;
                            break;
                        }
                    }
                for (int r = 0; r < period; ++r)
                    for (int rev : {-1, 1}) {
                        int code = 0;
                        for (int j = 0; j < n; ++j)
                            if (x[(period + r + rev * j) % period] > 0)
                                code |= 1 << j;
                        seen.insert(code);
                        seen.insert(code ^ ((1 << n) - 1));
                    }
                if (!primitive)
                    continue;
                int score = 0;
                for (int k = 1; k < n; ++k) {
                    int d = 0;
                    for (int j = 0; j < n; ++j)
                        d += x[j] * x[(j + k) % period];
                    score += d * d;
                }
                ranked[{score, mask}] = x;
            }
            int count = 0;
            for (auto &item : ranked) {
                if (count++ == 12)
                    break;
                out.push_back({n, neg, item.second});
            }
        }
    return out;
}
void multipliers(Search &s, const vector<MaskFamily> &families) {
    for (auto &family : families) {
        int n = s.n, m = family.width;
        for (int p = 3; 100 * m * p < 125 * n; p += 2)
            if (prime(p) && 100 * m * p > 78 * n && m % p) {
                for (int z : {1, -1}) {
                    auto a = character(p, z);
                    int q = int(family.mask.size());
                    Spins x(p * q);
                    for (int i = 0; i < p * q; ++i)
                        x[i] = a[i % p] * family.mask[i % q];
                    string label =
                        "mask_" + to_string(p) + "_" + bits(family.mask) + "_" + to_string(z);
                    sweep(s, x, p, label, false, m * p);
                }
            }
    }
    for (int p = 3; 100 * p <= 54 * s.n; p += 2)
        if (prime(p) && ((100 * p >= 20 * s.n && 100 * p <= 29 * s.n) || 100 * p >= 43 * s.n)) {
            for (int z : {-1, 1}) {
                auto a = character(p, z);
                Spins x(4 * p);
                for (int d = 0; d < p; ++d) {
                    for (int j = 0; j < 2 * p; ++j) {
                        x[2 * j] = a[j % p];
                        x[2 * j + 1] = (j % 2 ? -1 : 1) * a[(j + d) % p];
                    }
                    sweep(s, x, p,
                          "halfphase_" + to_string(p) + "_" + to_string(z) + "_" + to_string(d),
                          false, 4 * p);
                }
            }
        }
}
