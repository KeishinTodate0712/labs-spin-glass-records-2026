// Padded forward and reversed spins permit contiguous loads for both neighbours at each lag.
struct State {
    int n = 0, e = 0;
    array<int, 3 * M> x{}, rev{};
    array<int, M> c{};
    explicit State(const Spins &s) {
        n = int(s.size());
        copy(s.begin(), s.end(), x.begin() + M);
        reverse_copy(s.begin(), s.end(), rev.begin() + M);
        e = correlations(x.data() + M, n, c.data());
    }
    int delta(int i) const {
        const int *a = x.data() + M + i, *b = rev.data() + M + n - 1 - i;
        const int q = -2 * a[0];
        int d = 0;
        for (int k = 1; k < n; ++k) {
            int dc = q * (a[k] + b[k]);
            d += dc * (2 * c[k] + dc);
        }
        return d;
    }
    void flip(int i, int d) {
        int *a = x.data() + M + i, *b = rev.data() + M + n - 1 - i;
        const int q = -2 * a[0];
        for (int k = 1; k < n; ++k)
            c[k] += q * (a[k] + b[k]);
        a[0] = -a[0];
        b[0] = -b[0];
        e += d;
    }
    Spins spins() const { return Spins(x.begin() + M, x.begin() + M + n); }
};
struct PairCache {
    array<int, M> single{};
    array<int, 2 * M> convolution{};
    explicit PairCache(const State &a) {
        const int *x = a.x.data() + M;
        for (int i = 0; i < a.n; ++i) {
            single[i] = a.delta(i);
            for (int j = 0; j < a.n; ++j)
                convolution[i + j] += x[i] * x[j];
        }
    }
    int delta(const State &a, int i, int j) const {
        const int *x = a.x.data() + M;
        const int k = j - i, sign = x[i] * x[j], q = 4 * sign;
        int product = 4 * sign * (a.c[k] + convolution[i + j] - 2 * sign);
        int joint = -2 * (x[i] * (x[i - k] + x[j]) + x[j] * (x[i] + x[j + k]));
        return single[i] + single[j] + 2 * product + q * (2 * (a.c[k] + joint) + q);
    }
};
struct Metrics {
    long long proposed = 0, accepted = 0, swaps = 0, exchanges = 0, tabu = 0, pairs = 0;
    int min_barrier = 1000000000, max_barrier = -1000000000, best = 1000000000;
};
void consider(Search &s, const State &a, const string &name, Metrics &m) {
    m.best = min(m.best, a.e);
    if (a.e < s.base)
        s.offer(a.x.data() + M, a.e, 0, name);
}
void polish(Search &s, State &a, Metrics &m, const string &label, int cap) {
    for (int step = 0; step < cap; ++step) {
        PairCache cache(a);
        int bi = -1, bj = -1, best = 0;
        for (int i = 0; i < a.n; ++i) {
            if (cache.single[i] < best) {
                best = cache.single[i];
                bi = i;
                bj = -1;
            }
            for (int j = i + 1; j < a.n; ++j) {
                int d = cache.delta(a, i, j);
                if (d < best) {
                    best = d;
                    bi = i;
                    bj = j;
                }
            }
        }
        m.pairs += a.n * (a.n - 1) / 2;
        if (bi < 0)
            break;
        a.flip(bi, cache.single[bi]);
        consider(s, a, label, m);
        if (bj >= 0) {
            a.flip(bj, a.delta(bj));
            consider(s, a, label, m);
        }
    }
}
void tabu_walk(Search &s, State &a, mt19937 &rng, Metrics &m, int steps, const string &name) {
    int expiry[M]{}, best = a.e;
    State elite = a;
    for (int t = 0; t < steps; ++t) {
        int delta = 1000000000, site = -1;
        for (int i = 0; i < a.n; ++i) {
            int d = a.delta(i);
            if ((expiry[i] <= t || a.e + d < best) && d < delta) {
                delta = d;
                site = i;
            }
        }
        if (site < 0)
            abort();
        a.flip(site, delta);
        expiry[site] = t + 4 + int(rng() % 19);
        ++m.tabu;
        consider(s, a, name, m);
        if (a.e < best) {
            best = a.e;
            elite = a;
        }
    }
    a = elite;
}
void temper(Search &s, State &start, mt19937 &rng, Metrics &m, int pass) {
    array<State, 4> replica{start, start, start, start};
    State elite = start;
    int order[4] = {0, 1, 2, 3};
    int barrier = 1000000000;
    for (int i = 0; i < s.n; ++i)
        barrier = min(barrier, start.delta(i));
    m.min_barrier = min(m.min_barrier, barrier);
    m.max_barrier = max(m.max_barrier, barrier);
    double hot = 250, cold = 15, mid = clamp(abs(barrier) / 3.0, 32., 70.);
    double temp[4] = {cold, mid, sqrt(hot * mid), hot};
    uniform_real_distribution<double> draw(0, 1);
    for (int sweep = 0; sweep < 64; ++sweep) {
        for (int j = 0; j < 4; ++j) {
            State &a = replica[order[j]];
            for (int u = 0; u < 64; ++u) {
                int i = int(rng() % s.n), d = a.delta(i);
                ++m.proposed;
                if (d <= 0 || draw(rng) < exp(-double(d) / temp[j])) {
                    a.flip(i, d);
                    ++m.accepted;
                    consider(s, a, "tempering", m);
                    if (a.e < elite.e)
                        elite = a;
                }
            }
        }
        for (int j = sweep % 2; j < 3; j += 2) {
            double log_ratio =
                (1 / temp[j] - 1 / temp[j + 1]) * (replica[order[j]].e - replica[order[j + 1]].e);
            ++m.swaps;
            if (log_ratio >= 0 || draw(rng) < exp(log_ratio)) {
                swap(order[j], order[j + 1]);
                ++m.exchanges;
            }
        }
    }
    // Quench a warm endpoint as well as retaining the best energy seen.
    State warm = replica[order[2 + (pass & 1)]];
    polish(s, warm, m, "tempering_quench", 12);
    start = warm.e < elite.e ? warm : elite;
}
void test_physics() {
    mt19937 rng(73191);
    int checks = 0;
    for (int n : {17, 32, 537, 588, 630}) {
        Spins x(n);
        for (auto &spin : x)
            spin = (rng() & 1) ? 1 : -1;
        State a(x);
        for (int t = 0; t < 120; ++t) {
            int i = rng() % n, j = rng() % n;
            while (i == j)
                j = rng() % n;
            if (i > j)
                swap(i, j);
            PairCache c(a);
            int d = c.delta(a, i, j);
            x[i] = -x[i];
            int d1 = a.delta(i), prior = a.e;
            a.flip(i, d1);
            if (exact(x) != a.e)
                abort();
            ++checks;
            x[j] = -x[j];
            a.flip(j, a.delta(j));
            int reference[M]{};
            int e = correlations(x.data(), n, reference);
            if (a.e != prior + d || e != a.e ||
                !equal(reference + 1, reference + n, a.c.begin() + 1))
                abort();
            ++checks;
        }
    }
    cout << "Single/pair flips: " << checks
         << " direct energy comparisons with correlation checks, zero mismatches." << endl;
}
void run_physics(vector<Search> &jobs, int pass) {
    restore_hits(jobs);
#pragma omp parallel for schedule(dynamic, 1)
    for (int z = 0; z < int(jobs.size()); ++z) {
        auto &s = jobs[z];
        if (s.n > 620)
            continue;
        restore(s);
        auto seeds = s.top;
        vector<Seed> donors;
        for (auto &it : s.by_period)
            if (prime(it.first))
                donors.push_back(it.second);
        sort(donors.begin(), donors.end(), [](const Seed &a, const Seed &b) { return a.e < b.e; });
        mt19937 rng(9901 + s.n * 137 + pass * 99991);
        Metrics m;
        for (auto &seed : seeds) {
            State a(seed.x);
            consider(s, a, seed.method, m);
            temper(s, a, rng, m, pass);
            polish(s, a, m, "polish", 12);
            tabu_walk(s, a, rng, m, 70, "tabu");
            polish(s, a, m, "tabu_polish", 12);
            vector<const Seed *> options;
            for (auto &b : donors)
                if (seed.period != b.period)
                    options.push_back(&b);
            if (options.empty())
                abort();
            const Seed &donor = *options[rng() % min<size_t>(4, options.size())];
            Spins child = a.spins();
            int length = 4 + rng() % (pass % 3 == 0 ? s.n / 2 : 30);
            int pos = rng() % (s.n - length + 1);
            copy_n(donor.x.begin() + pos, length, child.begin() + pos);
            State cross(child);
            consider(s, cross, "crossover", m);
            tabu_walk(s, cross, rng, m, 50, "crossover_tabu");
            polish(s, cross, m, "crossover_polish", 12);
        }
#pragma omp critical(log_io)
        cout << "physics pass=" << pass << " L=" << s.n << " seeds=" << seeds.size()
             << " best=" << m.best << " hits=" << s.hits.size() << " min_delta=" << m.min_barrier
             << " max_delta=" << m.max_barrier << " pt=" << m.accepted << "/" << m.proposed
             << " swaps=" << m.exchanges << "/" << m.swaps << " tabu=" << m.tabu
             << " pairs=" << m.pairs << endl;
    }
}
// Walk the splice point for every one-bit insertion/deletion. Consecutive
// outputs differ in one spin (deletion) or two adjacent spins (insertion).
void splice(Search &s, const Seed &src, Metrics &m) {
    Spins v = src.x;
    int target = s.n;
    string label = "splice_" + to_string(v.size()) + "_" + to_string(src.period);
    auto save = [&](const State &a) {
        if (a.e <= max(s.base, s.cutoff()))
            s.offer(a.x.data() + M, a.e, src.period, label);
    };
    if (int(v.size()) == target + 1) {
        State a(Spins(v.begin() + 1, v.end()));
        save(a);
        for (int i = 0; i < target; ++i)
            if (v[i] != v[i + 1]) {
                a.flip(i, a.delta(i));
                save(a);
            }
    } else if (int(v.size()) == target - 1) {
        for (int b : {-1, 1}) {
            Spins y{b};
            y.insert(y.end(), v.begin(), v.end());
            State a(y);
            save(a);
            for (int i = 0; i < int(v.size()); ++i)
                if (b != v[i]) {
                    a.flip(i, a.delta(i));
                    a.flip(i + 1, a.delta(i + 1));
                    save(a);
                }
        }
    }
}
void continuation(vector<Search> &jobs, int rounds) {
    restore_hits(jobs);
    map<int, vector<Seed>> published;
    string line;
    ifstream f("data/seeds_2026.tsv");
    while (getline(f, line)) {
        istringstream row(line);
        int n, e, skew;
        string merit, src, b;
        if (!(row >> n >> e >> merit >> skew))
            continue;
        b = line.substr(line.find_last_of('\t') + 1);
        if (n < 536 || n > 631)
            continue;
        auto x = decode(b);
        if (int(x.size()) != n || exact(x) != e)
            abort();
        published[n].push_back({e, 0, src, x, canonical(x)});
    }
    for (auto &s : jobs)
        restore(s);
    ifstream records(result);
    while (getline(records, line)) {
        istringstream row(line);
        int n, e;
        string merit, method, b;
        if (!(row >> n >> e >> merit >> method >> b))
            continue;
        auto x = decode(b);
        for (auto &s : jobs)
            if (s.n == n)
                s.offer(x.data(), e, 0, method);
    }
    for (int t = 0; t < rounds; ++t) {
        auto by_n = published;
        for (auto &s : jobs)
            by_n[s.n].insert(by_n[s.n].end(), s.top.begin(), s.top.end());
        const auto &input = by_n;
#pragma omp parallel for schedule(dynamic, 1)
        for (int k = 0; k < int(jobs.size()); ++k) {
            Search &s = jobs[k];
            Metrics m;
            for (int neighbor : {s.n - 1, s.n + 1}) {
                auto it = input.find(neighbor);
                if (it == input.end())
                    continue;
                for (auto &seed : it->second)
                    splice(s, seed, m);
            }
            auto seeds = s.top;
            for (auto &seed : seeds) {
                State a(seed.x);
                // Store a polished endpoint even if it qualifies only for the beam.
                polish(s, a, m, "splice_polish", 8);
                if (a.e < seed.e)
                    s.offer(a.x.data() + M, a.e, seed.period, "splice_polish");
            }
#pragma omp critical(log_io)
            cout << "splice round=" << t << " L=" << s.n << " best=" << s.top.front().e
                 << " hits=" << s.hits.size() << endl;
        }
    }
}
void gap_search(vector<Search> &jobs) {
    restore_hits(jobs);
    map<int, vector<Seed>> pool;
    ifstream f("data/seeds_2026.tsv");
    string line;
    while (getline(f, line)) {
        istringstream row(line);
        int n, e;
        if (!(row >> n >> e) || n < 503 || n > 665)
            continue;
        auto x = decode(line.substr(line.find_last_of('\t') + 1));
        if (int(x.size()) != n)
            abort();
        // Independent integer check, with a dynamic buffer for donor lengths beyond M.
        vector<int> c(n);
        if (correlations(x.data(), n, c.data()) != e)
            abort();
        pool[n].push_back({e, 0, "published", x, canonical(x)});
    }
    for (auto &s : jobs) {
        restore(s);
        pool[s.n].insert(pool[s.n].end(), s.top.begin(), s.top.end());
    }
    ifstream records(result);
    while (getline(records, line)) {
        istringstream row(line);
        int n, e;
        string merit, label, b;
        if (!(row >> n >> e >> merit >> label >> b))
            continue;
        auto x = decode(b);
        for (auto &s : jobs)
            if (s.n == n)
                s.offer(x.data(), e, 0, label);
    }
    for (auto &s : jobs)
        pool[s.n].insert(pool[s.n].end(), s.top.begin(), s.top.end());
    const auto &input = pool;
#pragma omp parallel for schedule(dynamic, 1)
    for (int k = 0; k < int(jobs.size()); ++k) {
        Search &s = jobs[k];
        Metrics m;
        for (auto &bin : input) {
            int size = bin.first, d = abs(size - s.n);
            if (d == 0 || d > 34)
                continue;
            set<string> seen;
            for (auto &parent : bin.second) {
                if (!seen.insert(parent.key).second)
                    continue;
                const auto &x = parent.x;
                Spins y;
                string label = (size > s.n ? "gap_delete_" : "gap_duplicate_") + to_string(size);
                if (size > s.n)
                    y.assign(x.begin() + d, x.end());
                else {
                    y.assign(x.begin(), x.begin() + d);
                    y.insert(y.end(), x.begin(), x.end());
                }
                State a(y);
                auto save = [&]() {
                    if (a.e <= max(s.base, s.cutoff()))
                        s.offer(a.x.data() + M, a.e, parent.period, label);
                };
                save();
                int steps = size > s.n ? s.n : size - d;
                for (int i = 0; i < steps; ++i)
                    if (x[i] != x[i + d]) {
                        int pos = size > s.n ? i : i + d;
                        a.flip(pos, a.delta(pos));
                        save();
                    }
            }
        }
        auto best = s.top;
        for (auto &seed : best) {
            State a(seed.x);
            polish(s, a, m, "gap_polish", 10);
            if (a.e < seed.e)
                s.offer(a.x.data() + M, a.e, seed.period, "gap_polish");
        }
#pragma omp critical(log_io)
        cout << "gap L=" << s.n << " best=" << s.top.front().e << " hits=" << s.hits.size() << endl;
    }
}
void intervals(vector<Search> &jobs) {
    restore_hits(jobs);
    for (auto &s : jobs)
        restore(s);
    ifstream f(result);
    string line;
    while (getline(f, line)) {
        istringstream row(line);
        int n, e;
        string merit, label, b;
        if (!(row >> n >> e >> merit >> label >> b))
            continue;
        auto x = decode(b);
        for (auto &s : jobs)
            if (s.n == n)
                s.offer(x.data(), e, 0, label);
    }
#pragma omp parallel for schedule(dynamic, 1)
    for (int j = 0; j < int(jobs.size()); ++j) {
        Search &s = jobs[j];
        auto seeds = s.top;
        Metrics m;
        for (size_t h = 0; h < 4; ++h) {
            const Seed &seed = seeds[h];
            State initial(seed.x);
            for (int center = 0; center <= 2 * (s.n - 1); ++center)
                for (int sign : {-1, 1}) {
                    State a = initial;
                    for (int left = center / 2, right = (center + 1) / 2; left >= 0 && right < s.n;
                         --left, ++right) {
                        if (seed.x[left] == sign * seed.x[right])
                            continue;
                        a.flip(left, a.delta(left));
                        if (left != right)
                            a.flip(right, a.delta(right));
                        if (a.e <= max(s.base, s.cutoff()))
                            s.offer(a.x.data() + M, a.e, seed.period, "interval_reverse");
                    }
                }
        }
        auto best = s.top;
        for (auto &seed : best) {
            State a(seed.x);
            polish(s, a, m, "interval_polish", 8);
        }
#pragma omp critical(log_io)
        cout << "interval L=" << s.n << " best=" << s.top.front().e << " hits=" << s.hits.size()
             << endl;
    }
}
