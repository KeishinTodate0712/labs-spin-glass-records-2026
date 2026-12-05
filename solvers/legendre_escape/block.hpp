// Exact local search on a chosen set of spins: the energy as a function of
// flip indicators is multilinear of degree four. A subset zeta transform
// evaluates the energy of every subset without re-scoring the full sequence.
int two_change(const State &a, int i, int j) {
    const int *x = a.x.data() + M;
    return 4 * x[i] * x[j];
}
int one_change(const State &a, int i, int lag) {
    const int *x = a.x.data() + M;
    return -2 * x[i] * (x[i - lag] + x[i + lag]);
}
vector<int> block_energies(const State &a, const PairCache &cache, const vector<int> &idx) {
    int k = int(idx.size());
    vector<int> table(1 << k);
    table[0] = a.e;
    for (int u = 0; u < k; ++u) {
        int i = idx[u], U = 1 << u;
        table[U] = cache.single[i];
        for (int v = u + 1; v < k; ++v) {
            int j = idx[v], V = 1 << v, ij = j - i, w = two_change(a, i, j);
            table[U | V] = cache.delta(a, i, j) - cache.single[i] - cache.single[j];
            for (int t = v + 1; t < k; ++t) {
                int h = idx[t], T = 1 << t, ih = h - i, jh = h - j;
                int wih = two_change(a, i, h), wjh = two_change(a, j, h);
                int triple = one_change(a, h, ij) * w + one_change(a, j, ih) * wih +
                             one_change(a, i, jh) * wjh;
                if (ij == jh)
                    triple += w * wjh;
                table[U | V | T] = 2 * triple;
                for (int b = t + 1; b < k; ++b) {
                    int l = idx[b];
                    if (l - h == ij)
                        table[U | V | T | (1 << b)] = 4 * w * two_change(a, h, l);
                }
            }
        }
    }
    for (int stride = 1; stride < int(table.size()); stride *= 2)
        for (int off = 0; off < int(table.size()); off += 2 * stride)
            for (int mask = 0; mask < stride; ++mask)
                table[off + stride + mask] += table[off + mask];
    return table;
}
void test_blocks() {
    mt19937 rng(914);
    int count = 0;
    for (int n : {20, 80, 542, 619}) {
        Spins x(n);
        for (auto &spin : x)
            spin = (rng() & 1) ? 1 : -1;
        State a(x);
        PairCache cache(a);
        vector<int> idx = {1, 2, 3, 4, 5, 6, 8, 11};
        auto energy = block_energies(a, cache, idx);
        for (int mask = 0; mask < int(energy.size()); ++mask) {
            auto v = x;
            for (int j = 0; j < int(idx.size()); ++j)
                if (mask & (1 << j))
                    v[idx[j]] *= -1;
            if (exact(v) != energy[mask])
                abort();
            ++count;
        }
    }
    cout << "Quartic block: " << count << " direct energy comparisons, zero mismatches." << endl;
}
void blocks(vector<Search> &jobs, int trials) {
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
            if (n == s.n)
                s.offer(x.data(), e, 0, label);
    }
#pragma omp parallel for schedule(dynamic, 1)
    for (int job = 0; job < int(jobs.size()); ++job) {
        Search &s = jobs[job];
        auto seeds = s.top;
        mt19937 rng(8137 + s.n + trials * 821);
        long long evaluated = 0;
        for (auto &seed : seeds) {
            State a(seed.x);
            PairCache cache(a);
            vector<int> order(s.n);
            iota(order.begin(), order.end(), 0);
            vector<int> rank(s.n);
            for (int t = 0; t < trials; ++t) {
                int noise = t == 0 ? 0 : 150 + int(rng() % 1200);
                int anchor = order[rng() % 16];
                for (int i = 0; i < s.n; ++i) {
                    int affinity = t % 3 && i != anchor
                                       ? cache.delta(a, min(i, anchor), max(i, anchor)) -
                                             cache.single[i] - cache.single[anchor]
                                       : 0;
                    rank[i] = cache.single[i] + affinity + (noise ? int(rng() % noise) : 0);
                }
                partial_sort(order.begin(), order.begin() + 16, order.end(),
                             [&](int i, int j) { return rank[i] < rank[j]; });
                vector<int> idx(order.begin(), order.begin() + 16);
                sort(idx.begin(), idx.end());
                auto energy = block_energies(a, cache, idx);
                evaluated += energy.size();
                int best_mask = 0;
                for (int mask = 1; mask < int(energy.size()); ++mask) {
                    int e = energy[mask];
                    if (e < energy[best_mask])
                        best_mask = mask;
                    if (e >= s.base)
                        continue;
                    Spins x = a.spins();
                    for (int j = 0; j < 16; ++j)
                        if (mask & (1 << j))
                            x[idx[j]] *= -1;
                    s.offer(x.data(), e, seed.period, "quartic_block");
                }
                if (best_mask) {
                    for (int j = 0; j < 16; ++j)
                        if (best_mask & (1 << j))
                            a.flip(idx[j], a.delta(idx[j]));
                    if (a.e != energy[best_mask])
                        abort();
                    cache = PairCache(a);
                    s.offer(a.x.data() + M, a.e, seed.period, "quartic_block");
                }
            }
        }
#pragma omp critical(log_io)
        cout << "block L=" << s.n << " best=" << s.top.front().e << " hits=" << s.hits.size()
             << " evaluations=" << evaluated << endl;
    }
}
