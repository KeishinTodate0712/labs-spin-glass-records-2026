// Reuse v1's tested AVX2 correlation kernel, elastic shifts, tabu and continuation.
#define main prior_audit_entry
#include "../audit_polish/audit_polish.cpp"
#undef main
#include <cmath>
#include <map>

namespace frontier {
constexpr int lo = 525, hi = 670;
static_assert(hi + 8 < spin_stride);
const std::string folder = "solvers/v11_long_frontier/";
const std::string records = "results/v11_long_frontier_records.tsv";
using Pools = std::array<Pool, hi + 1>;
using Scores = std::array<int, hi + 1>;

void capture(const State& state, const Candidate& origin, Work& work, const char* step) {
    if (state.e >= work.threshold) return;
    Candidate c{state.spins(), state.e, origin.root, origin.parent, origin.e, step};
    work.record(c, origin.e, step, false);
}

// Reversing a wider interval changes just its two new endpoints relative
// to the previous reversal around that center. This scores all spans exactly.
Candidate neighborhoods(const Candidate& start, int span, Work& work) {
    Candidate best = start;
    State initial(start.spins);
    const int n = initial.length;
    auto visit = [&](const State& s, const char* name) {
        capture(s, start, work, name);
        if (s.e < best.e) best = {s.spins(), s.e, start.root, n, start.e, name};
    };
    for (int center = 1; center < 2*n-2; ++center) {
        State s = initial;
        for (int left = (center-1)/2, right = center-left;
             left >= 0 && right < n && right-left < span; --left, ++right) {
            if (s.bits()[left] == s.bits()[right]) continue;
            s.evaluate<true>(variable_move(s, left, right, false, Kind::pair));
            visit(s, "reverse");
        }
    }
    // Adjacent maximal runs A^i B^j become B^j A^i even when i != j.
    for (int left = 0; left < n;) {
        int mid = left + 1;
        while (mid < n && start.spins[mid] == start.spins[left]) ++mid;
        int right = mid;
        while (right < n && start.spins[right] == start.spins[mid]) ++right;
        if (mid < n) {
            State s = initial;
            for (int i = left, j = right-1; i < j; ++i, --j)
                if (s.bits()[i] != s.bits()[j])
                    s.evaluate<true>(variable_move(s, i, j, false, Kind::pair));
            visit(s, "run-swap");
        }
        left = mid;
    }
    for (int i = 0; i < n-2; ++i) {
        for (int k = i+2; k < std::min(n, i+8); ++k) {
            for (int j = i+1; j < k; ++j) {
                Move m;
                m.add(i); m.add(j); m.add(k);
                const int e = initial.e + initial.evaluate<false>(m);
                if (e >= std::max(best.e, work.threshold)) continue;
                State trial = initial;
                trial.evaluate<true>(m);
                if (e != trial.e) throw std::runtime_error("Triple prediction mismatch");
                visit(trial, "cluster-three");
            }
        }
    }
    return best;
}

Candidate temper(const Candidate& start, Random& rng, Work& work) {
    State first(start.spins);
    std::array<State, 4> replica{first, first, first, first};
    std::array<int, 4> order{0,1,2,3};
    const std::array<double, 4> temp{25., 85., 220., 480.};
    std::uniform_real_distribution<double> draw(0., 1.);
    Candidate best = start;
    for (int sweep = 0; sweep < 72; ++sweep) {
        for (int r = 0; r < 4; ++r) {
            State& s = replica[order[r]];
            for (int t = 0; t < 48; ++t) {
                int i = rng() % s.length;
                Move m;
                m.add(i);
                if (t % 8 == 0) {
                    int j = (i + 1 + rng()%4) % s.length;
                    int k = (j + 1 + rng()%4) % s.length;
                    m.add(j); m.add(k);
                } else if (t % 4 == 0) {
                    m.add((i + 1 + rng()%(s.length-1)) % s.length);
                }
                int delta = s.evaluate<false>(m);
                if (delta > 0 && draw(rng) >= std::exp(-delta/temp[r])) {
                    if (s.e + delta < work.threshold) {
                        State trial = s;
                        trial.evaluate<true>(m);
                        capture(trial, start, work, "PT-proposal");
                    }
                    continue;
                }
                s.evaluate<true>(m);
                capture(s, start, work, "PT");
                if (s.e < best.e) best = {s.spins(), s.e, start.root, s.length, start.e, "PT"};
            }
        }
        for (int r = sweep%2; r < 3; r += 2) {
            double logp = (1/temp[r]-1/temp[r+1]) * (replica[order[r]].e-replica[order[r+1]].e);
            if (logp >= 0 || draw(rng) < std::exp(logp)) std::swap(order[r], order[r+1]);
        }
    }
    auto& warm = replica[order[2]];
    Candidate quenched{warm.spins(), warm.e, start.root, warm.length, start.e, "PT-quench"};
    quenched = relax(quenched, false, 10, 2, 0, rng, work);
    return best.e <= quenched.e ? best : quenched;
}

Candidate lift(Candidate c) {
    // Bring shorter v1 and JKS roots into range, selecting the better exact
    // sign at each extension, while preserving the entire original sequence.
    auto corr = corr_reference(c.spins);
    while (c.spins.size() < lo) {
        int n = static_cast<int>(c.spins.size()), dot = 0;
        for (int k = 1; k < n; ++k) dot += corr[k] * c.spins[n-k];
        int sign = dot > 0 ? -1 : 1;
        c.e += n - 2*std::abs(dot);
        corr.push_back(0);
        for (int k = 1; k <= n; ++k) corr[k] += sign * c.spins[n-k];
        c.spins.push_back(sign);
    }
    if (energy(corr_reference(c.spins)) != c.e) throw std::runtime_error("Seed lift mismatch");
    return c;
}

struct Archive {
    Scores baseline{};
    Pools seeds, pool;
    std::array<std::set<std::string>, hi+1> seen;
    std::ofstream out;
    Archive() {
        std::string line;
        std::ifstream ref(folder + "audited_long_525_670.tsv");
        while (std::getline(ref, line)) {
            std::istringstream row(line);
            int n, e;
            if (row >> n >> e && n >= lo && n <= hi) baseline[n] = e;
        }
        for (bool resume : {false, true}) {
            std::ifstream in(resume ? records : folder + "seeds.tsv");
            while (std::getline(in, line)) {
                if (line.empty() || line[0]=='#') continue;
                std::istringstream row(line);
                int n, e;
                std::string source, bits;
                if (!(row >> n >> e >> source >> bits) || n <= 0 || n > hi ||
                    static_cast<int>(bits.size()) != n || bits.find_first_not_of("01") != std::string::npos)
                    throw std::runtime_error("Bad seed/record");
                Spins x;
                for (char b : bits) x.push_back(b=='1' ? 1 : -1);
                Candidate c{std::move(x), e, n, n, e, source};
                c = lift(std::move(c));
                int target = static_cast<int>(c.spins.size());
                if (resume) {
                    if (e >= baseline[n]) throw std::runtime_error("Invalid checkpoint");
                    seen[n].insert(bits);
                } else seeds[target].push_back(c);
                admit(pool[target], std::move(c), 4, 3);
            }
        }
        for (int n = lo; n <= hi; ++n)
            if (!baseline[n] || seeds[n].empty()) throw std::runtime_error("Incomplete coverage");
        bool empty = std::ifstream(records, std::ios::ate | std::ios::binary).tellg() <= 0;
        out.open(records, std::ios::app);
        if (empty) out << "# L\tE\tF\tseq01\n";
        if (!out) throw std::runtime_error("Cannot open results");
    }
    void save(int n, Work& work) {
        auto write = [&](const Event& event) {
            const Candidate& c = event.candidate;
            std::string bits = encode(c.spins);
            if (!seen[n].insert(bits).second) return;
            if (c.e >= baseline[n] || c.spins.size() != n || c.e != energy(corr_reference(c.spins)))
                throw std::runtime_error("Record validation failed");
            out << n << '\t' << c.e << '\t' << std::fixed << std::setprecision(10)
                << n*n/(2.*c.e) << '\t' << bits << '\n';
            admit(pool[n], c, 4, 3);
        };
        for (const auto& v : work.events) write(v);
        for (const auto& v : work.trials) write(v);
        for (auto& c : work.pool) admit(pool[n], std::move(c), 4, 3);
        out.flush();
        if (!out) throw std::runtime_error("Record write failed");
    }
};

void campaign(Archive& archive, int rounds, int start_phase) {
    for (int phase = start_phase; phase < start_phase+rounds; ++phase) {
        const Pools previous = archive.pool;
        #pragma omp parallel for schedule(dynamic,1)
        for (int ix = 0; ix <= hi-lo; ++ix) {
            // Both priority zones receive workers at the beginning of each wave.
            int n = lo + (ix*59) % (hi-lo+1);
            Random rng(0x1245efU + 65537U*phase + n);
            Work w;
            w.threshold = archive.baseline[n];
            Pool tasks;
            if (!phase) tasks = archive.seeds[n];
            else {
                tasks.push_back(previous[n].front());
                Pool edited;
                for (int d : {-2,-1,1,2}) {
                    int p = n-d;
                    if (p < lo || p > hi) continue;
                    for (const auto& root : previous[p]) {
                        Continuation cont{{},{},w,root,n,2};
                        propagate(cont,d);
                        for (auto& c : cont.raw_full) admit(edited,std::move(c),3,3);
                        for (auto& c : cont.raw_skew) admit(edited,std::move(c),3,3);
                    }
                }
                tasks.insert(tasks.end(), edited.begin(), edited.end());
            }
            std::set<std::string> visited;
            for (auto c : tasks) {
                if (!visited.insert(canonical_bits(c.spins)).second) continue;
                c = neighborhoods(c, phase ? 44 : 16, w);
                c = relax(c,false,phase ? 52 : 16,phase ? 8 : 3,0,rng,w);
                c = temper(c,rng,w);
                if (is_skew(c.spins)) c = relax(c,true,32,3,0,rng,w);
                admit(w.pool,std::move(c),4,3);
            }
            #pragma omp critical(long_output)
            archive.save(n,w);
        }
        int count = 0, rows = 0;
        for (const auto& s : archive.seen) { count += !s.empty(); rows += static_cast<int>(s.size()); }
        std::cout << "phase=" << phase << " strict_lengths=" << count << " sequences=" << rows << std::endl;
    }
}
#include "structured.hpp"
#include "surgery.hpp"
#include "fold.hpp"
#include "beam.hpp"
#include "completion.hpp"
#include "relink.hpp"

int test_frontier() {
    if(selftest()) return 1;
    Random rng(0x1901);
    for(int n:{23,669,670}) {
        Spins x(n);
        for(auto& v:x) v=rng()%2 ? 1:-1;
        State s(x);
        for(int t=0;t<80;++t) {
            int i=rng()%(n-7), j=i+1+rng()%3, k=j+1+rng()%3;
            Move m; m.add(i); m.add(j); m.add(k);
            int predicted=s.e+s.evaluate<false>(m);
            s.evaluate<true>(m);
            x[i]*=-1; x[j]*=-1; x[k]*=-1;
            if(predicted!=s.e || energy(corr_reference(x))!=s.e || s.spins()!=x)
                throw std::runtime_error("Three-flip self-test failed");
        }
    }
    Spins x(23);
    for(auto& v:x) v=rng()%2 ? 1:-1;
    Candidate root{x,energy(corr_reference(x)),23,23,0,"test"};
    Work w;
    neighborhoods(root,23,w);
    block(root,{0,1,2,6,11,18,22},w);
    std::set<std::string> reversed, swapped;
    for(const auto& event:w.events) {
        if(event.candidate.e!=energy(corr_reference(event.candidate.spins)))
            throw std::runtime_error("Neighborhood self-test failed");
        if(event.step=="reverse") reversed.insert(encode(event.candidate.spins));
        if(event.step=="run-swap") swapped.insert(encode(event.candidate.spins));
    }
    for(int i=0;i<23;++i) for(int j=i+1;j<=23;++j) {
        auto y=x; std::reverse(y.begin()+i,y.begin()+j);
        if(y!=x && !reversed.count(encode(y))) throw std::runtime_error("Missing segment reversal");
    }
    for(int i=0;i<23;) {
        int j=i+1;
        while(j<23 && x[j]==x[i]) ++j;
        int k=j;
        while(k<23 && x[k]==x[j]) ++k;
        if(j<23) {
            auto y=x; std::rotate(y.begin()+i,y.begin()+j,y.begin()+k);
            if(!swapped.count(encode(y))) throw std::runtime_error("Missing run swap");
        }
        i=j;
    }
    std::cout<<"Frontier self-test passed: clustered triples through L=670, all segment reversals,"
             <<" adjacent run swaps and exact block scores."<<std::endl;
    return 0;
}
} // namespace frontier

int main(int argc, char** argv) try {
    omp_set_dynamic(0);
    omp_set_num_threads(8);
    if (argc == 2 && std::string(argv[1]) == "--selftest") return frontier::test_frontier();
    frontier::Archive archive;
    if (argc >= 2 && std::string(argv[1]) == "--relink") {
        frontier::relink(archive);
        frontier::campaign(archive,2,31);
        return 0;
    }
    if (argc >= 2 && std::string(argv[1]) == "--wide") {
        frontier::wide_rotations(archive,argc>2 ? std::stoi(argv[2]) : 640);
        frontier::campaign(archive, 2, 29);
        return 0;
    }
    if (argc >= 2 && std::string(argv[1]) == "--completion") {
        frontier::completions(archive);
        frontier::campaign(archive, 2, 27);
        return 0;
    }
    if (argc >= 2 && std::string(argv[1]) == "--beam") {
        frontier::beam(archive, argc > 2 ? std::stoi(argv[2]) : 48);
        return 0;
    }
    if (argc >= 2 && std::string(argv[1]) == "--fold") {
        frontier::fold(archive);
        frontier::campaign(archive, 3, 24);
        return 0;
    }
    if (argc >= 2 && std::string(argv[1]) == "--surgery") {
        frontier::surgery(archive, argc > 2 ? std::stoi(argv[2]) : 0);
        return 0;
    }
    if (argc >= 2 && std::string(argv[1]) == "--structured") {
        frontier::structured(archive, argc > 2 ? std::stoi(argv[2]) : 0);
        return 0;
    }
    int rounds = argc > 1 ? std::stoi(argv[1]) : 4;
    int start = argc > 2 ? std::stoi(argv[2]) : 0;
    frontier::campaign(archive, rounds, start);
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << std::endl;
    return 1;
}
