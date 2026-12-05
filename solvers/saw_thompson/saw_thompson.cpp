#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <immintrin.h>
#include <iostream>
#include <map>
#include <mutex>
#include <omp.h>
#include <random>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace std;
using Rng = mt19937_64;
const int cap = 640, pad = cap + 32;
const string folder = "solvers/saw_thompson/";
const string results = "results/saw_thompson_records.tsv";
using Bits = string;

int exact(const Bits& bits) {
    int energy = 0;
    for (int k = 1; k < int(bits.size()); ++k) {
        int corr = 0;
        for (int i = k; i < int(bits.size()); ++i)
            corr += bits[i] == bits[i-k] ? 1 : -1;
        energy += corr * corr;
    }
    return energy;
}
double merit(int n, int e) { return double(n)*n/(2.*e); }
char flip(char b) { return b == '1' ? '0' : '1'; }
Bits reflect(Bits half, int n) {
    const int c = n/2;
    half.resize(n);
    for (int j = 1; j <= c; ++j) half[c+j] = j%2 ? flip(half[c-j]) : half[c-j];
    return half;
}

// For even lags, the two mirrored sites have identical signed neighbor sums.
// A bond between the sites is unchanged; undo its double count at one lag.
struct State {
    Bits bits;
    int n, stride, variables, lags, energy;
    short forward[2][3*pad]{}, reverseSpin[2][3*pad]{}, corr[pad]{};
    void put(int i) {
        short v = bits[i]=='1' ? 1 : -1;
        forward[i%stride][pad+i/stride] = reverseSpin[i%stride][pad-i/stride] = v;
    }
    State(const Bits& s, bool skew) : bits(s), n(int(s.size())), stride(skew?2:1),
        variables(skew ? n/2+1 : n), lags((n-1)/stride), energy(0) {
        if (n >= cap || (skew && (!(n%2) || reflect(s.substr(0,variables),n)!=s)))
            throw runtime_error("invalid state");
        for (int i=0; i<n; ++i) put(i);
        for (int j=0; j<lags; ++j) {
            int k = (j+1)*stride;
            for (int i=k; i<n; ++i) corr[j] += bits[i]==bits[i-k] ? 1 : -1;
            energy += int(corr[j])*corr[j];
        }
    }
    template<bool apply> int probe(int i) {
        const bool pairFlip = stride==2 && i!=n/2;
        const int spin = bits[i]=='1' ? 1 : -1;
        int correctionEnergy=0, at=-1, correction=0;
        const short* a=forward[i%stride]+pad+i/stride+1;
        const short* b=reverseSpin[i%stride]+pad-i/stride+1;
        const int scale=(pairFlip?-4:-2)*spin;
        if (pairFlip) {
            at=(n-1-2*i)/2-1;
            correction=4*spin*(bits[n-1-i]=='1'?1:-1);
            int uncorrected=corr[at]+scale*(a[at]+b[at]);
            correctionEnergy=correction*(2*uncorrected+correction);
        }
        __m256i factor=_mm256_set1_epi16(short(scale)), sum=_mm256_setzero_si256();
        for (int j=0; j<lags; j+=16) {
            auto neighbors=_mm256_add_epi16(_mm256_loadu_si256((const __m256i*)(a+j)),
                                            _mm256_loadu_si256((const __m256i*)(b+j)));
            auto next=_mm256_add_epi16(_mm256_loadu_si256((const __m256i*)(corr+j)),
                                       _mm256_mullo_epi16(neighbors,factor));
            sum=_mm256_add_epi32(sum,_mm256_madd_epi16(next,next));
            if (apply) _mm256_storeu_si256((__m256i*)(corr+j),next);
        }
        alignas(32) int lanes[8];
        _mm256_store_si256((__m256i*)lanes,sum);
        int e=correctionEnergy;
        for (int v : lanes) e+=v;
        if (apply) {
            if (pairFlip) { corr[at]+=short(correction); bits[n-1-i]=flip(bits[n-1-i]); put(n-1-i); }
            bits[i]=flip(bits[i]); put(i); energy=e;
        }
        return e;
    }
};

struct Arm { string family, prefix; double alpha=1,beta=1; };
map<int,vector<Arm>> arms;
map<int,string> seeds;
int baseline[cap]{}, incumbent[cap]{};
mutex outputLock;
ifstream input(const string& path) {
    ifstream f(path);
    if (!f) throw runtime_error("cannot read "+path);
    return f;
}
void load() {
    string line;
    auto b=input("data/sota_baseline_2026.tsv");
    while (getline(b,line)) {
        int n,e; istringstream row(line);
        if (row>>n>>e && n<cap) baseline[n]=incumbent[n]=e;
    }
    auto s=input("data/seeds_2026.tsv");
    while (getline(s,line)) {
        int n; istringstream row(line); string last,field;
        if (!(row>>n) || n>=cap) continue;
        while (row>>field) last=field;
        if (int(last.size())==n) seeds[n]=last;
    }
    auto p=input(folder+"prefixes.tsv");
    int n; string family,prefix;
    while (p>>n>>family>>prefix) arms[n].push_back({family,prefix});
    ifstream old(results);
    if (old) {
        while (getline(old,line)) {
            istringstream row(line); int e; double f; Bits bits;
            if (row>>n>>e>>f>>bits) {
                if (n>=cap || n!=int(bits.size()) || exact(bits)!=e || e>=baseline[n])
                    throw runtime_error("invalid existing record");
                incumbent[n]=min(incumbent[n],e);
            }
        }
    } else { ofstream out(results); out<<"# L\tE\tF\tseq01\n"; if(!out) throw runtime_error("results file"); }
}
bool save(const Bits& bits,int e) {
    const int n=int(bits.size());
    if (e>=baseline[n]) return false;
    lock_guard<mutex> guard(outputLock);
    if (e>=incumbent[n]) return false;
    if (e!=exact(bits)) throw runtime_error("record energy mismatch");
    ofstream out(results,ios::app);
    out.precision(12); out<<n<<'\t'<<e<<'\t'<<merit(n,e)<<'\t'<<bits<<endl;
    if (!out) throw runtime_error("record write failed");
    incumbent[n]=e;
    printf("record %d %d %.6f\n",n,e,merit(n,e)); fflush(stdout);
    return true;
}
void consider(const State&);
void descent(State& s,bool derive,bool publish=true) {
    for (;;) {
        if (publish) { if (derive) consider(s); else save(s.bits,s.energy); }
        int best=s.energy,move=-1;
        for (int i=0;i<s.variables;++i) {
            int e=s.probe<false>(i);
            if (e<best) { best=e; move=i; }
        }
        if (move<0) return;
        s.probe<true>(move);
    }
}
void consider(const State& s) {
    if (!save(s.bits,s.energy) || !(s.n%2) || merit(s.n,s.energy)<=6.35) return;
    for (auto& bits : {s.bits.substr(1),s.bits.substr(0,s.n-1),
                       "0"+s.bits,"1"+s.bits,s.bits+"0",s.bits+"1"}) {
        State adjacent(bits,false); descent(adjacent,false);
    }
}

// No deletion or eviction inside a walk. Colliding keys may reject a fresh
// state, but cannot admit an already visited one. Size exceeds twice the walk.
struct History {
    vector<uint64_t> keys;
    vector<unsigned char> used;
    explicit History(int steps) {
        size_t n=1; while (n<size_t(2*steps+4)) n*=2;
        keys.resize(n); used.resize(n);
    }
    size_t slot(uint64_t h) const {
        size_t i=h&(keys.size()-1);
        while (used[i] && keys[i]!=h) i=(i+1)&(keys.size()-1);
        return i;
    }
    bool has(uint64_t h) const { return used[slot(h)]!=0; }
    void add(uint64_t h) { auto i=slot(h); used[i]=1; keys[i]=h; }
};
Bits walk(State& s,int frozen,int steps,Rng& rng,set<Bits>* audited=nullptr) {
    vector<uint64_t> z(s.variables);
    for(auto& k:z) k=rng();
    uint64_t hash=0; // Relative to the starting vertex.
    History history(steps); history.add(hash);
    Bits best=s.bits; int bestE=s.energy;
    if(audited) audited->insert(s.bits);
    consider(s);
    for (int t=0;t<steps;++t) {
        int move=-1,emin=INT_MAX,ties=0;
        for (int i=frozen;i<s.variables;++i) {
            if (history.has(hash^z[i])) continue;
            int e=s.probe<false>(i);
            if (e<emin) {move=i;emin=e;ties=1;}
            else if (e==emin && rng()%++ties==0) move=i;
        }
        if (move<0) break;
        hash^=z[move]; history.add(hash); s.probe<true>(move);
        if(audited && !audited->insert(s.bits).second) throw runtime_error("walk revisited state");
        if (s.energy<bestE) {bestE=s.energy;best=s.bits;consider(s);}
    }
    return best;
}

Bits warp(int n,int source,Rng& rng,bool elastic) {
    const Bits& parent=seeds.at(source);
    const int c=n/2, old=source/2;
    Bits half(c+1,'1');
    double phase=double(rng()%1000)/1000.;
    for (int i=0;i<=c;++i) {
        int idx=elastic ? int(i*double(old)/c+phase) : i+old-c;
        half[i]=idx<0 ? (rng()%2?'1':'0') : parent[idx];
    }
    return half;
}
int selectArm(const vector<Arm>& choices,Rng& rng) {
    int which=0; double best=-1;
    for (int i=0;i<int(choices.size());++i) {
        auto& a=choices[i];
        double x=gamma_distribution<double>(a.alpha)(rng);
        double y=gamma_distribution<double>(a.beta)(rng);
        if (x/(x+y)>best) {best=x/(x+y);which=i;}
    }
    return which;
}
void selftest() {
    Rng rng(942);
    int checks=0;
    for (int n : {13,33,451,527,537,565,573,587,595,615,538,594}) {
        for (int stride=1;stride<=2;++stride) {
            if (stride==2 && !(n%2)) continue;
            Bits bits(n,'0'); for(auto& b:bits) b=(rng()&1)?'1':'0';
            if (stride==2) bits=reflect(bits,n);
            State s(bits,stride==2);
            for (int j=0;j<160;++j) {
                int i=j==0?0:(j==1?s.variables-1:int(rng()%s.variables));
                int e=s.probe<false>(i); s.probe<true>(i);
                if (e!=s.energy || e!=exact(s.bits) || (stride==2 && reflect(s.bits,n)!=s.bits))
                    throw runtime_error("selftest mismatch");
                ++checks;
            }
        }
    }
    int visited=0;
    for(int n:{13,19,31,65}) {
        Bits initial=reflect(Bits(n/2+1,'1'),n);
        State s(initial,true);
        set<Bits> states;
        walk(s,2,400,rng,&states);
        for(auto& vertex:states) if(vertex.substr(0,2)!=initial.substr(0,2))
            throw runtime_error("frozen head changed");
        visited+=int(states.size());
    }
    printf("selftest: %d exact comparisons, 0 mismatches; %d audited walk states, 0 revisits\n",
           checks,visited);
}

// Keep a small set of distinct candidates after each continuation. A sliding
// deletion changes just one spin; moving an insertion changes at most two.
using Beam=vector<pair<int,Bits>>;
void retain(Beam& beam,int e,const Bits& s,int width) {
    if (int(beam.size())==width && e>=beam.back().first) return;
    for (auto& known:beam) if(known.second==s) return;
    auto pos=lower_bound(beam.begin(),beam.end(),e,
        [](const pair<int,Bits>& item,int value){return item.first<value;});
    beam.insert(pos,{e,s});
    if (int(beam.size())>width) beam.pop_back();
}
void edits(const Bits& parent,int direction,Beam& out,int width) {
    if (direction<0) {
        State child(parent.substr(1),false);
        retain(out,child.energy,child.bits,width);
        for (int i=0;i+1<int(parent.size());++i) if (parent[i]!=parent[i+1]) {
            child.probe<true>(i);
            retain(out,child.energy,child.bits,width);
        }
    } else for (char b : {'0','1'}) {
        State child(b+parent,false);
        retain(out,child.energy,child.bits,width);
        for (int i=0;i<int(parent.size());++i) if (parent[i]!=b) {
            child.probe<true>(i); child.probe<true>(i+1);
            retain(out,child.energy,child.bits,width);
        }
    }
}
bool targeted(int n) {return (537<=n && n<=566) || (587<=n && n<=615);}
void bridge(int src,int end,int width) {
    int step=src<end?1:-1;
    Beam beam={{exact(seeds.at(src)),seeds.at(src)}};
    for (int n=src+step;n!=end+step;n+=step) {
        Beam children,next;
        for (auto& p:beam) edits(p.second,step,children,width*3);
        for (auto& p:children) {
            State child(p.second,false);
            descent(child,true,targeted(n));
            retain(next,child.energy,child.bits,width);
            retain(next,p.first,p.second,width);
        }
        beam.swap(next);
    }
}
bool prime(int n) {
    for (int i=2;i*i<=n;++i) if(n%i==0) return false;
    return n>=2;
}
void skewEdits(const Bits& parent,int delta,Beam& out,int width) {
    const int oldN=int(parent.size()), n=oldN+2*delta, m=oldN/2+1;
    auto half=parent.substr(0,m);
    if(delta<0) {
        const int d=-delta;
        State s(reflect(half.substr(d),n),true);
        retain(out,s.energy,s.bits,width);
        for(int pos=0;pos+d<m;++pos) if(half[pos]!=half[pos+d]) {
            s.probe<true>(pos); retain(out,s.energy,s.bits,width);
        }
    } else for(int code=0;code<(1<<delta);++code) {
        Bits block(delta,'0');
        for(int j=0;j<delta;++j) if(code&(1<<j)) block[j]='1';
        State s(reflect(block+half,n),true);
        retain(out,s.energy,s.bits,width);
        for(int pos=0;pos<m;++pos) {
            for(int j=0;j<=delta;++j) {
                char desired=j==0?half[pos]:block[j-1];
                if(s.bits[pos+j]!=desired) s.probe<true>(pos+j);
            }
            retain(out,s.energy,s.bits,width);
        }
    }
}
void skewBridge(int src,int end,int d,int width) {
    int step=(src<end?d:-d);
    Beam beam={{exact(seeds.at(src)),seeds.at(src)}};
    for(int n=src+2*step;step>0?n<=end:n>=end;n+=2*step) {
        Beam children,next;
        for(auto& old:beam) skewEdits(old.second,step,children,width*3);
        for(auto& p:children) {
            State s(p.second,true);
            if(s.energy!=p.first) throw runtime_error("skew edit mismatch");
            descent(s,true,targeted(n));
            retain(next,s.energy,s.bits,width);
            retain(next,p.first,p.second,width);
            if(targeted(n)) {
                State full(s.bits,false); descent(full,true);
            }
        }
        beam.swap(next);
    }
}
void rotations(int n,const Bits& periodic,Beam& pool,int width) {
    const int p=int(periodic.size());
    Bits stream=periodic;
    while(int(stream.size())<n+p) stream+=periodic;
    const int m=int(stream.size());
    vector<int> forward(m),reverse(m);
    for(int i=0;i<m;++i) forward[i]=reverse[m-1-i]=stream[i]=='1'?1:-1;
    State init(stream.substr(0,n),false);
    vector<int> c(init.corr,init.corr+n-1);
    int e=init.energy;
    for(int r=0;r<p;++r) {
        if(int(pool.size())<width || e<pool.back().first)
            retain(pool,e,stream.substr(r,n),width);
        const int removal=forward[r],append=forward[r+n];
        const int* left=forward.data()+r+1;
        const int* right=reverse.data()+m-r-n;
        e=0;
        for(int k=0;k<n-1;++k) {
            c[k]+=append*right[k]-removal*left[k];
            e+=c[k]*c[k];
        }
    }
}
void refinePool(const Beam& pool) {
    for(auto& cand:pool) {
        State s(cand.second,false);
        if(s.energy!=cand.first) throw runtime_error("rolling rotation mismatch");
        descent(s,true);
    }
}
Bits character(int p,char zero) {
    Bits out(p,'0'); out[0]=zero;
    for(int i=1;i<p;++i) out[(i*i)%p]='1';
    return out;
}
void legendre(int n,int width) {
    Beam pool;
    for(int p=int(n*.84);p<=int(n*1.013);++p) if(prime(p))
        for(char z:{'0','1'}) rotations(n,character(p,z),pool,width);
    refinePool(pool);
}
void modulated(int n) {
    const int width=96;
    for(int factor : {1,2,4}) {
        Beam pool;
        for(int p=int(.79*n/factor)|1;p<=int(1.13*n/factor);p+=2) {
            vector<Bits> bases;
            if(prime(p)) {
                for(char zero : {'0','1'}) bases.push_back(character(p,zero));
            } else {
                for(int a=3;a*a<p;a+=2) if(p%a==0 && prime(a) && prime(p/a)) {
                    for(char za:{'0','1'}) for(char zb:{'0','1'}) {
                        auto x=character(a,za),y=character(p/a,zb);
                        Bits product(p,'0');
                        for(int i=0;i<p;++i) product[i]=x[i%a]==y[i%(p/a)]?'1':'0';
                        bases.push_back(product);
                    }
                }
            }
            for(auto& base:bases) {
                Bits period=base;
                if(factor!=1) {
                    period.resize(4*p);
                    for(int i=0;i<4*p;++i) {
                        bool invert=factor==2 ? i%4>=2 : i%4==2;
                        period[i]=invert?flip(base[i%p]):base[i%p];
                    }
                }
                rotations(n,period,pool,width);
            }
        }
        refinePool(pool);
    }
}
// Enumerate balanced unions of multiplicative cosets; complementary masks
// have identical energy after negation, provided both origin signs are tried.
void cyclotomic(int n,int maxOrder) {
    Beam pool;
    for(int p=(int(.82*n)|1);p<=int(1.08*n);p+=2) if(prime(p)) {
        vector<int> exponent(p);
        for(int generator=2;generator<p;++generator) {
            int v=1,order=0;
            do {
                exponent[v]=order++; v=v*generator%p;
            } while(v!=1);
            if(order==p-1) break;
        }
        for(int d : {4,6,8,10,12}) if(d<=maxOrder && (p-1)%d==0) {
            for(int mask=1;mask<(1<<d);mask+=2) if(__popcnt(mask)==d/2) {
                Bits family(p,'0');
                for(int i=1;i<p;++i) if(mask&(1<<(exponent[i]%d))) family[i]='1';
                for(char zero:{'0','1'}) {
                    family[0]=zero; rotations(n,family,pool,80);
                }
            }
        }
    }
    refinePool(pool);
}
void transfer() {
    vector<pair<int,int>> paths={{535,554},{527,551},{567,549},{573,552},
                                 {585,605},{575,600},{611,587},{615,594}};
    #pragma omp parallel for schedule(dynamic,1)
    for (int j=0;j<int(paths.size());++j) bridge(paths[j].first,paths[j].second,16);
    #pragma omp parallel for schedule(dynamic,1)
    for(int n=537;n<=615;++n) if(targeted(n)) legendre(n,128);
}
void skewTransfer() {
    vector<pair<int,int>> paths={{527,565},{535,565},{567,537},{573,537},
                                 {573,615},{575,615},{585,615},{519,561}};
    #pragma omp parallel for schedule(dynamic,1)
    for(int j=0;j<2*int(paths.size());++j) {
        auto path=paths[j/2];
        skewBridge(path.first,path.second,1+j%2,32);
    }
}
void twoFlipDescent(State& s) {
    for (;;) {
        int best=s.energy, first=-1, second=-1;
        for(int i=0;i<s.n;++i) {
            s.probe<true>(i);
            for(int j=i+1;j<s.n;++j) {
                int e=s.probe<false>(j);
                if(e<best) {best=e;first=i;second=j;}
            }
            s.probe<true>(i);
        }
        if(first<0) break;
        s.probe<true>(first); s.probe<true>(second);
        descent(s,true);
    }
}
void blockEdits(const Bits& parent,int delta,Beam& best,int width) {
    int m=int(parent.size());
    if(delta<0) {
        int d=-delta;
        State s(parent.substr(d),false);
        retain(best,s.energy,s.bits,width);
        for(int i=0;i+d<m;++i) if(parent[i]!=parent[i+d]) {
            s.probe<true>(i);retain(best,s.energy,s.bits,width);
        }
    } else for(int code=0;code<(1<<delta);++code) {
        Bits block(delta,'0');
        for(int j=0;j<delta;++j) if(code&(1<<j)) block[j]='1';
        State s(block+parent,false);
        retain(best,s.energy,s.bits,width);
        for(int i=0;i<m;++i) {
            for(int j=0;j<=delta;++j) {
                char b=j==0?parent[i]:block[j-1];
                if(s.bits[i+j]!=b) s.probe<true>(i+j);
            }
            retain(best,s.energy,s.bits,width);
        }
    }
}
array<Beam,cap> readPool() {
    array<Beam,cap> out;
    for(auto& p:seeds) if(p.first>=525 && p.first<=620)
        retain(out[p.first],exact(p.second),p.second,8);
    auto f=input(results); string line;
    while(getline(f,line)) {
        int n,e; double meritValue; Bits s; istringstream row(line);
        if(row>>n>>e>>meritValue>>s) retain(out[n],e,s,8);
    }
    return out;
}
void refine(int seconds) {
    auto start=chrono::steady_clock::now();
    int round=0;
    do {
        auto pool=readPool();
        #pragma omp parallel for schedule(dynamic,1)
        for(int n=537;n<=615;++n) if(targeted(n)) {
            Rng rng(426031ULL+n*9323ULL+round*76283ULL);
            Beam children=pool[n];
            for(int delta=-4;delta<=4;++delta) if(delta && !pool[n-delta].empty()) {
                auto& parents=pool[n-delta];
                auto& parent=parents[round==0 ? 0 : rng()%parents.size()];
                blockEdits(parent.second,delta,children,16);
            }
            Beam polished;
            for(auto& p:children) {
                State s(p.second,false); descent(s,true);
                retain(polished,s.energy,s.bits,8);
            }
            for(int j=0;j<min(3,int(polished.size()));++j) {
                State s(polished[j].second,false);
                twoFlipDescent(s);
                Bits best=walk(s,0,220,rng);
                State again(best,false); descent(again,true);
            }
        }
        ++round;
        printf("refinement round %d complete\n",round);fflush(stdout);
    } while(chrono::duration<double>(chrono::steady_clock::now()-start).count()<seconds);
}
void tailSearch(int n) {
    for(auto& seed:seeds) {
        int old=seed.first,d=n-old;
        if(d<0 && d>=-50 && old>=567 && old<=586) {
            Beam cuts;
            blockEdits(seed.second,d,cuts,24);
            // Also remove a prefix and suffix with the same total length.
            for(int offset=0;offset<=-d;++offset) {
                Bits candidate=seed.second.substr(offset,n);
                retain(cuts,exact(candidate),candidate,24);
            }
            refinePool(cuts);
        }
        if(d<1 || d>16 || !((520<=old && old<=536)||(573<=old && old<=586))) continue;
        Beam best;
        for(int left=0;left<=d;++left) {
            State s(Bits(left,'0')+seed.second+Bits(d-left,'0'),false);
            for(unsigned index=0;index<(1u<<d);++index) {
                if(index) {
                    unsigned long bit; _BitScanForward(&bit,index);
                    s.probe<true>(int(bit)<left ? int(bit) : int(bit)+old);
                }
                if(int(best.size())<24 || s.energy<best.back().first)
                    retain(best,s.energy,s.bits,24);
            }
        }
        refinePool(best);
    }
}

int main(int argc,char** argv) {
    omp_set_dynamic(0); omp_set_num_threads(4);
    if (argc==2 && string(argv[1])=="--selftest") { selftest(); return 0; }
    if (argc==2 && string(argv[1])=="--transfer") { load(); transfer(); return 0; }
    if (argc==2 && string(argv[1])=="--skew-transfer") { load(); skewTransfer(); return 0; }
    if (argc==2 && string(argv[1])=="--modulated") {
        load();
        #pragma omp parallel for schedule(dynamic,1)
        for(int n=537;n<=615;++n) if(targeted(n)) modulated(n);
        return 0;
    }
    if (argc==3 && string(argv[1])=="--refine") {load();refine(stoi(argv[2]));return 0;}
    if (argc==3 && string(argv[1])=="--cosets") {
        load(); int maxOrder=stoi(argv[2]);
        #pragma omp parallel for schedule(dynamic,1)
        for(int n=537;n<=615;++n) if(targeted(n)) cyclotomic(n,maxOrder);
        return 0;
    }
    if (argc==2 && string(argv[1])=="--tails") {
        load();
        #pragma omp parallel for schedule(dynamic,1)
        for(int n=537;n<=615;++n) if(targeted(n)) tailSearch(n);
        return 0;
    }
    if (argc<2) { cerr<<"from repository root: saw_thompson.exe SECONDS [seed]\n";return 2; }
    const int seconds=stoi(argv[1]); const uint64_t seed=argc>2?stoull(argv[2]):20261205;
    load();
    vector<int> targets;
    for (int n=537;n<=565;n+=2) targets.push_back(n);
    for (int n=587;n<=595;n+=2) targets.push_back(n);
    // One worker at a time owns a length and its posterior in each round.
    const auto start=chrono::steady_clock::now();
    int rounds=0;
    do {
        #pragma omp parallel for schedule(dynamic,1)
        for (int j=0;j<int(targets.size());++j) {
            int n=targets[j]; Rng rng(seed+104729ULL*n+999983ULL*rounds);
            if (rounds==0) { State known(seeds.at(n),false); descent(known,true); }
            auto& choices=arms.at(n); int id=selectArm(choices,rng); Arm& a=choices[id];
            int source=a.family=="pooled" ? (n<=549?527:573) : stoi(a.family);
            Bits half=warp(n,source,rng,(rng()%4)!=0);
            if(rounds%5==4) for(char& bit:half) bit=(rng()&1)?'1':'0';
            half.replace(0,a.prefix.size(),a.prefix);
            State skew(reflect(half,n),true);
            Bits best=walk(skew,int(a.prefix.size()),rounds%6==5?1800:360,rng);
            State freeSkew(best,true);
            double reward=min(1.,merit(n,freeSkew.energy)/7.);
            a.alpha+=reward; a.beta+=1.-reward;
            best=walk(freeSkew,0,96,rng);
            State full(best,false); descent(full,true);
            if (rounds%3==0) {
                const int nearby=n<549?535:(n<580?567:585);
                State continuation(reflect(warp(n,nearby,rng,false),n),true);
                Bits polished=walk(continuation,0,210,rng);
                State freeFull(polished,false); descent(freeFull,true);
            }
        }
        ++rounds;
        printf("round %d complete\n",rounds); fflush(stdout);
    } while (chrono::duration<double>(chrono::steady_clock::now()-start).count()<seconds);
    printf("finished %d rounds, %d lengths, 4 threads\n",rounds,int(targets.size()));
}
