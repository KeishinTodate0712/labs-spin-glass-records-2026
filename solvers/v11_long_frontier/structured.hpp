// Additional rotations seed the search away from the five winning audit windows.
// This header is included inside namespace frontier.
struct Window {
    int e;
    Spins x;
    bool operator<(const Window& other) const { return e < other.e; }
};

void scan_period(const Spins& pattern, int n, Work& work, std::vector<Window>& heap, int capacity,
                 std::unordered_set<std::string>* distinct=nullptr) {
    const int period = static_cast<int>(pattern.size());
    Spins f(period+n), b(period+n);
    for (int i = 0; i < period+n; ++i) f[i] = pattern[i%period];
    std::reverse_copy(f.begin(),f.end(),b.begin());
    Spins corr = corr_reference(Spins(f.begin(),f.begin()+n));
    int e = energy(corr);
    for (int r = 0; r < period; ++r) {
        bool save = e < work.threshold;
        bool retain = e < work.threshold+2500 &&
            (static_cast<int>(heap.size()) < capacity || e < heap.front().e);
        if (save || retain) {
            Spins x(f.begin()+r,f.begin()+r+n);
            if (save) {
                Candidate c{x,e,n,n,e,"periodic-window"};
                work.record(c,e,c.route,false);
            }
            if (retain && (!distinct || distinct->insert(canonical_bits(x)).second)) {
                if (static_cast<int>(heap.size()) == capacity) {
                    std::pop_heap(heap.begin(),heap.end()); heap.pop_back();
                }
                heap.push_back({e,std::move(x)});
                std::push_heap(heap.begin(),heap.end());
            }
        }
        const int* left = f.data()+r;
        const int* rev = b.data()+period-1-r;
        int sum = 0;
        for (int k = 1; k < n; ++k) {
            corr[k] += left[n]*rev[k] - left[0]*left[k];
            sum += corr[k]*corr[k];
        }
        e = sum;
    }
}

bool isprime(int p) {
    for (int d = 2; d*d <= p; ++d) if (p%d==0) return false;
    return p > 1;
}

// Primitive root produces the balanced quartic character in exponent order.
Spins quartic(int p) {
    Spins x(p);
    for (int g = 2; g < p; ++g) {
        int a=1, j=0;
        do { x[a] = j%4 < 2 ? 1 : -1; a = a*g%p; ++j; } while (a != 1);
        if (j == p-1) return x;
    }
    throw std::runtime_error("Missing primitive root");
}

void rotations(int n, Work& w, int capacity, std::vector<Window>& heap,
               std::unordered_set<std::string>* distinct=nullptr) {
    for (int m : {1,2,4}) {
        for (int p = 3; p*m*100 <= 110*n; p += 2) {
            if (p*m*100 < 84*n || !isprime(p)) continue;
            Spins leg(p,-1);
            for (int j=1;j<p;++j) leg[j*j%p]=1;
            std::vector<Spins> symbols{leg};
            if (p%4==1) {
                Spins q=quartic(p);
                symbols.push_back(q);
                // Multiplication by the quadratic character selects the other
                // balanced adjacent-pair partition of the four residue classes.
                for(int j=1;j<p;++j) q[j]*=leg[j];
                symbols.push_back(std::move(q));
            }
            const int period = m==1 ? 2*p : 4*p;
            for (auto& symbol : symbols) {
                Spins x(period);
                for (int j=0;j<period;++j) {
                    int sign = m==1 ? 1 : (m==2 ? (j%4<2 ? 1:-1) : (j%4==2 ? -1:1));
                    x[j]=symbol[j%p]*sign;
                }
                int zeros=period/p;
                for(int mask=0;mask<(1<<zeros);++mask) {
                    for(int j=0;j<zeros;++j) x[j*p]=(mask&(1<<j)) ? 1:-1;
                    scan_period(x,n,w,heap,capacity,distinct);
                }
            }
        }
    }
}

// v1's quartic-block identity on selected flip indicators. Pair coefficients
// are obtained directly from the shared exact two-flip evaluator.
Candidate block(const Candidate& start, std::vector<int> idx, Work& w) {
    State s(start.spins);
    std::sort(idx.begin(),idx.end());
    const int count=static_cast<int>(idx.size());
    std::vector<int> f(1<<count);
    f[0]=s.e;
    const int* x=s.bits();
    auto one=[&](int i,int lag){return -2*x[i]*(x[i-lag]+x[i+lag]);};
    for(int u=0;u<count;++u) {
        int a=idx[u], U=1<<u;
        f[U]=s.evaluate<false>(variable_move(s,a,-1,false,Kind::single));
    }
    for(int u=0;u<count;++u) for(int v=u+1;v<count;++v) {
        int a=idx[u], b=idx[v], uv=(1<<u)|(1<<v), ab=4*x[a]*x[b];
        f[uv]=s.evaluate<false>(variable_move(s,a,b,false,Kind::pair))-f[1<<u]-f[1<<v];
        for(int t=v+1;t<count;++t) {
            int c=idx[t], ac=4*x[a]*x[c], bc=4*x[b]*x[c], uvt=uv|(1<<t);
            int triple=one(c,b-a)*ab + one(b,c-a)*ac + one(a,c-b)*bc;
            if(b-a==c-b) triple+=ab*bc;
            f[uvt]=2*triple;
            for(int z=t+1;z<count;++z) if(idx[z]-c==b-a)
                f[uvt|(1<<z)]=4*ab*(4*x[c]*x[idx[z]]);
        }
    }
    for(int stride=1;stride<(1<<count);stride*=2)
        for(int off=0;off<(1<<count);off+=2*stride)
            for(int q=0;q<stride;++q) f[off+stride+q]+=f[off+q];
    Candidate best=start;
    const int lowest=static_cast<int>(std::min_element(f.begin(),f.end())-f.begin());
    for(int mask=1;mask<(1<<count);++mask) {
        if(f[mask]>=w.threshold && mask!=lowest) continue;
        Candidate c=start;
        for(int i=0;i<count;++i) if(mask&(1<<i)) c.spins[idx[i]]*=-1;
        c.e=f[mask]; c.route="quartic-block";
        if(c.e<best.e) best=c;
        w.record(c,start.e,c.route,false);
    }
    if(energy(corr_reference(best.spins))!=best.e) throw std::runtime_error("Quartic score mismatch");
    return best;
}

void blocks_from(const Candidate& start, int pass, Work& w, Random& rng) {
    State s(start.spins);
    std::vector<std::pair<int,int>> sorted;
    for(int i=0;i<s.length;++i) {
        int d=s.evaluate<false>(variable_move(s,i,-1,false,Kind::single));
        sorted.emplace_back(d,i);
        if(s.e+d<w.threshold) {
            Candidate c=start; c.e+=d; c.spins[i]*=-1;
            w.record(c,start.e,"one-flip",false);
        }
    }
    std::sort(sorted.begin(),sorted.end());
    for(int rep=0;rep<3;++rep) {
        auto order=sorted;
        if(rep || pass) {
            for(auto& [cost,i]:order)
                cost+=rng()%(350+450*rep+100*(pass%5));
            std::partial_sort(order.begin(),order.begin()+15,order.end());
        }
        std::vector<int> ids;
        for(int j=0;j<15;++j) ids.push_back(order[j].second);
        auto best=block(start,ids,w);
        admit(w.pool,std::move(best),4,3);
    }
}

void structured(Archive& a, int pass) {
    const Pools prev=a.pool;
    #pragma omp parallel for schedule(dynamic,1)
    for(int ix=0;ix<=hi-lo;++ix) {
        int n=lo+(ix*59)%(hi-lo+1);
        Random rng(n+101U*pass);
        Work w;
        w.threshold=a.baseline[n];
        std::vector<Window> heap;
        if(!pass) rotations(n,w,192,heap);
        std::set<std::string> seen;
        auto process=[&](const Candidate& c) {
            if(seen.insert(canonical_bits(c.spins)).second) blocks_from(c,pass,w,rng);
        };
        for(const auto& c:prev[n]) process(c);
        for(const auto& r:heap) process({r.x,r.e,n,n,r.e,"rotation"});
        #pragma omp critical(long_output)
        a.save(n,w);
    }
}

void wide_rotations(Archive& archive, int capacity) {
    if(capacity<1 || capacity>10000) throw std::runtime_error("Rotation capacity must be 1..10000");
    const Pools previous=archive.pool;
    #pragma omp parallel for schedule(dynamic,1)
    for(int ix=0;ix<=hi-lo;++ix) {
        int n=lo+(ix*59)%(hi-lo+1);
        Work w; w.threshold=archive.baseline[n];
        std::unordered_set<std::string> distinct;
        std::vector<Window> windows;
        rotations(n,w,capacity,windows,&distinct);
        for(const auto& c:previous[n]) windows.push_back({c.e,c.spins});
        for(const auto& r:windows) {
            Candidate c{r.x,r.e,n,n,r.e,"window"};
            State s(c.spins);
            std::vector<std::pair<int,int>> ranked;
            for(int i=0;i<n;++i) {
                int d=s.evaluate<false>(variable_move(s,i,-1,false,Kind::single));
                ranked.emplace_back(d,i);
                if(s.e+d<w.threshold) {
                    State trial=s;
                    trial.evaluate<true>(variable_move(trial,i,-1,false,Kind::single));
                    capture(trial,c,w,"window flip");
                }
            }
            std::partial_sort(ranked.begin(),ranked.begin()+24,ranked.end());
            std::vector<int> ids;
            for(int i=0;i<12;++i) ids.push_back(ranked[i].second);
            auto improved=block(c,ids,w);
            admit(w.pool,std::move(improved),6,3);
            // Mix both ends with the least stable interior spins. This can change
            // endpoint signs and repair a prime-character singularity in one move.
            ids.clear();
            for(int j=0;j<4;++j) {ids.push_back(j);ids.push_back(n-1-j);}
            for(const auto& [d,i]:ranked) {
                if(i>=4 && i<n-4) ids.push_back(i);
                if(ids.size()==14) break;
            }
            auto end=block(c,ids,w);
            admit(w.pool,std::move(end),6,3);
        }
        Random rng(0x12574U+n);
        auto top=w.pool;
        for(auto c:top) {
            c=relax(c,false,80,10,2,rng,w);
            admit(w.pool,std::move(c),6,3);
        }
        #pragma omp critical(long_output)
        archive.save(n,w);
    }
}
