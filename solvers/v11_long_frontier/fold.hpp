// For a skew sequence the odd sidelobes vanish. Score only the even lags
// using exact packed Hamming distances. An early exit is an integer lower bound.
int skew_score(const Spins& x, int cap) {
    std::array<std::uint64_t, 13> bits{};
    int n=static_cast<int>(x.size());
    for(int i=0;i<n;++i) if(x[i]>0) bits[i/64]|=1ULL<<(i%64);
    int e=0;
    for(int k=2;k<n;k+=2) {
        int size=n-k, shift=k%64, dist=0;
        for(int i=0;i*64<size;++i) {
            auto right=bits[i+k/64]>>shift;
            if(shift) right|=bits[i+k/64+1]<<(64-shift);
            auto dif=bits[i]^right;
            int valid=size-64*i;
            if(valid<64) dif&=(1ULL<<valid)-1;
            dist+=static_cast<int>(__popcnt64(dif));
        }
        int c=size-2*dist;
        e+=c*c;
        if(e>cap) break;
    }
    return e;
}

void fold(Archive& archive) {
    #pragma omp parallel for schedule(dynamic,1)
    for(int n=lo;n<=hi;n+=2) {
        const int h=n/2+1;
        Work w; w.threshold=archive.baseline[n];
        std::vector<Window> heap;
        for(int m:{1,2,4}) {
            for(int p=3;100*m*p<=114*n;p+=2) {
                if(100*m*p<39*n || !isprime(p)) continue;
                Spins leg(p,-1);
                for(int j=1;j<p;++j) leg[j*j%p]=1;
                std::vector<Spins> chars{leg};
                if(p%4==1) chars.push_back(quartic(p));
                for(auto& sym:chars) for(int zero:{-1,1}) {
                    sym[0]=zero;
                    int period=m==1 ? p:4*p;
                    Spins f(period+h);
                    for(int i=0;i<period+h;++i) {
                        int sign=m==1 ? 1:(m==2 ? (i%4<2 ? 1:-1):(i%4==2 ? -1:1));
                        f[i]=sign*sym[i%p];
                    }
                    for(int r=0;r<period;++r) {
                        auto x=skew_from_left(Spins(f.begin()+r,f.begin()+r+h));
                        int limit=heap.size()<48 ? w.threshold+2200:heap.front().e;
                        int e=skew_score(x,std::max(limit,w.threshold));
                        if(e>=w.threshold && e>=limit) continue;
                        if(e<w.threshold) {
                            Candidate c{x,e,n,n,e,"skew-rotation"};
                            w.record(c,e,c.route,true);
                        }
                        if(e<limit) {
                            if(heap.size()==48){std::pop_heap(heap.begin(),heap.end());heap.pop_back();}
                            heap.push_back({e,std::move(x)});std::push_heap(heap.begin(),heap.end());
                        }
                    }
                }
            }
        }
        Random rng(0xbe3fU+n);
        std::set<std::string> seen;
        for(auto& window:heap) {
            if(!seen.insert(canonical_bits(window.x)).second) continue;
            if(energy(corr_reference(window.x))!=window.e) throw std::runtime_error("Fold score mismatch");
            Candidate c{window.x,window.e,n,n,window.e,"skew rotation"};
            c=relax(c,true,32,3,0,rng,w);
            c=relax(c,false,24,3,0,rng,w);
            admit(w.pool,std::move(c),4,2);
        }
        #pragma omp critical(long_output)
        archive.save(n,w);
    }
}
