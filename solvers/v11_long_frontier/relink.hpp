// For closely related v1 witnesses, take the disagreement positions as a
// restricted search space. End alignment permits donors of different lengths.
void relink(Archive& a) {
    Pools donors=a.seeds;
    const Pools previous=a.pool;
    for(int n=lo;n<=hi;++n)
        donors[n].insert(donors[n].end(),previous[n].begin(),previous[n].end());
    for(std::string name:{"gpu_mts","gpu_v2","legendre_escape","wave2_cpu","relaxed_cont"}) {
        std::ifstream in("results/"+name+"_records.tsv");
        std::string line;
        while(std::getline(in,line)) {
            std::istringstream row(line);
            int n,e;
            if(!(row>>n>>e) || n<lo || n>hi || e>a.baseline[n]+1800) continue;
            std::string tok,bits;
            while(row>>tok) bits=tok;
            if(bits.size()!=n || bits.find_first_not_of("01")!=std::string::npos)
                throw std::runtime_error("Malformed v1 donor");
            Spins x(n);
            for(int i=0;i<n;++i) x[i]=bits[i]=='1'?1:-1;
            donors[n].push_back({std::move(x),e,n,n,e,"v1 donor"});
        }
    }
    for(int n=lo;n<=hi;++n) {
        auto& p=donors[n];
        std::stable_sort(p.begin(),p.end(),[](const Candidate& a,const Candidate& b){return a.e<b.e;});
        std::set<std::string> keys;
        Pool unique;
        for(auto& c:p) {
            if(!keys.insert(canonical_bits(c.spins)).second) continue;
            unique.push_back(std::move(c));
            if(unique.size()>=32) break;
        }
        p=std::move(unique);
    }
    #pragma omp parallel for schedule(dynamic,1)
    for(int n=lo;n<=hi;++n) {
        Work w; w.threshold=a.baseline[n];
        Random rng(0x75adeU+n);
        for(const auto& root:previous[n]) {
            if(root.e>previous[n].front().e+1500) continue;
            std::set<std::vector<int>> sets;
            for(int p=std::max(lo,n-10);p<=std::min(hi,n+10);++p) for(const auto& donor:donors[p]) {
                if(donor.e>a.baseline[p]+1500) continue;
                for(int offset=std::min(0,p-n)-3;offset<=std::max(0,p-n)+3;++offset)
                    for(int rev=0;rev<2;++rev) for(int alt=0;alt<2;++alt) {
                        int lo_i=std::max(0,-offset), hi_i=std::min(n,p-offset);
                        int same=0,diff=0;
                        auto match=[&](int i) {
                            int b=donor.spins[rev ? p-1-i-offset:i+offset];
                            return root.spins[i]==((alt && i%2)?-b:b);
                        };
                        for(int i=lo_i;i<hi_i;++i) {
                            if(match(i)) ++same; else ++diff;
                            if(same>40 && diff>40) break;
                        }
                        if(std::min(same,diff)>40 || std::min(same,diff)<2) continue;
                        std::vector<int> ids;
                        for(int i=lo_i;i<hi_i;++i) if(match(i)==(same<diff)) ids.push_back(i);
                        if(ids.size()>=2) sets.insert(std::move(ids));
                    }
            }
            for(const auto& idx:sets) {
                Candidate cur=root;
                auto ids=idx;
                while(ids.size()>16) {
                    State st(cur.spins);
                    int pick=0,cost=infinity;
                    for(int j=0;j<static_cast<int>(ids.size());++j) {
                        int d=st.evaluate<false>(variable_move(st,ids[j],-1,false,Kind::single));
                        if(st.e+d<w.threshold) {
                            State trial=st;
                            trial.evaluate<true>(variable_move(trial,ids[j],-1,false,Kind::single));
                            capture(trial,root,w,"donor-path");
                        }
                        if(d<cost) {pick=j;cost=d;}
                    }
                    cur.e+=cost; cur.spins[ids[pick]]*=-1; ids.erase(ids.begin()+pick);
                }
                auto c=block(cur,ids,w);
                admit(w.pool,std::move(c),6,2);
            }
        }
        auto starts=w.pool;
        for(auto c:starts) {
            c=relax(c,false,72,8,1,rng,w);
            admit(w.pool,std::move(c),6,2);
        }
        #pragma omp critical(long_output)
        a.save(n,w);
    }
}
