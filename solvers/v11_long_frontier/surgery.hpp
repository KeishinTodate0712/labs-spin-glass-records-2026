void surgery(Archive& archive, int pass) {
    const Pools prev = archive.pool;
    #pragma omp parallel for schedule(dynamic,1)
    for (int ix=0; ix<=hi-lo; ++ix) {
        int n=lo+(ix*59)%(hi-lo+1);
        Work w; w.threshold=archive.baseline[n];
        Random rng(0x34973U+n+pass*1009U);
        Pool finalists;
        auto retain=[&](const State& s,const Candidate& root,const char* route) {
            if (!can_enter(finalists,s.e,8) && s.e>=w.threshold) return;
            Candidate c{s.spins(),s.e,root.root,static_cast<int>(root.spins.size()),root.e,route};
            w.record(c,root.e,route,false);
            admit(finalists,std::move(c),8,1);
        };
        if (pass == 0) {
            for (int q=1;q<=15 && n-q>=lo;++q) {
                for (const auto& root:prev[n-q]) {
                    if (root.e>prev[n-q].front().e+1000) continue;
                    for (int left=0;left<=q;++left) {
                        Spins x(n,1);
                        std::copy(root.spins.begin(),root.spins.end(),x.begin()+left);
                        std::vector<int> idx;
                        for(int j=0;j<left;++j) idx.push_back(j);
                        for(int j=n-q+left;j<n;++j) idx.push_back(j);
                        Candidate c{x,energy(corr_reference(x)),root.root,n-q,root.e,"end-block"};
                        w.record(c,root.e,c.route,false);
                        c=block(c,std::move(idx),w);
                        admit(finalists,std::move(c),8,1);
                    }
                }
            }
        } else {
            // Net length changes can be split between an end and an arbitrary
            // interior position. For fixed length, move either sign to any index.
            for (const auto& root:prev[n]) {
                if(root.e>prev[n].front().e+900) continue;
                for (int i=0;i<n;++i) {
                    if(i && root.spins[i]==root.spins[i-1]) continue;
                    Spins x=root.spins;
                    x.erase(x.begin()+i);
                    for(int sign:{-1,1}) insertion_sweep(x,{sign},false,
                        [&](const State& s){retain(s,root,"delete-insert");});
                }
            }
            // Test two unrestricted separated edits from neighboring elites.
            for(int d:{-2,2}) {
                if(n-d<lo || n-d>hi) continue;
                for(const auto& c:prev[n-d]) {
                    if(c.e>prev[n-d].front().e+900) continue;
                    Continuation cont{{},{},w,c,n,3};
                    if(d==2) separated_insertions(cont); else separated_deletions(cont);
                    for(auto& hit:cont.raw_full) admit(finalists,std::move(hit),8,1);
                }
            }
        }
        for (const auto& root:finalists) {
            auto c=neighborhoods(root,80,w);
            c=relax(c,false,90,10,1,rng,w);
            admit(w.pool,std::move(c),4,2);
        }
        #pragma omp critical(long_output)
        archive.save(n,w);
    }
}
