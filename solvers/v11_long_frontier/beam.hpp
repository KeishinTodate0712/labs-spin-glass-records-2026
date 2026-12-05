// Follow individual basins through a sequence of lengths. Neighbors within
// four bits are deliberately retained here because their next edits differ.
void beam(Archive& archive, int width) {
    if(width<1 || width>256) throw std::runtime_error("Beam width must be 1..256");
    const Pools previous=archive.pool;
    struct Route { int n, d; bool skew; };
    std::vector<Route> routes;
    for(int n:{527,529,533,537,539,543,546,551,555,563,566,573,581,585,589,
               595,599,603,607,615,621,630,631,637,643,649,655,663,669}) {
        for(int d:{-1,1}) {
            routes.push_back({n,d,false});
            if(n%2) routes.push_back({n,2*d,true});
        }
    }
    #pragma omp parallel for schedule(dynamic,1)
    for(int t=0;t<static_cast<int>(routes.size());++t) {
        const auto [start,step,skew]=routes[t];
        Random rng(3791+start+7919*t);
        Pool heads;
        for(auto c:previous[start]) {
            if(!skew || is_skew(c.spins)) heads.push_back(std::move(c));
            else for(bool reverse:{false,true}) {
                auto x=skew_projection(c.spins,reverse);
                heads.push_back({x,energy(corr_reference(x)),start,start,c.e,"skew-project"});
            }
        }
        for(int depth=1;depth<=14;++depth) {
            int n=start+depth*step;
            if(n<lo || n>hi) break;
            Work w;
            w.threshold=archive.baseline[n];
            std::map<std::pair<int,std::string>,Candidate> next;
            for(const auto& c:heads) {
                auto visit=[&](const State& s) {
                    bool keep=static_cast<int>(next.size())<width || s.e<next.rbegin()->first.first;
                    if(!keep && s.e>=w.threshold) return;
                    Candidate hit{s.spins(),s.e,start,n-step,c.e,"beam"};
                    if(s.e<w.threshold && w.trial_keys.insert(encode(hit.spins)).second)
                        w.record(hit,c.e,hit.route,skew);
                    if(keep) {
                        auto key=std::make_pair(s.e,encode(hit.spins));
                        next.emplace(std::move(key),std::move(hit));
                        if(static_cast<int>(next.size())>width) next.erase(std::prev(next.end()));
                    }
                };
                Spins x=c.spins;
                if(skew) x.resize(x.size()/2+1);
                if(step>0) for(int sign:{-1,1}) insertion_sweep(x,{sign},skew,visit);
                else deletion_sweep(x,1,skew,visit);
            }
            heads.clear();
            int index=0;
            for(auto& entry:next) {
                Candidate c=std::move(entry.second);
                if(index<4 || index%12==5) {
                    auto better=relax(c,skew,12,2,0,rng,w);
                    if(better.e<c.e) heads.push_back(std::move(better));
                }
                heads.push_back(std::move(c));
                ++index;
            }
            #pragma omp critical(long_output)
            archive.save(n,w);
        }
    }
}
