// A composite character has a separate undetermined spin at every nonunit.
// Starting from uniform, character and quadratic-residue fills, optimize those
// spins individually in the finite window, including repeated residues.
struct Completion {
    Candidate c;
    std::vector<int> holes;
};

void complete_holes(const Completion& root, Random& rng, Work& w) {
    State state(root.c.spins);
    Candidate best=root.c;
    std::vector<int> tabu(state.length);
    for(int it=0;it<84;++it) {
        int change=infinity,site=-1;
        for(int i:root.holes) {
            Move m=variable_move(state,i,-1,false,Kind::single);
            int delta=state.evaluate<false>(m);
            if(state.e+delta<w.threshold) {
                auto trial=state;
                trial.evaluate<true>(m);
                capture(trial,root.c,w,"Jacobi-hole");
            }
            if((tabu[i]<=it || state.e+delta<best.e) && delta<change) {
                change=delta;site=i;
            }
        }
        if(site<0) break;
        state.evaluate<true>(variable_move(state,site,-1,false,Kind::single));
        tabu[site]=it+3+rng()%9;
        if(state.e<best.e) {best.e=state.e;best.spins=state.spins();}
        if(it%28==27) state=State(best.spins);
    }
    admit(w.pool,std::move(best),6,3);
}

void completions(Archive& archive) {
    #pragma omp parallel for schedule(dynamic,1)
    for(int ix=0;ix<=hi-lo;++ix) {
        int n=lo+(ix*59)%(hi-lo+1);
        Work w; w.threshold=archive.baseline[n];
        Random rng(0x62d6U+n);
        for(int m:{1,2,4}) {
            for(int p=3;m*p*p<n*11/10;p+=2) if(isprime(p)) {
                for(int q=p+2;100*m*p*q<108*n;q+=2) {
                    int mod=p*q;
                    if(100*m*mod<86*n || !isprime(q)) continue;
                    Spins a(p,-1),b(q,-1);
                    for(int j=1;j<p;++j) a[j*j%p]=1;
                    for(int j=1;j<q;++j) b[j*j%q]=1;
                    std::map<int,Completion> top;
                    int period=m==1 ? mod:4*mod;
                    for(int fill=0;fill<6;++fill) {
                        Spins x(period+n),back(period+n);
                        for(int j=0;j<period+n;++j) {
                            int bits=a[j%p]*b[j%q];
                            if(j%p==0 || j%q==0) {
                                int surviving=j%p ? a[j%p]:b[j%q];
                                bits=fill<2 ? (fill ? -1:1) :
                                    (fill<4 ? (fill==2 ? 1:-1)*surviving :
                                     (j%p ? -1:1)*(fill==4 ? 1:-1));
                            }
                            int sign=m==1 ? 1:(m==2 ? (j%4<2 ? 1:-1):(j%4==2 ? -1:1));
                            x[j]=bits*sign;
                        }
                        std::reverse_copy(x.begin(),x.end(),back.begin());
                        Spins corr=corr_reference(Spins(x.begin(),x.begin()+n));
                        int e=energy(corr);
                        for(int r=0;r<period;++r) {
                            if(e<w.threshold || top.size()<5 || e<top.rbegin()->first) {
                                Spins bits(x.begin()+r,x.begin()+r+n);
                                Candidate c{std::move(bits),e,n,n,e,"Jacobi completion"};
                                w.record(c,e,c.route,false);
                                std::vector<int> holes;
                                for(int j=0;j<n;++j) if((r+j)%p==0 || (r+j)%q==0) holes.push_back(j);
                                top.emplace(e,Completion{std::move(c),std::move(holes)});
                                if(top.size()>5) top.erase(std::prev(top.end()));
                            }
                            int sum=0;
                            const int* rev=back.data()+period-1-r;
                            for(int k=1;k<n;++k) {
                                corr[k]+=x[r+n]*rev[k]-x[r]*x[r+k];
                                sum+=corr[k]*corr[k];
                            }
                            e=sum;
                        }
                    }
                    for(const auto& entry:top) complete_holes(entry.second,rng,w);
                }
            }
        }
        auto starts=w.pool;
        for(auto c:starts) {
            c=relax(c,false,70,4,1,rng,w);
            admit(w.pool,std::move(c),6,3);
        }
        #pragma omp critical(long_output)
        archive.save(n,w);
    }
}
