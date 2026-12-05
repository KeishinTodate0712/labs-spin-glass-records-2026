#define main character_sweep_original_main
#include "../audit_polish/character_sweep.cpp"
#undef main

int main(int argc, char** argv) try {
    const int first = argc > 1 ? std::stoi(argv[1]) : 200;
    const int last = argc > 2 ? std::stoi(argv[2]) : 449;
    if (argc > 3 || first < 195 || last > 455 || first > last) return 2;
    omp_set_dynamic(0);
    omp_set_num_threads(8);
    const auto parents = build();
    if (!check_sweep(parents)) throw std::runtime_error("Sliding window verification failed");
    std::vector<std::array<Winner, family_count>> winners(last - first + 1);
    #pragma omp parallel for schedule(dynamic, 1)
    for (int n = first; n <= last; ++n) {
        auto& per_family = winners[n - first];
        for (int i = 0; i < int(parents.size()); ++i) {
            const Parent& parent = parents[i];
            sweep(parent, i, n, per_family[parent.family]);
            if (parent.family == legendre || (parent.family == modified_legendre && parent.modulation == 'I'))
                sweep<true>(parent, i, n - 1, per_family[endpoint]);
        }
    }
    std::cout << "# L\tE\tconstruction\tseq01\n";
    for (int n = first; n <= last; ++n) {
        for (int f = 0; f < family_count; ++f) {
            const Winner& w = winners[n - first][f];
            const Parent& parent = parents[w.parent];
            const int* spins = parent.forward.data() + w.rotation;
            std::vector<int> row(spins, spins + n - (w.attached != 0));
            if (w.attached) {
                row.insert(std::abs(w.attached) == 1 ? row.end() : row.begin(), w.attached > 0 ? 1 : -1);
            }
            if (w.energy != exact_energy(row.data(), n)) throw std::runtime_error("Invalid character witness");
            std::cout << n << '\t' << w.energy << '\t' << names[f] << '\t';
            for (int bit : row) std::cout << (bit == 1 ? '1' : '0');
            std::cout << '\n';
        }
    }
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
