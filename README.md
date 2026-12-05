# 68 Verified New Best-Known Low-Autocorrelation Binary Sequences (Bernasconi Spin Glass)

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24863649.svg)](https://doi.org/10.5281/zenodo.24863649)

**Discoverer / Author**: **Keishin Todate（戸舘 慧信）** · GitHub: [@KeishinTodate0712](https://github.com/KeishinTodate0712) · Date: 2026-12-05 · Zenodo DOI: [`10.5281/zenodo.24863649`](https://doi.org/10.5281/zenodo.24863649) (v1.0.0: [`10.5281/zenodo.24863650`](https://doi.org/10.5281/zenodo.24863650))

![Merit Factor Frontier](assets/labs_merit_factor_frontier.png)

> **日本語サマリー**: 統計物理学（Bernasconi イジング・スピングラス模型）・量子計算ベンチマーク（QAOA）・レーダー/通信工学の有名難問 **LABS（低自己相関二値列）** において、2026年12月5日時点で調査・確認した主要公開論文（Dimitrov 2022, ERK 2025, Vega A100 2026 `arXiv:2607.09688`, `mdayan8` 2026年10月 等）および **1長さあたり458万通りの Legendre / Jacobi / JKS `++--` 代数構成すべてを厳密に上回る、調査範囲での最良配列68本** を発見・純粋整数検証しました。依存ゼロの検証スクリプト `python3 src/verify.py --check data/new_records_verified.tsv --baseline data/audited_baseline_2026.tsv` で数秒以内に全68本（誤差0件）を再現検証できます。

---

## Problem Statement

For a binary spin sequence $s = (s_0, s_1, \dots, s_{L-1}) \in \{+1, -1\}^L$, the aperiodic autocorrelation at lag $k$ and the **Bernasconi Ising spin-glass sidelobe energy** $E(s)$ are:

$$C_k = \sum_{i=0}^{L-1-k} s_i s_{i+k}, \qquad E(s) = \sum_{k=1}^{L-1} C_k^2, \qquad F(s) = \frac{L^2}{2 E(s)}$$

Minimizing the exact integer energy $E(s)$ — equivalently maximizing Golay's **merit factor** $F(s)$ — is a classic NP-hard benchmark spanning statistical physics (the Bernasconi model), quantum optimization (QAOA), radar/sonar pulse compression, and combinatorics.

---

## Key Discoveries (Audited as of 2026-12-05)

Every sequence in [`data/new_records_verified.tsv`](data/new_records_verified.tsv) strictly improves on **both** all checked public literature (`borkob/git_labs`, Dimitrov 2022 `arXiv:2206.12070`, `arXiv:2409.07222`, ERK 2025, Vega A100 `arXiv:2607.09688`, `mdayan8/labs-continuation` Oct 2026) **and** an exhaustive per-length algebraic audit of **4,586,096 finite-length Legendre, Jacobi, and Jedwab–Katz–Schmidt (`++--` / `++-+`) character sequences** (see [`results/LITERATURE_AUDIT.md`](results/LITERATURE_AUDIT.md)):

1. **16 Large Mid-Length Breakthroughs ($L = 204\text{--}449$)**:
   - **$L = 256$ ($2^8$, canonical DSP/radar power-of-two length)**: $E = 4{,}032 \to \mathbf{3{,}756}$ ($F = 8.1270 \to \mathbf{8.7242}$, **$+0.5972$**).
   - **$L = 274$**: $E = 5{,}225 \to \mathbf{4{,}329}$ (**$-896$ energy**, $F = 7.1843 \to \mathbf{8.6713}$, **$+1.4870$**).
   - **$L = 248$**: $F = \mathbf{8.8879}$ ($+0.8712$); **$L = 232$**: $F = \mathbf{8.8760}$ ($+0.8185$); **$L = 288$**: crosses **$F > 8.0$** ($F = \mathbf{8.0124}$).
   - Odd lengths **$L = 361$** ($F = 7.1731 \to \mathbf{7.7980}$, $-728$ energy) and **$L = 449$** ($E = 13{,}512 \to \mathbf{13{,}392}$, strictly improving on ERK 2025 Figure 2).

2. **Direct Resolution of Open Problem #1 from `mdayan8` (Oct 2026) — Breaking Into Both Untouched Gaps ($L = 537\text{--}566$ and $L \ge 587$)**:
   - **22 verified improvements in $L = 537\text{--}566$**, reaching **$F = 6.4549$ at $L = 566$**, **$F = 6.4502$ at $L = 564$**, **$F = 6.4483$ at $L = 537$**, and **$F = 6.4479$ at $L = 565$** ($-520$ energy below standard Legendre).
   - **17 verified improvements in $L = 587\text{--}607$**, reaching **$F = 6.3748$ at $L = 588$**, **$F = 6.3741$ at $L = 587$**, and **$F = 6.3559$ at $L = 605$**.

3. **Direct Resolution of Open Problem #2 from `mdayan8` (Oct 2026) — Escaping Continued-Record Basins**:
   - Prior short 1-flip GPU tabu runs could not escape continued-record basins. We demonstrate that **simultaneous 2-bit flips**, **domain-wall slides**, **elastic delete-$i$/insert-$j$ shifts**, **randomized-tenure tabu ($[L/12, L/5]$)**, and **unrestricted (non-skew) Parallel Tempering** escape strict 1-flip local minima directly:
     - $L = 532$: 2-flip escapes a strict 1-flip local minimum ($\min \Delta E_1 = +76$), dropping $E: 21{,}278 \to \mathbf{21{,}234}$.
     - $L = 529$: elastic shift escapes a strict 1-flip local minimum, dropping $E: 20{,}280 \to \mathbf{20{,}196}$ ($F = 6.9281$).
     - $L = 528$: domain-wall slide drops $E: 19{,}840 \to \mathbf{19{,}748}$ ($F = 7.0258 \to \mathbf{7.0585}$).
     - $L = 536$: drops $-520$ energy ($F = 6.3708 \to \mathbf{6.5212}$, $+0.1504$).
   - Overall, **13 of `mdayan8`'s Oct 2026 records** ($L = 528\text{--}530, 532\text{--}536, 582\text{--}586$) are strictly improved.

4. **Structural Physics Insight — Non-Skew Dominance**:
   - **64 of our 68 winning sequences are non-skew-symmetric** (only $L = 361, 449, 591, 599$ are skew-symmetric), demonstrating that relaxing the traditional skew-symmetry constraint unlocks strictly deeper energy basins even at odd lengths.

---

## Independent Zero-Dependency Verification (< 2 seconds)

Every integer energy $E$ and merit factor $F$ can be independently verified from the raw binary sequences (`1` $= +1$, `0` $= -1$) using only the Python 3 standard library:

```bash
python3 src/verify.py --selftest
python3 src/verify.py --check data/new_records_verified.tsv --baseline data/audited_baseline_2026.tsv
```

Expected output:
```text
SUMMARY data/new_records_verified.tsv: rows=68, unique_L=68, errors=0, VERIFIED_IMPROVEMENTS=68
```

> **Scope note**: All claims in this repository are strictly scoped to the public literature, archives, and 4,586,096-window algebraic construction sweeps audited as of 2026-12-05 (see [`results/LITERATURE_AUDIT.md`](results/LITERATURE_AUDIT.md)).

---

## Complete Table of 68 Verified Improvements Over Checked Baselines

### A. Mid-Length Breakthroughs ($L = 204\text{--}449$, 16 lengths)

| $L$ | New $E$ | New $F$ | Prior Audited $E$ | Prior Audited $F$ | $\Delta E$ | $\Delta F$ | Symmetry | Prior Strictest Reference |
|---:|---:|---:|---:|---:|---:|---:|:---:|---|
| **204** | **2,506** | **8.303272** | 2,514 | 8.276850 | -8 | +0.026423 | non-skew | arXiv:2206.12070 new column |
| **218** | **2,757** | **8.618789** | 2,853 | 8.328777 | -96 | +0.290012 | non-skew | arXiv:2206.12070 new column |
| **232** | **3,032** | **8.875989** | 3,340 | 8.057485 | -308 | +0.818504 | non-skew | arXiv:2206.12070 new column |
| **242** | **3,337** | **8.774948** | 3,593 | 8.149736 | -256 | +0.625212 | non-skew | arXiv:2206.12070 new column |
| **248** | **3,460** | **8.887861** | 3,836 | 8.016684 | -376 | +0.871177 | non-skew | arXiv:2206.12070 new column |
| **256** | **3,756** | **8.724175** | 4,032 | 8.126984 | -276 | +0.597191 | non-skew | arXiv:2206.12070 new column |
| **270** | **4,451** | **8.189171** | 5,011 | 7.273997 | -560 | +0.915174 | non-skew | arXiv:2206.12070 new column |
| **272** | **4,336** | **8.531365** | 5,028 | 7.357200 | -692 | +1.174166 | non-skew | arXiv:2206.12070 new column |
| **274** | **4,329** | **8.671287** | 5,225 | 7.184306 | -896 | +1.486980 | non-skew | arXiv:2206.12070 new column |
| **278** | **4,543** | **8.505833** | 5,423 | 7.125576 | -880 | +1.380257 | non-skew | arXiv:2206.12070 new column |
| **280** | **4,664** | **8.404803** | 5,392 | 7.270030 | -728 | +1.134773 | non-skew | arXiv:2206.12070 new column |
| **282** | **4,821** | **8.247666** | 5,381 | 7.389333 | -560 | +0.858334 | non-skew | arXiv:2206.12070 new column |
| **286** | **5,003** | **8.174695** | 5,659 | 7.227072 | -656 | +0.947623 | non-skew | arXiv:2206.12070 new column |
| **288** | **5,176** | **8.012365** | 5,748 | 7.215031 | -572 | +0.797333 | non-skew | arXiv:2206.12070 new column |
| **361** | **8,356** | **7.798049** | 9,084 | 7.173107 | -728 | +0.624943 | skew | arXiv:2206.12070 new column |
| **449** | **13,392** | **7.526919** | 13,512 | 7.460073 | -120 | +0.066847 | skew | ERK 2025 Figure 2 |

### B. Escaping Continued-Record Basins ($L = 528\text{--}536$ & $582\text{--}586$, 13 lengths)

| $L$ | New $E$ | New $F$ | Prior Audited $E$ | Prior Audited $F$ | $\Delta E$ | $\Delta F$ | Symmetry | Prior Strictest Reference |
|---:|---:|---:|---:|---:|---:|---:|:---:|---|
| **528** | **19,748** | **7.058538** | 19,840 | 7.025806 | -92 | +0.032731 | non-skew | `mdayan8` (Oct 2026) |
| **529** | **20,196** | **6.928129** | 20,280 | 6.899433 | -84 | +0.028696 | non-skew | `mdayan8` (Oct 2026) |
| **530** | **20,593** | **6.820279** | 20,601 | 6.817630 | -8 | +0.002649 | non-skew | `mdayan8` (Oct 2026) |
| **532** | **21,234** | **6.664406** | 21,278 | 6.650625 | -44 | +0.013781 | non-skew | `mdayan8` (Oct 2026) |
| **533** | **21,366** | **6.648156** | 21,446 | 6.623356 | -80 | +0.024800 | non-skew | `mdayan8` (Oct 2026) |
| **534** | **21,487** | **6.635547** | 21,647 | 6.586502 | -160 | +0.049045 | non-skew | `mdayan8` (Oct 2026) |
| **535** | **21,847** | **6.550671** | 22,139 | 6.464271 | -292 | +0.086399 | non-skew | `mdayan8` (Oct 2026) |
| **536** | **22,028** | **6.521155** | 22,548 | 6.370765 | -520 | +0.150390 | non-skew | `mdayan8` (Oct 2026) |
| **582** | **25,551** | **6.628390** | 25,575 | 6.622170 | -24 | +0.006220 | non-skew | `mdayan8` (Oct 2026) |
| **583** | **25,991** | **6.538590** | 26,023 | 6.530550 | -32 | +0.008040 | non-skew | `mdayan8` (Oct 2026) |
| **584** | **26,476** | **6.440852** | 26,484 | 6.438907 | -8 | +0.001946 | non-skew | `mdayan8` (Oct 2026) |
| **585** | **26,624** | **6.427002** | 26,700 | 6.408708 | -76 | +0.018294 | non-skew | `mdayan8` (Oct 2026) |
| **586** | **26,845** | **6.395902** | 27,197 | 6.313123 | -352 | +0.082780 | non-skew | `mdayan8` (Oct 2026) |

### C. Breaking Into Open Gap $L = 537\text{--}566$ (22 lengths, beating papers + 4.58M algebraic constructions)

| $L$ | New $E$ | New $F$ | Prior Audited $E$ | Prior Audited $F$ | $\Delta E$ | $\Delta F$ | Symmetry | Prior Strictest Reference |
|---:|---:|---:|---:|---:|---:|---:|:---:|---|
| **537** | **22,360** | **6.448323** | 22,716 | 6.347266 | -356 | +0.101057 | non-skew | Rotated/extended Legendre |
| **538** | **22,589** | **6.406747** | 22,853 | 6.332735 | -264 | +0.074011 | non-skew | Rotated/extended Legendre |
| **539** | **22,917** | **6.338548** | 22,941 | 6.331917 | -24 | +0.006631 | non-skew | Rotated/extended Legendre |
| **546** | **23,585** | **6.320034** | 23,665 | 6.298669 | -80 | +0.021365 | non-skew | JKS `++--` Legendre ($p=263$) |
| **547** | **23,561** | **6.349667** | 23,729 | 6.304712 | -168 | +0.044955 | non-skew | JKS `++--` Legendre ($p=263$) |
| **548** | **23,650** | **6.348922** | 23,814 | 6.305199 | -164 | +0.043723 | non-skew | JKS `++--` Legendre ($p=263$) |
| **549** | **23,802** | **6.331422** | 23,874 | 6.312327 | -72 | +0.019095 | non-skew | JKS `++--` Legendre ($p=263$) |
| **550** | **23,919** | **6.323425** | 24,007 | 6.300246 | -88 | +0.023179 | non-skew | JKS `++--` Legendre ($p=263$) |
| **551** | **23,955** | **6.336903** | 24,023 | 6.318965 | -68 | +0.017937 | non-skew | JKS `++--` Legendre ($p=263$) |
| **552** | **23,972** | **6.355415** | 24,116 | 6.317466 | -144 | +0.037949 | non-skew | JKS `++--` Legendre ($p=263$) |
| **553** | **24,100** | **6.344585** | 24,248 | 6.305860 | -148 | +0.038725 | non-skew | JKS `++--` Legendre ($p=263$) |
| **554** | **24,237** | **6.331559** | 24,325 | 6.308654 | -88 | +0.022906 | non-skew | JKS `++--` Legendre ($p=263$) |
| **557** | **24,562** | **6.315630** | 24,598 | 6.306387 | -36 | +0.009243 | non-skew | Rotated/extended Legendre |
| **558** | **24,571** | **6.336006** | 24,667 | 6.311347 | -96 | +0.024659 | non-skew | JKS `++--` Legendre ($p=263$) |
| **559** | **24,579** | **6.356666** | 24,767 | 6.308414 | -188 | +0.048252 | non-skew | JKS `++--` Legendre ($p=263$) |
| **560** | **24,548** | **6.387486** | 24,816 | 6.318504 | -268 | +0.068982 | non-skew | JKS `++--` Legendre ($p=263$) |
| **561** | **24,568** | **6.405100** | 24,844 | 6.333944 | -276 | +0.071156 | non-skew | JKS `++--` Legendre ($p=263$) |
| **562** | **24,577** | **6.425601** | 24,921 | 6.336905 | -344 | +0.088697 | non-skew | JKS `++--` Legendre ($p=263$) |
| **563** | **24,653** | **6.428609** | 25,009 | 6.337099 | -356 | +0.091510 | non-skew | JKS `++--` Legendre ($p=263$) |
| **564** | **24,658** | **6.450158** | 25,130 | 6.329009 | -472 | +0.121149 | non-skew | Rotated/extended Legendre |
| **565** | **24,754** | **6.447948** | 25,274 | 6.315284 | -520 | +0.132663 | non-skew | Rotated/extended Legendre |
| **566** | **24,815** | **6.454886** | 25,327 | 6.324397 | -512 | +0.130489 | non-skew | Rotated/extended Legendre |

### D. Breaking Into Open Gap $L = 587\text{--}607$ (17 lengths, beating papers + 4.58M algebraic constructions)

| $L$ | New $E$ | New $F$ | Prior Audited $E$ | Prior Audited $F$ | $\Delta E$ | $\Delta F$ | Symmetry | Prior Strictest Reference |
|---:|---:|---:|---:|---:|---:|---:|:---:|---|
| **587** | **27,029** | **6.374061** | 27,477 | 6.270135 | -448 | +0.103926 | non-skew | Rotated/extended Legendre |
| **588** | **27,118** | **6.374806** | 27,518 | 6.282143 | -400 | +0.092664 | non-skew | Rotated/extended Legendre |
| **589** | **27,438** | **6.321908** | 27,562 | 6.293466 | -124 | +0.028442 | non-skew | Rotated/extended Legendre |
| **590** | **27,467** | **6.336695** | 27,595 | 6.307302 | -128 | +0.029393 | non-skew | Rotated/extended Legendre |
| **591** | **27,559** | **6.336968** | 27,707 | 6.303118 | -148 | +0.033850 | skew | Rotated/extended Legendre |
| **592** | **27,688** | **6.328807** | 27,780 | 6.307847 | -92 | +0.020959 | non-skew | Rotated/extended Legendre |
| **593** | **27,752** | **6.335561** | 27,876 | 6.307379 | -124 | +0.028182 | non-skew | Rotated/extended Legendre |
| **594** | **27,849** | **6.334806** | 27,897 | 6.323906 | -48 | +0.010900 | non-skew | Rotated/extended Legendre |
| **595** | **27,913** | **6.341579** | 28,041 | 6.312632 | -128 | +0.028948 | non-skew | Rotated/extended Legendre |
| **596** | **28,018** | **6.339068** | 28,114 | 6.317422 | -96 | +0.021646 | non-skew | Rotated/extended Legendre |
| **597** | **28,110** | **6.339541** | 28,254 | 6.307231 | -144 | +0.032310 | non-skew | Rotated/extended Legendre |
| **598** | **28,207** | **6.338923** | 28,407 | 6.294294 | -200 | +0.044629 | non-skew | Rotated/extended Legendre |
| **599** | **28,275** | **6.344845** | 28,479 | 6.299396 | -204 | +0.045449 | skew | Rotated/extended Legendre |
| **600** | **28,412** | **6.335351** | 28,500 | 6.315789 | -88 | +0.019562 | non-skew | Rotated/extended Legendre |
| **601** | **28,508** | **6.335081** | 28,556 | 6.324433 | -48 | +0.010649 | non-skew | Rotated/extended Legendre |
| **605** | **28,794** | **6.355925** | 28,850 | 6.343588 | -56 | +0.012337 | non-skew | Rotated/extended Legendre |
| **607** | **29,063** | **6.338798** | 29,075 | 6.336182 | -12 | +0.002616 | non-skew | Rotated/extended Legendre |

---

## Transparency: Excluded Ties & Honest Negative Results

To maintain strict scientific rigor:
- **14 campaign lengths excluded from novelty claims** ($L = 543, 544, 555, 556, 621\text{--}630$): Although our solvers beat the standard rotated-Legendre baseline there by up to $+0.105$ in $F$, our exhaustive 4.58M-window algebraic audit ([`results/LITERATURE_AUDIT.md`](results/LITERATURE_AUDIT.md)) revealed that **Jedwab–Katz–Schmidt negaperiodic `++--` Legendre constructions** ($p = 263$ and $p = 311$) already attain the exact same integer energies. Those 14 ties are **strictly excluded** from the 68 claimed improvements above.
- **Headline length frontiers unchanged in this budget**: Intensive RTX 3080 CUDA runs (`11.2M flips/s`, 265 jobs) tied — but did not beat — the existing records at $L = 451$ ($F = 8.0555$), $L = 455$ ($F = 7.9362$), $L = 573$ ($F = 7.2774$), $L = 577$ ($F = 7.0120$), $L = 578$ ($F = 6.8954$), and $L = 579$ ($F = 6.8470$). Thus the longest known sequences with $F > 8.0$ ($L = 451$) and $F > 7.0$ ($L = 577$) remain intact.

---

## Repository Structure & Solvers

All solvers were developed and executed on a single workstation (**AMD Ryzen 9 5900 12C/24T**, **64 GB RAM**, **NVIDIA GeForce RTX 3080 10 GB**):

| Path | Description |
|---|---|
| [`data/new_records_verified.tsv`](data/new_records_verified.tsv) | All 68 pure-integer certified sequences (`L`, `E`, `F`, prior audited `E/F`, gains, symmetry, method, full binary string) |
| [`data/audited_baseline_2026.tsv`](data/audited_baseline_2026.tsv) | Strictest unified 2026 baseline (published literature + 4.58M Legendre/Jacobi/JKS algebraic floor) |
| [`results/LITERATURE_AUDIT.md`](results/LITERATURE_AUDIT.md) | Complete independent literature & algebraic-construction audit report |
| [`src/verify.py`](src/verify.py) | Standalone, zero-dependency, exact pure-integer $O(L^2)$ verifier |
| [`src/finalize_records.py`](src/finalize_records.py) | Deterministic consolidation and exact re-verification pipeline |
| [`src/make_plots.py`](src/make_plots.py) | Publication figure generator (`assets/labs_merit_factor_frontier.svg` / `.png`) |
| [`solvers/ref/`](solvers/ref/) | Bit-exact reference CPU (`labs_cpu.cpp`) and RTX 3080 CUDA (`labs_gpu.cu`) engines |
| [`solvers/gpu_mts/`](solvers/gpu_mts/) | RTX 3080 CUDA Memetic Tabu Search (`labs_gpu_mts.cu`) |
| [`solvers/gpu_saw_pt/`](solvers/gpu_saw_pt/) | Next-gen RTX 3080 CUDA engine (`labs_gpu_v2.cu`, **11.24M flips/s**): Randomized Tabu, Zobrist SAW, Parallel Tempering, Chirp-Prefix Freeze |
| [`solvers/relaxed_cont/`](solvers/relaxed_cont/) | C++/OpenMP 2-flip, domain-wall slide, elastic shift, and bidirectional relaxed continuation (`relaxed_cont.cpp`) |
| [`solvers/saw_thompson/`](solvers/saw_thompson/) | C++/OpenMP Chirp-Head Zobrist SAW + Thompson sampling (`saw_thompson.cpp`) |
| [`solvers/legendre_escape/`](solvers/legendre_escape/) | C++/OpenMP Modified-Legendre/Jacobi + Parallel Tempering (`legendre_escape.cpp`) |
| [`solvers/midlength/`](solvers/midlength/) | C++/OpenMP Neighbor-Continuation + Memetic Tabu for $L = 204\text{--}527$ (`midlength_mts.cpp`) |
| [`solvers/audit_polish/`](solvers/audit_polish/) | Exhaustive 4,586,096-window/L character-sequence sweep (`character_sweep.cpp`) & Wave-2 CPU polish |

### Building the CUDA & C++ Engines (Windows MSVC + CUDA)

```bat
:: Next-gen RTX 3080 CUDA engine (11.24M flips/s)
"C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat" && nvcc -O3 -arch=sm_86 -allow-unsupported-compiler -Xcompiler -D_ALLOW_COMPILER_AND_STL_VERSION_MISMATCH solvers\gpu_saw_pt\labs_gpu_v2.cu -o labs_gpu_v2.exe

:: C++/OpenMP 2-flip & relaxed continuation engine
"C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat" && cl /O2 /openmp /arch:AVX2 /EHsc /nologo solvers\relaxed_cont\relaxed_cont.cpp /Fe:relaxed_cont.exe
```

---

## References

- M. Dimitrov, *On the Aperiodic Autocorrelations of Rotated Binary Sequences*, [arXiv:2206.12070](https://arxiv.org/abs/2206.12070) (2022).
- B. Pšeničnik, R. Mlinarič, J. Brest et al., [arXiv:2409.07222](https://arxiv.org/abs/2409.07222) (2024) / *Digital Signal Processing* (2025).
- B. Pšeničnik et al., *Integer Partitions / LABS $L=400\text{--}450$*, ERK 2025.
- B. Pšeničnik, B. Bošković, J. Popić, J. Brest, *Prioritizing Search Space Regions in the Low Autocorrelation Binary Sequences Problem*, [arXiv:2607.09688](https://arxiv.org/abs/2607.09688) (Jul 2026).
- `mdayan8/labs-continuation`, [github.com/mdayan8/labs-continuation](https://github.com/mdayan8/labs-continuation) (Oct 2026).
- B. Bošković, F. Brglez, J. Brest, [`borkob/git_labs`](https://github.com/borkob/git_labs) archive.
- J. Jedwab, D. J. Katz, K.-U. Schmidt, *Advances in the Merit Factor Problem for Binary Sequences*, [arXiv:1205.0626](https://arxiv.org/abs/1205.0626) (2013).
- P. Borwein, K.-K. S. Choi, J. Jedwab, *Binary Sequences with Merit Factor Greater Than 6.34*, IEEE Trans. Inf. Theory (2004).

---

## Citation

If you use these verified sequences, audited baselines, or solvers in research, please cite:

```bibtex
@dataset{todate2026labs68,
  author       = {Todate, Keishin},
  title        = {68 Verified New Best-Known Low-Autocorrelation Binary Sequences (Bernasconi Spin Glass)},
  year         = {2026},
  month        = dec,
  publisher    = {Zenodo},
  version      = {1.0.0},
  doi          = {10.5281/zenodo.24863649},
  url          = {https://doi.org/10.5281/zenodo.24863649}
}
```

Metadata is also provided in [`CITATION.cff`](CITATION.cff) and [`.zenodo.json`](.zenodo.json). Zenodo archive: [zenodo.org/records/24863650](https://zenodo.org/records/24863650).

---

## License

Released under the [MIT License](LICENSE). If you find a strictly better prior published sequence for any length listed here, please open an issue with the sequence or citation and we will update the audited table promptly.
