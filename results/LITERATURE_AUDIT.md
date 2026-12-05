# LABS literature and construction audit

Audit date **2026-12-05**. This report uses aperiodic sidelobe energy \(E=\sum_{k=1}^{L-1} C_k^2\) and merit factor \(F=L^2/(2E)\). At fixed \(L\), strict improvement means lower integer \(E\). The comparisons use the best independently scored campaign sequence at each length. [Per-length comparison](../solvers/audit_polish/audit_comparison.tsv) · [Reference construction witnesses](../solvers/audit_polish/character_final.tsv)

## Publication verdict

| Tier | Candidates | Evidence |
| --- | --- | --- |
| **1 — Indisputable 2026 world records** | None assigned | The evidence supports finite, reproducible comparisons with the public sources and construction families listed below. An unconditional priority claim would require broader coverage. |
| **2 — Verified improvements over archived tables / needs caveat** | All 16 Worker 5 lengths. Wave 1 at 51 of its 65 lengths. Wave 2 advances the combined campaign at **584 and 585**. | Each best sequence strictly improves on every reference checked at its length. Publication wording can say **“improves on the best public values and algebraic constructions we verified as of 2026-12-05.”** |
| **Excluded from strict-record claims** | Wave 1 at **543, 544, 555, 556, 621–630**. Wave 2's apparent new lengths **631–635**. | Published construction families attain the same energy as the best campaign sequence at each listed length. Some individual campaign rows have higher energy than a reference witness. No primary paper or public sequence archive checked supplied a strictly better value than the best campaign witness at any of the 16 short lengths or any of the 65 Wave 1 lengths. |

## Worker 5 candidates below 450

The strongest checked public value at every listed length through 361 is in Dimitrov's 2022 results tables. That paper explicitly publishes even-length sequences and improves several old Knauer values, including 204, 218, 232, 242, 256 and 270. The published 2022 hexadecimal strings independently reproduce the stated energies at all 15 relevant lengths. At 449, the strongest reference is the ERK 2025 result. The standard verifier also rescored all 5,370 Worker 5 rows without errors. [Dimitrov 2022 tables](https://arxiv.org/pdf/2206.12070) · [ERK 2025, Figure 2](https://erk.fe.uni-lj.si/2025/papers/psenicnik%28integer_partitions%29.pdf#page=4) · [Worker 5 verification log](../solvers/audit_polish/midlength_verification.log)

| L | Campaign E | Campaign F | Reference E | Reference F | E decrease |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 204 | 2,506 | 8.303272 | 2,514 | 8.276850 | 8 |
| 218 | 2,757 | 8.618789 | 2,853 | 8.328777 | 96 |
| 232 | 3,032 | 8.875989 | 3,340 | 8.057485 | 308 |
| 242 | 3,337 | 8.774948 | 3,593 | 8.149736 | 256 |
| 248 | 3,460 | 8.887861 | 3,836 | 8.016684 | 376 |
| 256 | 3,756 | 8.724175 | 4,032 | 8.126984 | 276 |
| 270 | 4,451 | 8.189171 | 5,011 | 7.273997 | 560 |
| 272 | 4,336 | 8.531365 | 5,028 | 7.357200 | 692 |
| 274 | 4,329 | 8.671287 | 5,225 | 7.184306 | 896 |
| 278 | 4,543 | 8.505833 | 5,423 | 7.125576 | 880 |
| 280 | 4,664 | 8.404803 | 5,392 | 7.270030 | 728 |
| 282 | 4,821 | 8.247666 | 5,381 | 7.389333 | 560 |
| 286 | 5,003 | 8.174695 | 5,659 | 7.227072 | 656 |
| 288 | 5,176 | 8.012365 | 5,748 | 7.215031 | 572 |
| 361 | 8,356 | 7.798049 | 9,084 | 7.173107 | 728 |
| 449 | 13,392 | 7.526919 | 13,512 | 7.460073 | 120 |

- The official `borkob/git_labs` remote had one branch and zero tags. The pinned tree at `1aa1234` contains `results-2016`, `results-2018`, `solvers` and `solversjs`. The reachable history returned no paths called `results-2020` or `results-2024`. Both skew tables contain 124 odd-length rows through 449. The solver source arrays also contain historical target energies through 304. The Knauer HTML and plain-text files differ in coverage. The HTML supplies six of the target even lengths, and the remaining eight target even lengths have no nonzero entry in the solver target arrays. In particular, the archived HTML gives \(E=4584\) at 256 and has gaps at 248 and 274. [Pinned archive tree](https://github.com/borkob/git_labs/tree/1aa123407636e48630174e0bf122037e369c1d68) · [Knauer 2004 HTML](https://github.com/borkob/git_labs/blob/1aa123407636e48630174e0bf122037e369c1d68/results-2016/2004-Knauer-original.html)
- The Bošković–Brglez–Brest 2017 paper uses odd-length skew-symmetric search for its main empirical results. The 2018 xLastovka paper and 2020 preprint published in 2022 likewise report odd-length improvements. The latter publishes 52 odd-length results at 201–303. The 2024 parallel self-avoiding walk tables, the Dimitrov 2020 and 2021 low-PSL hexadecimal tables, and the Packebusch–Mertens exact results were checked for overlapping lengths. The PSL candidates were compared by recalculating energy. The exact unrestricted table ends at 66 and the exact skew-symmetric table at 119. [Bošković–Brglez–Brest 2017](https://www.sciencedirect.com/science/article/pii/S1568494617301023) · [xLastovka 2018](https://doi.org/10.1109/ACCESS.2018.2789916) · [Brest–Bošković 2020/2022](https://www.mendel-journal.org/index.php/mendel/article/view/189) · [Parallel self-avoiding walks](https://arxiv.org/abs/2210.15962) · [Dimitrov et al. 2020](https://arxiv.org/abs/2003.07057) · [Dimitrov et al. 2021](https://arxiv.org/abs/2104.10477) · [Packebusch–Mertens](https://arxiv.org/abs/1512.02475)
- At 449, the archived skew result has \(E=15{,}456\), Dimitrov's separate skew-search paper gives \(E=15{,}432\), and his 2022 tables give \(E=14{,}112\). ERK 2025 covers both parities at 400–450. Its Table 3 provides five hexadecimal witnesses and its vector Figure 2 supplies the plotted point for 449. Calibrating the plot with the table witnesses and applying the necessary energy congruence \(E\equiv\lfloor L/2\rfloor\pmod 4\) gives \(E=13{,}512\) at 449. That point has a figure-derived energy and no sequence in Table 3. [Dimitrov skew-search preprint, Table II](https://arxiv.org/abs/2106.03377) · [2025 journal version](https://www.sciencedirect.com/science/article/abs/pii/S1051200424004184) · [ERK 2025, Table 3 and Figure 2](https://erk.fe.uni-lj.si/2025/papers/psenicnik%28integer_partitions%29.pdf#page=4)

## Public baseline audit for 450–630

I checked every local baseline row in this interval against public sequences, printed merit factors and the finite constructions below. The search covered January 2025 through the audit date and included individual queries for 248, 256, 274, 361 and 449. The search surfaced no additional public table or paper with a stronger value at 528–630 than the checked paper and continuation archives. The 2024 dual-step preprint and its 2025 journal version cover 450–527. The 2026 paper's table has 35 rows total, including **573 at \(E=22{,}558\), \(F=7.277440\)**. The paper describes the count inconsistently in its abstract. The decoded table is the basis for the audit. The public `mdayan8` snapshot at `8ce7fdc` contains 31 `new_records.tsv` entries and 225 `all_best_this_work.tsv` witnesses spanning 450–674. Every sequence in those files and its Legendre archive was rescored locally. [Dual-step preprint](https://arxiv.org/abs/2409.07222) · [2025 journal version](https://www.sciencedirect.com/science/article/pii/S1051200425003380) · [2026 results table](https://arxiv.org/pdf/2607.09688) · [Pinned public continuation archive](https://github.com/mdayan8/labs-continuation/tree/8ce7fdcc6cc3d95a085897df198dd866256168fb/data)

Other recent leads had different numerical coverage. The 2025 massively parallel MTS paper ends at 120, 2025 quantum-enhanced MTS tests 27–37, and the 2025 TOPSIS experiments use 50. The length-coded QOBLIB LABS repository files cover 2–100. The 2026 update in `J-Brest/LABS` provides PSL sequence files starting at 2047. The University of Maribor group bibliography was checked for related publications. [MTS](https://arxiv.org/abs/2504.00987) · [Quantum-enhanced MTS](https://arxiv.org/abs/2511.04553) · [TOPSIS experiments](https://arxiv.org/html/2511.05778v1#S4) · [QOBLIB snapshot](https://github.com/ZIB-AOPT/QOBLIB/tree/55384509a610f040bea517a6c16079ce5c4edf0d/02-labs) · [Brest PSL snapshot](https://github.com/J-Brest/LABS/tree/4232311cb4f3626ab008336f6069cd5af5e3915b) · [Maribor group bibliography](https://labraj.feri.um.si/dejavnosti/raziskovalna-dejavnost/labs/)

Some local `best_E` values are conservative integers inferred from rounded F rather than witness energies. For example, at 630 the local threshold is 31,414, while the standard construction's exact energy is 31,415. I retained the local thresholds for the requested CPU acceptance test and used the rescored references for the publication verdict. [Local baseline builder](../src/build_baseline.py) · [Integer comparison](../solvers/audit_polish/audit_comparison.tsv)

## Exact finite construction checks

The CPU sweep scored every phase of every construction listed here at all 16 short lengths and each length from 450 to 635. It used integer rolling autocorrelations with direct rescoring of every winning witness. It evaluated 4,586,096 periodic windows per length, plus 846,626 Legendre windows of length \(L-1\) per length for both choices of endpoint and the better of the two endpoint signs. [Construction implementation](../solvers/audit_polish/character_sweep.cpp)

- **Legendre.** Every odd prime from 3 to 2503, every rotation, both binary fills at zero, and truncation or periodic extension to the exact target length. Both ends were also tested with one freely chosen additional sign on a rotated length-\(L-1\) window. The parent range includes primes well outside the local builder's window. [Borwein–Choi–Jedwab](https://www.cecm.sfu.ca/~pborwein/PAPERS/P179.pdf) · [Kirilusha–Narayanaswamy](https://www.mathcs.richmond.edu/~jad/summerwork/extendedLegendre.pdf)
- **Jacobi.** Every odd square-free composite modulus through 1300. This covers the Jedwab–Katz–Schmidt definition, factorwise zero fills, uniform fills of either sign, two-prime divisor-specific fills, and Xiong–Hall's three explicit variants plus their quotient-symbol Jacobi form. The length-15 examples from Xiong–Hall Table IV served as implementation checks. [Jedwab–Katz–Schmidt, Theorem 2.3](https://arxiv.org/pdf/1205.0626#page=6) · [Xiong–Hall, Definition 3.7 and Table IV](https://users.math.msu.edu/users/halljo/research/tyModMod.pdf#page=6)
- **Periodic products.** Applied the JKS negaperiodic `++--` and periodic `++-+` sign patterns to the parent sequences for all effective periods \(4n\le1300\). The second half of the `++--` period is the global negation of the first, so half the starts cover every energy. The JKS \(6.342061\ldots\) asymptotic result does not bound the finite-length problem. This audit used exact energies and bounded modulus and modification ranges. [Jedwab–Katz–Schmidt, definitions and Theorem 2.1](https://arxiv.org/pdf/1205.0626#page=4)

**The standard Legendre baseline missed 29 stronger constructions in 450–630.** They occur at 543–544, 546–556, 558–563 and 621–630. The best construction at every one of those lengths uses `++--`, with \(p=263\) for the first group through 563 or \(p=311\) for 621–630. The best Wave 1 result strictly clears every reference at **528–530, 532–539, 546–554, 557–566, 582–583, 585–601, 605 and 607**. At the other 14 Wave 1 lengths it ties the construction. For example, at 630 the construction \(p=311,r=309,\chi(0)=+1\) gives \(E=30{,}903\), \(F=6.421707\), tying the best Wave 1 row and beating the \(E=30{,}919\) candidate. Across the 65 Wave 1 lengths, no tested Jacobi variant was stronger than the best tested Legendre variant. [Exact comparison and construction parameters](../solvers/audit_polish/audit_comparison.tsv) · [Sequence witnesses](../solvers/audit_polish/character_final.tsv)

## Wave 2 CPU results

The seed merge retained 1,985 exact-distinct rows from all four Wave 1 outputs and the seed archive. Two CPU-only passes covered 525–635 with at most eight OpenMP threads. They propagated both directions with one- and two-position edits, skew projections, 2-flip descent, wall slides, elastic shifts and tabu search. The second pass added construction seeds and exhaustive 2-flip scans at selected incumbents. The priority gaps received wider continuation beams and longer tabu runs. The first pass converged after 8 waves and the deeper pass after 5. [Merged seeds](../solvers/audit_polish/unified_seeds.tsv) · [Initial search log](../solvers/audit_polish/search.log) · [Deeper search log](../solvers/audit_polish/deep_search.log)

| L | Wave 2 E | F | Prior public E | Wave 1 E | Best tested construction E |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 584 | **26,476** | **6.440852** | 26,484 | — | 27,276 |
| 585 | **26,624** | **6.427002** | 26,700 | 26,640 | 27,312 |

The 585 and 584 sequences came from two successive deletion waves rooted at a length-586 seed. The requested verifier checked **879 sequences across 62 lengths** with zero errors. Every row has energy below the local threshold. Comparing all rows with the stronger audited references leaves 706 strict improvements across 42 lengths, including the 2 advances over the combined Wave 1 campaign in the table. The other 40 lengths already had a Wave 1 result at least as strong. The construction sweeps account for the apparent advances at 631–635. The verifier's `STRICT_WORLD_RECORDS` label means “below the supplied local baseline.” [Wave 2 sequences](wave2_cpu_records.tsv) · [Verifier log](../solvers/audit_polish/verification.log) · [Search provenance](../solvers/audit_polish/search_trace.tsv)

### Reproduction

From the repository root on Windows with MSVC, the construction and source audits can be regenerated with the commands below. The source audit reads the pinned continuation tables saved in the solver directory and the primary documents cached by Worker 5. Its ERK extraction uses `pypdf`.

```powershell
& solvers/audit_polish/build_character.cmd
cmd /d /c "solvers\audit_polish\character_sweep.exe > solvers\audit_polish\character_final.tsv"
py -3.13 -B solvers/audit_polish/audit_sources.py
py -3.13 src/verify.py --check results/wave2_cpu_records.tsv
```

The commands below replay the CPU search into a separate scratch TSV under the solver directory. The saved first construction sweep, `character_raw.tsv`, is the seed source for the second CPU pass. The expanded `character_final.tsv` is the publication comparison source.

```powershell
$p = 'solvers/audit_polish'
py -3.13 -B "$p/merge_seeds.py"
py -3.13 -B "$p/merge_seeds.py" --characters "$p/character_raw.tsv"
& "$p/build.cmd"
& "$p/audit_polish.exe" --selftest
& "$p/audit_polish.exe" --waves 12 --width 4 --tabu 128 --pivots 14 --wave-pivots 12 --restarts 0 --wave-restarts 1 --separated-waves 3 --separated-best-only --records "$p/replay.tsv" --audit "$p/replay_trace.tsv"
& "$p/audit_polish.exe" --resume --exhaustive --seeds "$p/enriched_seeds.tsv" --stage-offset 12 --waves 12 --width 6 --tabu 256 --pivots 36 --wave-pivots 22 --restarts 0 --wave-restarts 3 --separated-waves 7 --separated-best-only --records "$p/replay.tsv" --audit "$p/replay_trace.tsv"
```
