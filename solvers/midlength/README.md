# Midlength LABS search

The MSVC executable uses OpenMP with four threads and an AVX2 integer energy kernel. Trials combine three parents drawn from continued left and right neighbors and an elite pool. Initial seeds include a beam of up to three insertion or deletion steps, skew-preserving paired edits, and endpoint replacements. The memetic search uses randomized-tenure tabu, mirrored moves, and one-, two-, and restricted three-flip descent.

`dip_audit.tsv` ranks lengths by the mean merit factor at available offsets ±1 and ±2 minus the strongest audited merit factor at the target. `thresholds.tsv` gives the strongest energy threshold and its source. All energy comparisons use integers. The short-range audit covers 328 lengths from 121 through 449. The checked sources supplied no threshold for 188.

The full checkout of [borkob/git_labs](https://github.com/borkob/git_labs) is pinned to `1aa123407636e48630174e0bf122037e369c1d68`. Its three result tables and the complete results tables of [arXiv:2206.12070](https://arxiv.org/abs/2206.12070) were checked for each short-range target. The analysis also includes [arXiv:2011.00068](https://arxiv.org/abs/2011.00068), [arXiv:2210.15962](https://arxiv.org/abs/2210.15962), and [ERK 2025](https://erk.fe.uni-lj.si/2025/papers/psenicnik%28integer_partitions%29.pdf). ERK Table 3 provided five sequences. Its vector Figure 2 resolved all 51 points to individual integer energies, including 13,512 at 449. The 2025 memetic tabu paper [arXiv:2504.00987](https://arxiv.org/abs/2504.00987) reports results through 120.

The campaign thresholds for 450 through 527 agree with the local 2026 baseline after checking all 78 sequences from [arXiv:2409.07222](https://arxiv.org/abs/2409.07222), all 35 from [arXiv:2607.09688](https://arxiv.org/abs/2607.09688), and the [mdayan8 continuation archive](https://github.com/mdayan8/labs-continuation). The 2022 paper has 26 sequence/merit discrepancies across its full results tables. The comparison used the merit factors printed in those rows. Those rows did not provide seeds.

Run from the repository root in PowerShell. `prepare.py` requires `pypdf` to read the ERK paper.

```powershell
$p = 'solvers/midlength'
& "$p/build.bat"
& "$p/midlength_mts.exe" --selftest
py -3.13 -B "$p/prepare.py"
& "$p/midlength_mts.exe" "$p/search_seeds.tsv" "$p/targets_audited.tsv" "$p/candidates_replay.tsv" 48 20261207
py -3.13 -B "$p/publish.py" "$p/candidates.tsv" "$p/candidates_followup.tsv"
py -3.13 src/verify.py --check results/midlength_records.tsv
py -3.13 src/verify.py --check results/midlength_records.tsv --baseline "$p/thresholds.tsv"
```

`run.log` covers the initial 48-second search per completed length. `run_followup.log` covers the 16-second rerun on the audited follow-up targets at seed 20261206. Result rows retain every distinct qualifying candidate captured in both runs, including intermediate improvements. Since the default verifier baseline starts at 450, the second verifier invocation checks strict improvement for the short-range records.
