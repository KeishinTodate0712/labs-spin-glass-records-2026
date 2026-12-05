# CUDA LABS solver

Build on Windows with CUDA 11.8 and Visual Studio 2022 Community. From this directory, run `.\build.bat`. The script builds `labs_gpu_v2.exe` for the RTX 3080 (`sm_86`).

```powershell
.\labs_gpu_v2.exe --selftest
.\labs_gpu_v2.exe --bench 451 2 --algo rtabu --mode skew --freeze-prefix 65
.\labs_gpu_v2.exe --algo rtabu --mode skew --seed-file .\seeds.txt --freeze-prefix 65 --seconds 60 --topk 20 > .\rtabu.tsv
.\labs_gpu_v2.exe --algo saw --mode full --L 450 --seed-file .\seeds.txt --freeze-prefix 40 --seconds 60 --topk 20 > .\saw.tsv
.\labs_gpu_v2.exe --algo pt --mode skew --seed-file .\seeds.txt --freeze-prefix 65 --replicas 12 --temp-min 1 --temp-max 1000 --seconds 60 --topk 20 > .\pt.tsv
```

## Input and output

- `--seed-file PATH` takes one full-length binary sequence per nonblank line. `--seed-seq BITS` supplies a single sequence. Provide `--L` for random starts. With seeds, `--L` defaults to their length. Lengths 1 through 4096 are supported. `--mode full` is the default and accepts either parity. `--mode skew` requires an odd length and builds the second half from the first half and center, with `s[c+j] = (-1)^j s[c-j]`.
- `--freeze-prefix K` fixes free-variable indices `0` through `K-1` to their values in each seed or random start. Skew mode also fixes their reflected spins. PT groups seeds with the same prefix into each ladder. A random PT ladder shares a randomly chosen prefix. Setting `K` to the full number of free variables evaluates the start states without taking moves.
- Standard output in search and benchmark modes is tab-separated `L`, `E`, `F`, `seq01`. Energy is the sum of squared aperiodic autocorrelations. The Golay merit factor is `L²/(2E)`, with `inf` for zero energy. The host recomputes the energy of each printed sequence from scratch. `--topk K` retains and merges the lowest-energy distinct sequences visited by each walk. Equal-energy entries are eligible while the archive has room. Output contains up to `K` rows. Timing and move counts go to standard error.

## Search options

| Option | Default | Effect |
| --- | --- | --- |
| `--algo rtabu\|saw\|pt` | `rtabu` | Selects the search algorithm. |
| `--blocks N` | 408 | Number of CUDA blocks per batch. Each block runs one walk or replica. Seed files that require more blocks are processed in rotating batches within the time budget. |
| `--threads 64\|128\|256` | 256 | Threads per CUDA block. |
| `--seconds S` | 10 | Time budget for search. The host checks the budget between CUDA launches. `--bench L S` supplies length and a short benchmark budget. |
| `--batch-steps N` | 128 for `rtabu`/`saw`, 32 for `pt` | Steps per launch. In PT this also controls the exchange interval. Short benchmark runs can shrink their last batches. |
| `--rng-seed N` | 1592594996 | Unsigned decimal RNG seed. A time budget can yield different batch counts across runs. |
| `--stall N` | 1500 | Number of steps since the last improvement or restart before RTABU or SAW kicks from the block best. |
| `--kick N` | 6 | Number of distinct mutable variables toggled per RTABU or SAW restart, capped at the mutable suffix length. An unequal adjacent pair is also swapped when one exists. |
| `--min-t N`, `--max-t N` | `max(1, nfree/12)`, `max(min-t, nfree/5)` | Inclusive randomized tabu tenure range. `nfree` includes frozen variables. |
| `--replicas N` | 12 | Temperatures per PT ladder. `--blocks` must be divisible by this value. |
| `--temp-min T`, `--temp-max T` | 1, 1000 | Endpoints of a geometric PT temperature ladder in energy units. |

- **RTABU** scans all mutable flips for the best admissible move. A move that improves the block best is admissible regardless of tenure. Seed copies use graduated perturbations of 0, 2, 4, 6, 10, 16, and 24 distinct variable flips, with an adjacent swap on perturbed copies where possible.
- **SAW** hashes free-variable spins with 64-bit Zobrist keys and updates the hash by XOR when a variable flips. Its 8,192-bit Bloom filter rejects every previously visited state within the current walk, and false positives can also reject unvisited neighbors. The filter persists across kernel batches and clears after a kick prompted by a stall or by exhaustion of eligible neighbors.
- **PT** proposes single flips and adjacent swaps with Metropolis acceptance. Each exchange pass swaps adjacent temperature assignments within each ladder using `min(1, exp((beta_a - beta_b) * (E_a - E_b)))`. Exchange passes alternate even and odd neighbor pairs when the ladder has more than two replicas.

The benchmark flip counter counts changed physical spins, including perturbation flips and swaps. The reference selftest independently recomputes every lag, energy, frozen prefix, and Zobrist hash after search steps. It also checks archived energies, SAW filter persistence, and PT exchange placement.

## RTX 3080 validation

- `--selftest` passed all 12 algorithm, mode, and prefix configurations with 4,608 state checks and zero mismatches.
- `--bench 451 2 --algo rtabu --mode skew --freeze-prefix 65` ran for 1.999 seconds with 408 blocks. It measured 11.243 million physical spin flips per second and produced a CPU-verified best energy of 20,857 (`F = 4.8760847677`).
