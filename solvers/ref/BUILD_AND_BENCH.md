# LABS reference solvers — build & bench (CPU + CUDA)

Bit-exact reference engines for the LABS spin-glass energy
`E(s) = sum_{k=1}^{L-1} C_k^2`, `C_k = sum_i s_i s_{i+k}`, `s_i in {+1,-1}`,
and fitness `F = (L^2 - E) / 4`.

Files:
- `labs_cpu.cpp` — CPU engine (MSVC, OpenMP, AVX2), exact O(L) incremental deltas.
- `labs_gpu.cu` — CUDA engine (RTX 3080, sm_86), one block per walk, shared-memory `s`/`C`.
- `_build_cpu.bat`, `_build_gpu.bat` — one-line build helpers (vcvars64 + compiler).

## 1. Build

Both builds require the MSVC x64 environment. Run from a Developer Command
Prompt, or via the helper `.bat` files which call vcvars64 themselves.

### CPU (cl.exe)

One-line build:

```bat
"C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat" && cl /O2 /openmp /arch:AVX2 /EHsc /nologo labs_cpu.cpp /Fe:labs_cpu.exe
```

or: `_build_cpu.bat`

### GPU (nvcc, sm_86)

One-line build (must run inside the vcvars64 environment; `-allow-unsupported-compiler`
plus the STL mismatch define are needed because the installed MSVC toolset
14.44 (VS 2022 17.14) is newer than CUDA 11.8's supported list):

```bat
"C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat" && nvcc -O3 -arch=sm_86 -allow-unsupported-compiler -Xcompiler -D_ALLOW_COMPILER_AND_STL_VERSION_MISMATCH labs_gpu.cu -o labs_gpu.exe
```

or: `_build_gpu.bat`

## 2. Self-tests

### CPU (`labs_cpu.exe --selftest`)

5,000 random flips per mode vs O(L^2) recomputation, L = 451 and 577, full + skew
(all four combinations, measured):

```
L=451 mode=full flips=5000 mismatches=0 OK
L=451 mode=skew flips=5000 mismatches=0 OK
L=577 mode=full flips=5000 mismatches=0 OK
L=577 mode=skew flips=5000 mismatches=0 OK
SELFTEST PASS (0 mismatches)
```

### GPU (`labs_gpu.exe --selftest`)

100 random walks x 300 flips per mode (L = 451 and 577, full + skew); GPU
incremental delta checked against an O(L^2) reference recomputation inside the
kernel (measured):

```
selftest L=451 mode=full walks=100 flips=30000 mismatches=0 OK
selftest L=451 mode=skew walks=100 flips=30000 mismatches=0 OK
selftest L=577 mode=full walks=100 flips=30000 mismatches=0 OK
selftest L=577 mode=skew walks=100 flips=30000 mismatches=0 OK
GPU SELFTEST PASS (0 mismatches)
```

## 3. Benchmarks

### CPU (`labs_cpu.exe --bench L seconds`), 24-thread OpenMP tabu search

```
L=451 mode=full threads=24 time=6.34s flips=94400  Mflips/sec=0.015 best E=19281 F=46030.00
L=451 mode=skew threads=24 time=6.73s flips=177862 Mflips/sec=0.026 best E=18673 F=46182.00
L=577 mode=full threads=24 time=8.49s flips=52848  Mflips/sec=0.006 best E=32640 F=75072.25
L=577 mode=skew threads=24 time=6.80s flips=100841 Mflips/sec=0.015 best E=32208 F=75180.25
```

### GPU (`labs_gpu.exe --bench L seconds`), RTX 3080 (sm_86, 408 blocks = 6/SM x 68 SM, 256 threads/block)

```
L=451 mode=full blocks=408 time=5.01s flips=9792000  Mflips/sec=1.954 walks/sec=976.8
L=451 mode=skew blocks=408 time=5.03s flips=45253799 Mflips/sec=8.993 walks/sec=2270.2
L=577 mode=full blocks=408 time=5.40s flips=8160000  Mflips/sec=1.510 walks/sec=755.0
L=577 mode=skew blocks=408 time=5.04s flips=38847930 Mflips/sec=7.701 walks/sec=1941.1
```

GPU is ~130x the CPU flip rate in full mode and ~350-580x in skew mode
(408 concurrent walks vs 24 CPU threads, plus shared-memory candidate eval).

## 4. Seeded runs

`labs_gpu.exe [--mode full|skew] (--seed-seq <01string> | --seed-file <path>) [--L n]`

Seed is an initial 01 walk string (MSB-first, '1' -> +1); skew mode mirrors
the first c+1 chars with alternating sign onto the tail. Output: `L E F seq01`
with the best walk found. Example (measured):

```
> labs_gpu.exe --seed-seq 101001111...            -> 9 12 17.25 101001111
> labs_gpu.exe --mode skew --seed-file f.txt --L 577 -> 577 33632 74824.25 1100001011110110...
> labs_gpu.exe --seed-file f.txt --L 577             -> 577 106956 56493.25 0111001001100001...
```

## Notes

- `_build_cpu.bat` / `_build_gpu.bat` call vcvars64 and run the exact commands
  above; they exist because PowerShell 5.1 has no `&&`. Safe to delete after
  building; the one-line commands are self-contained.
- Skew mode uses only even lags (k = 2, 4, ...): odd-lag C_k are identically 0
  for valid skew walks and stay 0 under pair flips, so the even-lag delta is
  bit-exact vs the O(L^2) reference (verified by both selftests).
- int32 is sufficient everywhere: E <= L^3 ~ 1.9e8 and |dE| <= 4L^3 ~ 7.7e8
  at L = 577, both well under 2^31.

