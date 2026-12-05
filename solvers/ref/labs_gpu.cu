// labs_gpu.cu - LABS spin-glass tabu engine for RTX 3080 (sm_86), CUDA 11.8
// Energy: E = sum_{k=1}^{L-1} C_k^2, C_k = sum_i s_i s_{i+k}, s_i in {+1,-1}; F = (L^2 - E)/4.
// Modes: full (free vars 0..L-1, single flip) | skew (L=2m-1, free vars 0..c, c=(L-1)/2,
//        flipping var i flips positions i and L-1-i; center i=c alone).
// One block per walk; s_ext/C/tabu/bestWalk in dynamic shared memory; block-parallel
// candidate eval (candidates a = tid, tid+T, ...) with shared-memory argmin reduction.
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <chrono>
#include <string>
#include <vector>
#include <random>
#include <algorithm>
#include <climits>
#include <cuda_runtime.h>

#define CHECK(x) do { cudaError_t e_=(x); if(e_!=cudaSuccess){ \
  fprintf(stderr,"CUDA error %s at %s:%d\n",cudaGetErrorString(e_),__FILE__,__LINE__); exit(1);} } while(0)

#define MODE_FULL 0
#define MODE_SKEW 1
#define TENURE 7
#define IT_CAP 20000

// Exact incremental delta for flipping free variable a.
// mode==MODE_FULL: single flip at position a.
// mode==MODE_SKEW : pair flip (a, L-1-a); a==c is the center (single flip).
// s_ext holds spins at offset L, zero-padded outside [L,2L-1] so the
// branchless A_a(k) = s_ext[L+a-k] + s_ext[L+a+k] is exact for all k in [1,L-1].
// kstep: 1 for full (all lags k=1..L-1), 2 for skew. For a valid skew walk
// (s[c+j] = (-1)^j s[c-j]) the ODD lags have C_k = 0 and skew flips preserve
// that, so only EVEN lags k=2,4,..,L-1 carry energy and change.
__device__ __forceinline__ long long evalDelta(const int8_t* s_ext, const int* C,
                                               int L, int a, int mode, int kstep) {
  const int sa = s_ext[L + a];
  long long dE = 0;
  if (mode == MODE_FULL) {
    for (int k = 1; k < L; ++k) {
      int dC = -2 * sa * (s_ext[L + a - k] + s_ext[L + a + k]);
      dE += 2LL * C[k] * dC + (long long)dC * dC;
    }
  } else {
    const int b = L - 1 - a;
    if (a == b) { // center: single flip
      for (int k = 2; k < L; k += 2) {
        int dC = -2 * sa * (s_ext[L + a - k] + s_ext[L + a + k]);
        dE += 2LL * C[k] * dC + (long long)dC * dC;
      }
    } else {
      const int sb = s_ext[L + b];
      for (int k = 2; k < L; k += 2) {
        int dC = -2 * sa * (s_ext[L + a - k] + s_ext[L + a + k])
               - 2 * sb * (s_ext[L + b - k] + s_ext[L + b + k]);
        if (k == b - a) dC += 4 * sa * sb;
        dE += 2LL * C[k] * dC + (long long)dC * dC;
      }
    }
  }
  return dE;
}

// O(L^2) reference energy of spin array s[0..L-1].
__device__ long long refEnergy(const int8_t* s, int L) {
  long long E = 0;
  for (int k = 1; k < L; ++k) {
    long long C = 0;
    for (int i = 0; i + k < L; ++i) C += (long long)s[i] * s[i + k];
    E += C * C;
  }
  return E;
}

// Warp-level argmin reduction on packed key ((dE)<<20 | a); smaller wins.
// Signed so negative dE sorts below positive; |a| < 2^20.
__device__ __forceinline__ long long warpMin(long long v) {
  for (int off = 16; off > 0; off >>= 1) {
    long long o = __shfl_down_sync(0xffffffffu, v, off);
    if (o < v) v = o;
  }
  return v;
}
// Warp-level sum reduction (64-bit).
__device__ __forceinline__ long long warpSum(long long v) {
  for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
  return v;
}

// Block-level argmin over warpMin results stored in red[32].
__device__ __forceinline__ long long blockMin(long long v, long long* red, int tid, int T) {
  const int lane = tid & 31, wid = tid >> 5;
  v = warpMin(v);
  if (lane == 0) red[wid] = v;
  __syncthreads();
  if (wid == 0) {
    int nw = (T + 31) >> 5;
    long long m = (lane < nw) ? red[lane] : (long long)LLONG_MAX;
    if (lane == 0) red[0] = LLONG_MAX; // reset for next use
    m = warpMin(m);
    if (lane == 0) red[wid] = m;
  }
  __syncthreads();
  return red[0];
}
// Tabu search: one block per walk. Dynamic shared layout:
//   s_ext[3L] int8 (spins at offset L, zero padding), C[L] int32,
//   tabu[nfree] int32, bestWalk[L] int8.
__global__ void tabuSearch(int* d_init, int L, int mode, int iters,
                           long long* gFlips, int* gDone) {
  extern __shared__ unsigned char smem[];
  __shared__ long long red[32];
  __shared__ int sh_upd;
  const int tid = threadIdx.x, T = blockDim.x;
  const int c = (L - 1) >> 1;
  const int nfree = (mode == MODE_FULL) ? L : c + 1;
  const int kstep = (mode == MODE_SKEW) ? 2 : 1;
  int8_t* s_ext = (int8_t*)smem;
  int* C = (int*)(smem + ((3 * L + 3) & ~3));
  int* tabu = C + L;
  int8_t* bestWalk = (int8_t*)(tabu + nfree);

  for (int i = tid; i < 3 * L; i += T) s_ext[i] = 0;
  __syncthreads();
  for (int i = tid; i < L; i += T) {
    int8_t v = (int8_t)d_init[blockIdx.x * L + i];
    s_ext[L + i] = v; bestWalk[i] = v;
  }
  for (int i = tid; i < nfree; i += T) tabu[i] = 0;
  __syncthreads();
  for (int k = tid + 1; k < L; k += T) {
    int Ck = 0;
    for (int i = 0; i + k < L; ++i) Ck += (int)s_ext[L + i] * (int)s_ext[L + i + k];
    C[k] = Ck;
  }
  __syncthreads();
  __shared__ long long sh_gE, sh_bestE;
  if (tid == 0) {
    long long E = 0;
    for (int k = 1; k < L; ++k) E += (long long)C[k] * C[k];
    sh_gE = E; sh_bestE = E; sh_upd = 0;
  }
  __syncthreads();
  long long flips = 0;

  for (int it = 0; it < iters; ++it) {
    // Phase 1: block-parallel candidate eval + shared argmin.
    long long mine = LLONG_MAX;
    for (int j = tid; j < nfree; j += T) {
      long long dE = evalDelta(s_ext, C, L, j, mode, kstep);
      bool ok = ((long long)it >= tabu[j]) || (sh_gE + dE < sh_bestE);
      if (ok) {
        long long key = (dE << 20) | (long long)j;
        if (key < mine) mine = key;
      }
    }
    long long key = blockMin(mine, red, tid, T);
    if (key == LLONG_MAX) {  // defensive: all tabu -> restart from best
      for (int i = tid; i < L; i += T) s_ext[L + i] = bestWalk[i];
      __syncthreads();
      for (int k = tid + 1; k < L; k += T) {
        int Ck = 0;
        for (int i = 0; i + k < L; ++i) Ck += (int)s_ext[L + i] * (int)s_ext[L + i + k];
        C[k] = Ck;
      }
      __syncthreads();
      for (int i = tid; i < nfree; i += T) tabu[i] = 0;
      if (tid == 0) sh_gE = sh_bestE;
      __syncthreads();
      continue;
    }
    const int a = (int)(key & 0xFFFFF);
    const long long dE = key >> 20;
    const int b = L - 1 - a;
    const int sa = s_ext[L + a];
    // Phase 2: parallel C update, then thread0 applies flip.
    for (int j = tid; j < L; ++j += T) {
      const int k = (j + 1) * kstep;
      if (k >= L) break;
      int dC = -2 * sa * (s_ext[L + a - k] + s_ext[L + a + k]);
      if (mode == MODE_SKEW && a != b) {
        const int sb = s_ext[L + b];
        dC += -2 * sb * (s_ext[L + b - k] + s_ext[L + b + k]);
        if (k == b - a) dC += 4 * sa * sb;
      }
      C[k] += dC;
    }
    __syncthreads();
    if (tid == 0) {
      s_ext[L + a] = (int8_t)(-sa);
      if (mode == MODE_SKEW && a != b) s_ext[L + b] = (int8_t)(-s_ext[L + b]);
      sh_gE += dE;
      tabu[a] = it + TENURE;
      sh_upd = (sh_gE < sh_bestE) ? 1 : 0;
      if (sh_upd) sh_bestE = sh_gE;
      flips += (mode == MODE_SKEW && a != b) ? 2 : 1;
    }
    __syncthreads();
    if (sh_upd) { for (int i = tid; i < L; i += T) bestWalk[i] = s_ext[L + i]; }
    __syncthreads();
  }
  if (tid == 0) {
    for (int i = 0; i < L; ++i) d_init[blockIdx.x * L + i] = bestWalk[i];
    atomicAdd((unsigned long long*)gFlips, (unsigned long long)flips);
    atomicAdd(gDone, 1);
  }
}

// Selftest kernel: one block per random walk. Applies `reps` random free-var
// flips; after each flip compares the incrementally tracked E (evalDelta +
// parallel dC update, identical arithmetic to tabuSearch) against a fresh
// O(L^2) refEnergy recomputation. Mismatches counted atomically.
__global__ void selftestKernel(const int8_t* d_walks, int L, int mode, int reps,
                               int* d_mism, long long* d_checked) {
  extern __shared__ unsigned char smem[];
  __shared__ int sh_a;
  const int tid = threadIdx.x, T = blockDim.x;
  const int c = (L - 1) >> 1;
  const int nfree = (mode == MODE_FULL) ? L : c + 1;
  const int kstep = (mode == MODE_SKEW) ? 2 : 1;
  int8_t* s_ext = (int8_t*)smem;
  int* C = (int*)(smem + ((3 * L + 3) & ~3));

  for (int i = tid; i < 3 * L; i += T) s_ext[i] = 0;
  __syncthreads();
  for (int i = tid; i < L; i += T) s_ext[L + i] = d_walks[blockIdx.x * L + i];
  __syncthreads();
  for (int k = tid + 1; k < L; k += T) {
    int Ck = 0;
    for (int i = 0; i + k < L; ++i) Ck += (int)s_ext[L + i] * (int)s_ext[L + i + k];
    C[k] = Ck;
  }
  __syncthreads();
  long long E = 0;
  if (tid == 0) {
    for (int k = 1; k < L; ++k) E += (long long)C[k] * C[k];
  }
  unsigned seed = blockIdx.x * 2654435761u + 12345u;
  for (int r = 0; r < reps; ++r) {
    long long dE = 0;
    if (tid == 0) {
      seed = seed * 1664525u + 1013904223u;
      sh_a = (int)(seed % (unsigned)nfree);
      dE = evalDelta(s_ext, C, L, sh_a, mode, kstep);
    }
    __syncthreads();
    const int a = sh_a;
    const int b = L - 1 - a;
    const int sa = s_ext[L + a];
    for (int j = tid; j < L; j += T) {
      const int k = (j + 1) * kstep;
      if (k >= L) break;
      int dC = -2 * sa * (s_ext[L + a - k] + s_ext[L + a + k]);
      if (mode == MODE_SKEW && a != b) {
        const int sb = s_ext[L + b];
        dC += -2 * sb * (s_ext[L + b - k] + s_ext[L + b + k]);
        if (k == b - a) dC += 4 * sa * sb;
      }
      C[k] += dC;
    }
    __syncthreads();
    if (tid == 0) {
      s_ext[L + a] = (int8_t)(-sa);
      if (mode == MODE_SKEW && a != b) s_ext[L + b] = (int8_t)(-s_ext[L + b]);
      E += dE;
      long long Eref = refEnergy(s_ext + L, L);
      if (E != Eref) atomicAdd(d_mism, 1);
      atomicAdd((unsigned long long*)d_checked, 1ULL);
    }
    __syncthreads();
  }
}

// ------------------------------ host helpers ------------------------------

static long long refEnergyHost(const std::vector<int8_t>& s) {
  const int L = (int)s.size();
  long long E = 0;
  for (int k = 1; k < L; ++k) {
    int Ck = 0;
    for (int i = 0; i + k < L; ++i) Ck += (int)s[i] * (int)s[i + k];
    E += (long long)Ck * Ck;
  }
  return E;
}

// Random walk; skew mode enforces s[c+j] = (-1)^j s[c-j], c=(L-1)/2.
static void makeWalk(int L, int mode, std::vector<int8_t>& w, std::mt19937& rng) {
  w.assign(L, 1);
  std::uniform_int_distribution<int> coin(0, 1);
  if (mode == MODE_FULL) {
    for (int i = 0; i < L; ++i) w[i] = coin(rng) ? 1 : -1;
  } else {
    const int c = (L - 1) >> 1;
    for (int i = 0; i <= c; ++i) w[i] = coin(rng) ? 1 : -1;
    for (int j = 1; j <= c; ++j) w[c + j] = ((j & 1) ? (int8_t)-w[c - j] : w[c - j]);
  }
}

static size_t smemFor(int L, int mode) {
  const int c = (L - 1) >> 1;
  const int nfree = (mode == MODE_FULL) ? L : c + 1;
  const size_t off = ((size_t)(3 * L) + 3) & ~(size_t)3;
  return off + (size_t)4 * L + (size_t)4 * nfree + (size_t)L + 64;
}

static bool parseMode(const char* s, int& mode) {
  if (!strcmp(s, "full")) { mode = MODE_FULL; return true; }
  if (!strcmp(s, "skew")) { mode = MODE_SKEW; return true; }
  return false;
}

static void usage() {
  fprintf(stderr,
    "usage: labs_gpu.exe [--mode full|skew] (--selftest | --bench <L> <sec> |\n"
    "        (--seed-seq <01string> | --seed-file <path>) [--L <n>])\n");
}

// 01 string -> spins. '1' -> +1, '0' -> -1, MSB-first. Skew mirrors the first
// c+1 chars onto the tail: s[c+j] = (-1)^j s[c-j].
static bool buildWalkFromSeq(const std::string& seq, int L, int mode,
                             std::vector<int8_t>& w) {
  const int c = (L - 1) >> 1;
  if (L < 1 || (size_t)L > seq.size()) return false;
  if (mode == MODE_SKEW && (L < 3 || (L & 1) == 0)) return false;
  w.assign(L, 1);
  for (int i = 0; i < L; ++i) {
    if (seq[i] != '0' && seq[i] != '1') return false;
    w[i] = (seq[i] == '1') ? 1 : -1;
  }
  if (mode == MODE_SKEW) {
    for (int j = 1; j <= c; ++j)
      w[c + j] = ((j & 1) ? (int8_t)-w[c - j] : w[c - j]);
  }
  return true;
}

static int runSelftest() {
  const int cfgs[4][2] = {{451, MODE_FULL}, {451, MODE_SKEW},
                          {577, MODE_FULL}, {577, MODE_SKEW}};
  const int WLK = 100, REPS = 300, T = 256;
  long long totMism = 0, totChecked = 0;
  for (int ci = 0; ci < 4; ++ci) {
    const int L = cfgs[ci][0], mode = cfgs[ci][1];
    std::vector<int8_t> w(L);
    std::vector<int8_t> d8((size_t)WLK * L);
    std::mt19937 rng(0x5EED1234u);
    for (int i = 0; i < WLK; ++i) {
      makeWalk(L, mode, w, rng);
      for (int j = 0; j < L; ++j) d8[i * L + j] = w[j];
    }
    int8_t* d_w = nullptr; CHECK(cudaMalloc(&d_w, (size_t)WLK * L));
    CHECK(cudaMemcpy(d_w, d8.data(), (size_t)WLK * L, cudaMemcpyHostToDevice));
    int* d_mism = nullptr; CHECK(cudaMalloc(&d_mism, sizeof(int)));
    long long* d_chk = nullptr; CHECK(cudaMalloc(&d_chk, sizeof(long long)));
    CHECK(cudaMemset(d_mism, 0, sizeof(int)));
    CHECK(cudaMemset(d_chk, 0, sizeof(long long)));
    selftestKernel<<<WLK, T, smemFor(L, mode)>>>(d_w, L, mode, REPS, d_mism, d_chk);
    CHECK(cudaGetLastError());
    CHECK(cudaDeviceSynchronize());
    CHECK(cudaMemcpy(&totMism, d_mism, sizeof(int), cudaMemcpyDeviceToHost));
    CHECK(cudaMemcpy(&totChecked, d_chk, sizeof(long long), cudaMemcpyDeviceToHost));
    printf("selftest L=%d mode=%s walks=%d flips=%lld mismatches=%lld %s\n",
           L, mode == MODE_FULL ? "full" : "skew", WLK, totChecked, totMism,
           totMism == 0 ? "OK" : "FAIL");
    CHECK(cudaFree(d_w)); CHECK(cudaFree(d_mism)); CHECK(cudaFree(d_chk));
    if (totMism != 0) { printf("GPU SELFTEST FAIL\n"); return 1; }
  }
  printf("GPU SELFTEST PASS (0 mismatches)\n");
  return 0;
}

static int runSeed(int L, int mode, const std::string& seq) {
  const int T = 256;
  if (mode == MODE_SKEW && (L < 3 || (L & 1) == 0)) {
    fprintf(stderr, "skew mode requires odd L >= 3\n"); return 2;
  }
  std::vector<int8_t> w;
  if (!buildWalkFromSeq(seq, L, mode, w)) {
    fprintf(stderr, "bad seed (needs %d 0/1 chars%s)\n", L,
            mode == MODE_SKEW ? ", odd L>=3" : "");
    return 2;
  }
  std::vector<int> d(L);
  for (int i = 0; i < L; ++i) d[i] = w[i];
  int* d_init = nullptr; CHECK(cudaMalloc(&d_init, (size_t)L * sizeof(int)));
  CHECK(cudaMemcpy(d_init, d.data(), (size_t)L * sizeof(int), cudaMemcpyHostToDevice));
  long long* gFlips = nullptr; int* gDone = nullptr;
  CHECK(cudaMalloc(&gFlips, sizeof(long long)));
  CHECK(cudaMalloc(&gDone, sizeof(int)));
  CHECK(cudaMemset(gFlips, 0, sizeof(long long)));
  CHECK(cudaMemset(gDone, 0, sizeof(int)));
  tabuSearch<<<1, T, smemFor(L, mode)>>>(d_init, L, mode, IT_CAP, gFlips, gDone);
  CHECK(cudaGetLastError());
  CHECK(cudaDeviceSynchronize());
  CHECK(cudaMemcpy(d.data(), d_init, (size_t)L * sizeof(int), cudaMemcpyDeviceToHost));
  CHECK(cudaFree(d_init)); CHECK(cudaFree(gFlips)); CHECK(cudaFree(gDone));
  std::vector<int8_t> best(L);
  for (int i = 0; i < L; ++i) best[i] = (int8_t)d[i];
  const long long E = refEnergyHost(best);
  const double F = ((double)L * L - (double)E) / 4.0;
  std::string out(L, '0');
  for (int i = 0; i < L; ++i) out[i] = (best[i] == 1) ? '1' : '0';
  printf("%d %lld %.2f %s\n", L, E, F, out.c_str());
  return 0;
}

static int runBench(int L, int mode, double seconds) {
  const int T = 256, ITERS = 2000;
  cudaDeviceProp prop; CHECK(cudaGetDeviceProperties(&prop, 0));
  int nb = 0;
  CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nb, tabuSearch, T, smemFor(L, mode)));
  int blocks = nb * prop.multiProcessorCount;
  if (blocks < 1) blocks = 1;
  if (blocks > 1024) blocks = 1024;

  std::vector<int8_t> w(L);
  std::mt19937 rng(0xC0FFEEu);
  std::vector<int> d((size_t)blocks * L);
  for (int b = 0; b < blocks; ++b) {
    makeWalk(L, mode, w, rng);
    for (int j = 0; j < L; ++j) d[b * L + j] = w[j];
  }
  int* d_init = nullptr; long long* gFlips = nullptr; int* gDone = nullptr;
  CHECK(cudaMalloc(&d_init, (size_t)blocks * L * sizeof(int)));
  CHECK(cudaMalloc(&gFlips, sizeof(long long)));
  CHECK(cudaMalloc(&gDone, sizeof(int)));
  CHECK(cudaMemcpy(d_init, d.data(), (size_t)blocks * L * sizeof(int), cudaMemcpyHostToDevice));

  long long totFlips = 0, totWalks = 0;
  int launches = 0;
  const auto t0 = std::chrono::steady_clock::now();
  double el = 0;
  do {
    CHECK(cudaMemset(gFlips, 0, sizeof(long long)));
    CHECK(cudaMemset(gDone, 0, sizeof(int)));
    tabuSearch<<<blocks, T, smemFor(L, mode)>>>(d_init, L, mode, ITERS, gFlips, gDone);
    CHECK(cudaGetLastError());
    CHECK(cudaDeviceSynchronize());
    long long f = 0, dn = 0;
    CHECK(cudaMemcpy(&f, gFlips, sizeof(long long), cudaMemcpyDeviceToHost));
    CHECK(cudaMemcpy(&dn, gDone, sizeof(int), cudaMemcpyDeviceToHost));
    totFlips += f; totWalks += dn; ++launches;
    el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  } while (el < seconds);

  printf("L=%d mode=%s blocks=%d launches=%d time=%.2fs flips=%lld Mflips/sec=%.3f walks/sec=%.1f\n",
         L, mode == MODE_FULL ? "full" : "skew", blocks, launches, el,
         totFlips, totFlips / 1e6 / el, totWalks / el);
  CHECK(cudaFree(d_init)); CHECK(cudaFree(gFlips)); CHECK(cudaFree(gDone));
  return 0;
}

int main(int argc, char** argv) {
  int mode = MODE_FULL;
  bool selftest = false, bench = false;
  int bL = 0; double bsec = 0;
  std::string seq; bool haveSeq = false;
  int Lopt = -1;
  for (int i = 1; i < argc; ++i) {
    if (!strcmp(argv[i], "--mode") && i + 1 < argc) {
      if (!parseMode(argv[++i], mode)) { fprintf(stderr, "bad mode\n"); usage(); return 2; }
    } else if (!strcmp(argv[i], "--selftest")) {
      selftest = true;
    } else if (!strcmp(argv[i], "--bench") && i + 2 < argc) {
      bench = true; bL = atoi(argv[i + 1]); bsec = atof(argv[i + 2]); i += 2;
    } else if (!strcmp(argv[i], "--seed-seq") && i + 1 < argc) {
      seq = argv[++i]; haveSeq = true;
    } else if (!strcmp(argv[i], "--seed-file") && i + 1 < argc) {
      FILE* f = fopen(argv[++i], "rb");
      if (!f) { fprintf(stderr, "cannot open %s\n", argv[i]); return 2; }
      seq.clear(); int ch;
      while ((ch = fgetc(f)) != EOF) if (ch == '0' || ch == '1') seq.push_back((char)ch);
      fclose(f); haveSeq = true;
    } else if (!strcmp(argv[i], "--L") && i + 1 < argc) {
      Lopt = atoi(argv[++i]);
    } else {
      fprintf(stderr, "unknown arg: %s\n", argv[i]); usage(); return 2;
    }
  }
  if (selftest) return runSelftest();
  if (bench) {
    if (bL < 3 || bsec <= 0) { usage(); return 2; }
    if (smemFor(bL, mode) > 48u * 1024u) { fprintf(stderr, "L too large for shared memory\n"); return 2; }
    return runBench(bL, mode, bsec);
  }
  if (haveSeq) {
    int L = (Lopt > 0) ? Lopt : (int)seq.size();
    if (L < 1) { usage(); return 2; }
    if (smemFor(L, mode) > 48u * 1024u) { fprintf(stderr, "L too large for shared memory\n"); return 2; }
    return runSeed(L, mode, seq);
  }
  usage();
  return 2;
}

