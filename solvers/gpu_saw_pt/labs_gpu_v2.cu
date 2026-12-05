#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <limits>
#include <map>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

using i64 = long long;
using u64 = unsigned long long;
using Spin = int8_t;

constexpr i64 emptyEnergy = 0x7fffffffffffffffLL;
constexpr int filterWords = 256;
constexpr int maxLength = 4096;
constexpr unsigned warpMask = 0xffffffffu;
enum Algorithm { Rtabu, Saw, Pt };

struct Config {
    int length = 0, frozen = 0, active = 0, free = 0;
    int stall = 1500, minTenure = 0, maxTenure = 0, steps = 128, archive = 0;
    int kick = 0;
};

struct Walker {
    i64 energy, best, tick, improved;
    u64 hash, spinsFlipped, moves, swaps, kicks, checks, errors;
    uint32_t rng;
    int worst;
};

struct ArchiveEntry { i64 energy; u64 hash; };

struct Buffers {
    Spin* current;
    Spin* best;
    i64* tabu;
    uint32_t* visited;
    Walker* walkers;
    const u64* keys;
    const Spin* initial;
    const int* slots;
    const double* beta;
    ArchiveEntry* entries;
    Spin* sequences;
};

struct Change { int a, b, sa, sb; };
struct Move { Change first, second; };

__host__ __device__ static u64 mix(u64 x) {
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

__device__ __forceinline__ uint32_t random32(uint32_t& rng) {
    rng ^= rng << 13;
    rng ^= rng >> 17;
    rng ^= rng << 5;
    return rng;
}

__device__ __forceinline__ bool metropolis(double exponent, uint32_t& rng) {
    return exponent >= 0.0 || log((random32(rng) + 0.5) * 0x1p-32) < exponent;
}

template<bool Skew>
__device__ __forceinline__ Change change(const Spin* s, int length, int a) {
    const int b = length - 1 - a;
    if (Skew && a != b) return {a, b, s[a], s[b]};
    return {a, a, s[a], 0};
}

__device__ __forceinline__ int singleDelta(const Spin* s, int k, Change c) {
    return -2 * c.sa * (s[c.a - k] + s[c.a + k]);
}

template<bool Skew>
__device__ __forceinline__ int correlationDelta(const Spin* s, int k, Change c) {
    int delta = singleDelta(s, k, c);
    if (Skew) {
        delta -= 2 * c.sb * (s[c.b - k] + s[c.b + k]);
        if (k == c.b - c.a) delta += 4 * c.sa * c.sb;
    }
    return delta;
}

template<bool Skew>
__device__ __forceinline__ int swapDelta(const Spin* s, int k, Move move) {
    const Change a = move.first, b = move.second;
    // Each bond joining the two flips was counted twice. It is unchanged.
    int correction = (k == b.a - a.a) * a.sa * b.sa;
    if (Skew) {
        correction += (k == abs(b.b - a.a)) * a.sa * b.sb;
        correction += (k == abs(b.a - a.b)) * a.sb * b.sa;
        correction += (k == abs(b.b - a.b)) * a.sb * b.sb;
    }
    return correlationDelta<Skew>(s, k, a) + correlationDelta<Skew>(s, k, b)
         + 4 * correction;
}

__device__ __forceinline__ int energyDelta(int correlation, int delta) {
    return delta * (2 * correlation + delta);
}

__device__ __forceinline__ void flip(Spin* spins, Change c) {
    spins[c.a] = static_cast<Spin>(-c.sa);
    if (c.a != c.b) spins[c.b] = static_cast<Spin>(-c.sb);
}

__device__ __forceinline__ i64 warpMin(i64 value) {
    for (int offset = 16; offset; offset >>= 1) {
        const i64 other = __shfl_down_sync(warpMask, value, offset);
        if (other < value) value = other;
    }
    return value;
}

__device__ __forceinline__ i64 warpSum(i64 value) {
    for (int offset = 16; offset; offset >>= 1) value += __shfl_down_sync(warpMask, value, offset);
    return value;
}

__device__ __forceinline__ int filterBit(u64 hash, int shift) {
    return static_cast<int>((hash >> shift) & (filterWords * 32 - 1));
}

__device__ __forceinline__ bool found(const uint32_t* filter, u64 hash) {
    const int a = filterBit(hash, 0), b = filterBit(hash, 32);
    return (filter[a >> 5] & (1u << (a & 31))) && (filter[b >> 5] & (1u << (b & 31)));
}

__device__ __forceinline__ void mark(uint32_t* filter, u64 hash) {
    const int a = filterBit(hash, 0), b = filterBit(hash, 32);
    filter[a >> 5] |= 1u << (a & 31);
    filter[b >> 5] |= 1u << (b & 31);
}

template<bool Skew>
__device__ void rebuild(const Spin* s, int* correlations, int length, Walker& walk, i64* reduction) {
    i64 sum = 0;
    constexpr int stride = Skew ? 2 : 1;
    for (int k = (threadIdx.x + 1) * stride; k < length; k += blockDim.x * stride) {
        int correlation = 0;
        for (int i = 0; i + k < length; ++i) correlation += s[i] * s[i + k];
        correlations[k] = correlation;
        sum += static_cast<i64>(correlation) * correlation;
    }
    sum = warpSum(sum);
    if ((threadIdx.x & 31) == 0) reduction[threadIdx.x >> 5] = sum;
    __syncthreads();
    if (threadIdx.x == 0) {
        walk.energy = 0;
        for (int w = 0; w < blockDim.x / 32; ++w) walk.energy += reduction[w];
    }
    __syncthreads();
}

__device__ void record(Buffers buffers, Config cfg, int id, const Spin* s, Walker& walk) {
    if (!cfg.archive) return;
    auto entries = buffers.entries + static_cast<size_t>(id) * cfg.archive;
    auto sequences = buffers.sequences + static_cast<size_t>(id) * cfg.archive * cfg.length;
    if (walk.energy >= entries[walk.worst].energy) return;
    for (int i = 0; i < cfg.archive; ++i) {
        if (entries[i].energy != walk.energy || entries[i].hash != walk.hash) continue;
        const Spin* saved = sequences + static_cast<size_t>(i) * cfg.length;
        int j = 0;
        while (j < cfg.length && saved[j] == s[j]) ++j;
        if (j == cfg.length) return;
    }
    Spin* target = sequences + static_cast<size_t>(walk.worst) * cfg.length;
    for (int i = 0; i < cfg.length; ++i) target[i] = s[i];
    entries[walk.worst] = {walk.energy, walk.hash};
    for (int i = 0; i < cfg.archive; ++i) {
        if (entries[i].energy > entries[walk.worst].energy) walk.worst = i;
    }
}

template<bool Skew>
__device__ void kick(Spin* s, Config cfg, const u64* keys, Walker& walk) {
    int used[24];
    const int strength = cfg.kick < cfg.active ? cfg.kick : cfg.active;
    for (int i = 0; i < strength; ++i) {
        int a = cfg.frozen + random32(walk.rng) % cfg.active;
        for (int j = 0; j < i;) {
            if (a == used[j]) {
                if (++a == cfg.free) a = cfg.frozen;
                j = 0;
            } else {
                ++j;
            }
        }
        used[i] = a;
        const Change c = change<Skew>(s, cfg.length, a);
        flip(s, c);
        walk.hash ^= keys[a];
        walk.spinsFlipped += 1 + (c.a != c.b);
    }
    // Find one unequal adjacent pair, if there is one in the mutable suffix.
    if (cfg.active > 1) {
        const int start = random32(walk.rng) % (cfg.active - 1);
        for (int i = 0; i < cfg.active - 1; ++i) {
            const int a = cfg.frozen + (start + i) % (cfg.active - 1);
            if (s[a] == s[a + 1]) continue;
            const Change first = change<Skew>(s, cfg.length, a);
            const Change second = change<Skew>(s, cfg.length, a + 1);
            flip(s, first);
            flip(s, second);
            walk.hash ^= keys[a] ^ keys[a + 1];
            walk.spinsFlipped += 2 + (first.a != first.b) + (second.a != second.b);
            ++walk.swaps;
            break;
        }
    }
    ++walk.kicks;
    walk.improved = walk.tick;
}

template<bool Skew>
__device__ void verifyState(const Spin* s, const int* correlations, Config cfg,
                            const Spin* initial, const u64* keys, Walker& walk, i64* reduction) {
    i64 sum = 0;
    bool wrong = false;
    for (int k = threadIdx.x + 1; k < cfg.length; k += blockDim.x) {
        int correlation = 0;
        for (int i = 0; i + k < cfg.length; ++i) correlation += s[i] * s[i + k];
        wrong |= (Skew && (k & 1)) ? correlation != 0 : correlation != correlations[k];
        sum += static_cast<i64>(correlation) * correlation;
    }
    for (int i = threadIdx.x; i < cfg.frozen; i += blockDim.x) {
        wrong |= s[i] != initial[i];
        if (Skew) wrong |= s[cfg.length - 1 - i] != initial[cfg.length - 1 - i];
    }
    const bool warpWrong = __any_sync(warpMask, wrong);
    sum = warpSum(sum);
    if ((threadIdx.x & 31) == 0) reduction[threadIdx.x >> 5] = warpWrong ? -1 : sum;
    __syncthreads();
    if (threadIdx.x == 0) {
        u64 hash = 0;
        for (int i = 0; i < cfg.free; ++i) if (s[i] > 0) hash ^= keys[i];
        for (int w = 0; w < blockDim.x / 32; ++w) wrong |= reduction[w] < 0;
        sum = 0;
        for (int w = 0; w < blockDim.x / 32; ++w) sum += reduction[w];
        ++walk.checks;
        walk.errors += wrong || sum != walk.energy || hash != walk.hash;
    }
    __syncthreads();
}

template<bool Skew, Algorithm Algo, bool Verify>
__global__ void search(Buffers buffers, Config cfg, int offset) {
    extern __shared__ i64 memory[];
    __shared__ Walker walk;
    __shared__ i64 reduction[8];
    __shared__ int selected, partner, delta;
    __shared__ bool restart, improved, accepted;
    const int slot = offset + blockIdx.x;
    const int id = Algo == Pt ? buffers.slots[slot] : slot;
    const size_t position = static_cast<size_t>(id) * cfg.length;
    const int tid = threadIdx.x, threads = blockDim.x;
    i64* tabu = memory;
    int* correlations = reinterpret_cast<int*>(tabu + (Algo == Rtabu ? cfg.free : 0));
    auto filter = reinterpret_cast<uint32_t*>(correlations + cfg.length);
    auto padded = reinterpret_cast<Spin*>(filter + (Algo == Saw ? filterWords : 0));
    Spin* s = padded + cfg.length;
    Spin* best = padded + 3 * cfg.length;
    constexpr int stride = Skew ? 2 : 1;
    if (tid == 0) walk = buffers.walkers[id];
    for (int i = tid; i < cfg.length; i += threads) {
        padded[i] = padded[2 * cfg.length + i] = 0;
        s[i] = buffers.current[position + i];
        best[i] = buffers.best[position + i];
    }
    if (Algo == Rtabu) {
        for (int i = tid; i < cfg.free; i += threads) tabu[i] = buffers.tabu[static_cast<size_t>(id) * cfg.free + i];
    }
    if (Algo == Saw) {
        for (int i = tid; i < filterWords; i += threads) filter[i] = buffers.visited[static_cast<size_t>(id) * filterWords + i];
    }
    __syncthreads();
    rebuild<Skew>(s, correlations, cfg.length, walk, reduction);
    if (Verify && Algo == Saw) {
        if (tid == 0 && walk.moves) walk.errors += !found(filter, walk.hash);
        __syncthreads();
    }

    for (int step = 0; step <= cfg.steps; ++step) {
        if (tid == 0) {
            improved = walk.energy < walk.best;
            if (improved) {
                walk.best = walk.energy;
                walk.improved = walk.tick;
            }
            if (Algo == Saw) mark(filter, walk.hash);
            record(buffers, cfg, id, s, walk);
        }
        __syncthreads();
        if (improved) {
            for (int i = tid; i < cfg.length; i += threads) best[i] = s[i];
        }
        if (Verify) verifyState<Skew>(s, correlations, cfg, buffers.initial + position,
                                      buffers.keys, walk, reduction);
        __syncthreads();
        if (step == cfg.steps || cfg.active == 0) break;

        if (Algo == Pt) {
            if (tid == 0) {
                selected = cfg.frozen + random32(walk.rng) % cfg.active;
                partner = -1;
                if (cfg.active > 1 && random32(walk.rng) % 4 == 0) {
                    selected = cfg.frozen + random32(walk.rng) % (cfg.active - 1);
                    partner = selected + 1;
                    if (s[selected] == s[partner]) selected = -1;
                }
            }
            __syncthreads();
            if (selected < 0) continue;
        } else {
            const bool stalled = walk.tick - walk.improved >= cfg.stall;
            i64 key = emptyEnergy;
            if (!stalled) {
                for (int a = cfg.frozen + tid; a < cfg.free; a += threads) {
                    if (Algo == Saw && found(filter, walk.hash ^ buffers.keys[a])) continue;
                    const Change c = change<Skew>(s, cfg.length, a);
                    int d = 0;
                    for (int k = stride; k < cfg.length; k += stride) {
                        d += energyDelta(correlations[k], correlationDelta<Skew>(s, k, c));
                    }
                    if (Algo == Rtabu && walk.tick < tabu[a] && walk.energy + d >= walk.best) continue;
                    // Multiplication preserves signed ordering without shifting a negative value.
                    const i64 candidate = static_cast<i64>(d) * maxLength + a;
                    if (candidate < key) key = candidate;
                }
            }
            key = warpMin(key);
            if ((tid & 31) == 0) reduction[tid >> 5] = key;
            __syncthreads();
            if (tid == 0) {
                for (int w = 1; w < threads / 32; ++w) {
                    if (reduction[w] < key) key = reduction[w];
                }
                restart = key == emptyEnergy;
                if (!restart) {
                    selected = static_cast<int>(key & (maxLength - 1));
                    delta = static_cast<int>((key - selected) / maxLength);
                }
                partner = -1;
            }
            __syncthreads();
            if (restart) {
                for (int i = tid; i < cfg.length; i += threads) s[i] = best[i];
                if (Algo == Rtabu) for (int i = tid; i < cfg.free; i += threads) tabu[i] = 0;
                if (Algo == Saw) for (int i = tid; i < filterWords; i += threads) filter[i] = 0;
                __syncthreads();
                if (tid == 0) {
                    walk.hash = 0;
                    for (int i = 0; i < cfg.free; ++i) if (s[i] > 0) walk.hash ^= buffers.keys[i];
                    ++walk.tick;
                    kick<Skew>(s, cfg, buffers.keys, walk);
                }
                __syncthreads();
                rebuild<Skew>(s, correlations, cfg.length, walk, reduction);
                continue;
            }
        }

        const Change first = change<Skew>(s, cfg.length, selected);
        const Change second = partner < 0 ? Change{} : change<Skew>(s, cfg.length, partner);
        const Move move{first, second};
        const int firstLag = (tid + 1) * stride;
        if (Algo == Pt) {
            int partial = 0;
            for (int k = firstLag; k < cfg.length; k += threads * stride) {
                const int d = partner < 0 ? correlationDelta<Skew>(s, k, first) : swapDelta<Skew>(s, k, move);
                partial += energyDelta(correlations[k], d);
            }
            partial = __reduce_add_sync(warpMask, partial);
            if ((tid & 31) == 0) reduction[tid >> 5] = partial;
            __syncthreads();
            if (tid == 0) {
                delta = 0;
                for (int w = 0; w < threads / 32; ++w) delta += static_cast<int>(reduction[w]);
                accepted = metropolis(-buffers.beta[slot] * delta, walk.rng);
            }
            __syncthreads();
            if (!accepted) continue;
        }
        for (int k = firstLag; k < cfg.length; k += threads * stride) {
            correlations[k] += (Algo == Pt && partner >= 0) ? swapDelta<Skew>(s, k, move)
                                                           : correlationDelta<Skew>(s, k, first);
        }
        __syncthreads();
        if (tid == 0) {
            if (Verify && Algo == Saw) walk.errors += found(filter, walk.hash ^ buffers.keys[selected]);
            flip(s, first);
            walk.hash ^= buffers.keys[selected];
            walk.energy += delta;
            walk.spinsFlipped += 1 + (first.a != first.b);
            ++walk.moves;
            ++walk.tick;
            if (Algo == Pt && partner >= 0) {
                flip(s, second);
                walk.hash ^= buffers.keys[partner];
                walk.spinsFlipped += 1 + (second.a != second.b);
                ++walk.swaps;
            }
            if (Algo == Rtabu) {
                const int range = cfg.maxTenure - cfg.minTenure + 1;
                tabu[selected] = walk.tick + cfg.minTenure + random32(walk.rng) % range;
            }
        }
        __syncthreads();
    }

    for (int i = tid; i < cfg.length; i += threads) {
        buffers.current[position + i] = s[i];
        buffers.best[position + i] = best[i];
    }
    if (Algo == Rtabu) {
        for (int i = tid; i < cfg.free; i += threads) buffers.tabu[static_cast<size_t>(id) * cfg.free + i] = tabu[i];
    }
    if (Algo == Saw) {
        for (int i = tid; i < filterWords; i += threads) buffers.visited[static_cast<size_t>(id) * filterWords + i] = filter[i];
    }
    if (tid == 0) buffers.walkers[id] = walk;
}

__global__ void exchange(int* slots, const Walker* walkers, const double* beta,
                         int offset, int replicas, int ladders, int parity, u64 round,
                         u64 seed, u64* accepted) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int pairs = replicas / 2;
    if (i >= ladders * pairs) return;
    const int pair = 2 * (i % pairs) + parity;
    if (pair + 1 >= replicas) return;
    const int a = offset + (i / pairs) * replicas + pair;
    const int b = a + 1;
    const int x = slots[a], y = slots[b];
    const double exponent = (beta[a] - beta[b]) * static_cast<double>(walkers[x].energy - walkers[y].energy);
    uint32_t rng = static_cast<uint32_t>(mix(seed + round * 0x9e3779b97f4a7c15ULL + a)) | 1u;
    if (metropolis(exponent, rng)) {
        slots[a] = y;
        slots[b] = x;
        atomicAdd(accepted, 1ULL);
    }
}

using Clock = std::chrono::steady_clock;

static void check(cudaError_t code) {
    if (code != cudaSuccess) throw std::runtime_error(cudaGetErrorString(code));
}

template<class T>
struct DeviceArray {
    T* data = nullptr;
    ~DeviceArray() { if (data) cudaFree(data); }
    DeviceArray() = default;
    DeviceArray(const DeviceArray&) = delete;
    DeviceArray& operator=(const DeviceArray&) = delete;

    void allocate(size_t size) {
        if (size) check(cudaMalloc(&data, size * sizeof(T)));
    }
    void clear(size_t size) {
        if (size) check(cudaMemset(data, 0, size * sizeof(T)));
    }
    void upload(const std::vector<T>& host) {
        allocate(host.size());
        if (!host.empty()) check(cudaMemcpy(data, host.data(), host.size() * sizeof(T), cudaMemcpyHostToDevice));
    }
    std::vector<T> download(size_t size) const {
        std::vector<T> host(size);
        if (size) check(cudaMemcpy(host.data(), data, size * sizeof(T), cudaMemcpyDeviceToHost));
        return host;
    }
};

struct Options {
    Config cfg;
    Algorithm algo = Rtabu;
    bool skew = false, selftest = false, bench = false;
    int blocks = 408, threads = 256, replicas = 12, topk = 1;
    int minTenure = -1, maxTenure = -1;
    double seconds = 10.0, tMin = 1.0, tMax = 1000.0;
    u64 seed = 0x5eed1234ULL;
    std::string seedFile, seedSeq;
};

static const char* algoName(Algorithm algo) {
    constexpr const char* names[] = {"rtabu", "saw", "pt"};
    return names[algo];
}

static void usage() {
    puts("labs_gpu_v2.exe --selftest\n"
         "labs_gpu_v2.exe --bench L SECONDS [options]\n"
         "labs_gpu_v2.exe [--L L] [--seed-file PATH | --seed-seq BITS] [options]\n"
         "  --algo rtabu|saw|pt    --mode full|skew    --freeze-prefix K\n"
         "  --blocks N            --threads 64|128|256    --topk K    --rng-seed N\n"
         "  --seconds S           --batch-steps N        --stall N   --kick N\n"
         "  --min-t N             --max-t N              --replicas N\n"
         "  --temp-min T          --temp-max T");
}

static int number(const std::string& value, int lower, int upper) {
    size_t end = 0;
    const auto result = std::stoll(value, &end);
    if (end != value.size() || result < lower || result > upper) throw std::runtime_error("invalid integer: " + value);
    return static_cast<int>(result);
}

static double positive(const std::string& value) {
    size_t end = 0;
    const double result = std::stod(value, &end);
    if (end != value.size() || !std::isfinite(result) || result <= 0) throw std::runtime_error("invalid positive number: " + value);
    return result;
}

static Options parse(int argc, char** argv) {
    Options opt;
    bool customSteps = false;
    for (int i = 1; i < argc; ++i) {
        const std::string flag = argv[i];
        const auto value = [&]() -> std::string {
            if (++i == argc) throw std::runtime_error("missing value for " + flag);
            return argv[i];
        };
        if (flag == "--selftest") opt.selftest = true;
        else if (flag == "--bench") {
            opt.bench = true;
            opt.cfg.length = number(value(), 1, maxLength);
            opt.seconds = positive(value());
        } else if (flag == "--algo") {
            const std::string algo = value();
            if (algo == "rtabu") opt.algo = Rtabu;
            else if (algo == "saw") opt.algo = Saw;
            else if (algo == "pt") opt.algo = Pt;
            else throw std::runtime_error("invalid algorithm: " + algo);
        } else if (flag == "--mode") {
            const std::string mode = value();
            if (mode != "full" && mode != "skew") throw std::runtime_error("invalid mode: " + mode);
            opt.skew = mode == "skew";
        } else if (flag == "--seed-file") opt.seedFile = value();
        else if (flag == "--seed-seq") opt.seedSeq = value();
        else if (flag == "--L") opt.cfg.length = number(value(), 1, maxLength);
        else if (flag == "--seconds") opt.seconds = positive(value());
        else if (flag == "--blocks") opt.blocks = number(value(), 1, 65536);
        else if (flag == "--threads") opt.threads = number(value(), 64, 256);
        else if (flag == "--freeze-prefix") opt.cfg.frozen = number(value(), 0, maxLength);
        else if (flag == "--stall") opt.cfg.stall = number(value(), 1, 1000000000);
        else if (flag == "--kick") opt.cfg.kick = number(value(), 1, 24);
        else if (flag == "--min-t") opt.minTenure = number(value(), 1, 1000000000);
        else if (flag == "--max-t") opt.maxTenure = number(value(), 1, 1000000000);
        else if (flag == "--replicas") opt.replicas = number(value(), 2, 65536);
        else if (flag == "--temp-min") opt.tMin = positive(value());
        else if (flag == "--temp-max") opt.tMax = positive(value());
        else if (flag == "--topk") opt.topk = number(value(), 1, 65536);
        else if (flag == "--batch-steps") {
            opt.cfg.steps = number(value(), 1, 16384);
            customSteps = true;
        } else if (flag == "--rng-seed") {
            std::string seed = value();
            size_t end = 0;
            opt.seed = std::stoull(seed, &end);
            if (end != seed.size() || seed.find('-') != std::string::npos) throw std::runtime_error("invalid RNG seed");
        } else throw std::runtime_error("unknown option: " + flag);
    }
    if (!customSteps && opt.algo == Pt) opt.cfg.steps = 32;
    if (opt.selftest && argc != 2) throw std::runtime_error("--selftest runs all configurations without other options");
    if (!opt.seedFile.empty() && !opt.seedSeq.empty()) throw std::runtime_error("supply one seed input");
    return opt;
}

static void configure(Options& opt) {
    Config& cfg = opt.cfg;
    if (!cfg.length) throw std::runtime_error("provide --L or a seed sequence");
    if (opt.skew && cfg.length % 2 == 0) throw std::runtime_error("skew mode requires an odd length");
    cfg.free = opt.skew ? (cfg.length + 1) / 2 : cfg.length;
    if (cfg.frozen > cfg.free) throw std::runtime_error("--freeze-prefix exceeds the number of free variables");
    cfg.active = cfg.free - cfg.frozen;
    cfg.archive = opt.topk > 1 ? opt.topk : 0;
    if (opt.threads != 64 && opt.threads != 128 && opt.threads != 256) throw std::runtime_error("--threads must be 64, 128 or 256");
    cfg.minTenure = opt.minTenure > 0 ? opt.minTenure : std::max(1, cfg.free / 12);
    cfg.maxTenure = opt.maxTenure > 0 ? opt.maxTenure : std::max(cfg.minTenure, cfg.free / 5);
    if (cfg.minTenure > cfg.maxTenure) throw std::runtime_error("--min-t exceeds --max-t");
    if (!cfg.kick) cfg.kick = 6;
    if (opt.algo == Pt && opt.blocks % opt.replicas != 0) throw std::runtime_error("PT requires --blocks divisible by --replicas");
    if (opt.algo == Pt && (opt.tMax < opt.tMin || !std::isfinite(1.0 / opt.tMin))) throw std::runtime_error("invalid PT temperature range");
}

static std::vector<std::string> loadSeeds(Options& opt) {
    std::vector<std::string> seeds;
    if (!opt.seedSeq.empty()) seeds.push_back(opt.seedSeq);
    if (!opt.seedFile.empty()) {
        std::ifstream file(opt.seedFile);
        if (!file) throw std::runtime_error("could not open seed file: " + opt.seedFile);
        std::string line;
        while (std::getline(file, line)) {
            const auto first = line.find_first_not_of(" \t\r");
            if (first == std::string::npos) continue;
            const auto last = line.find_last_not_of(" \t\r");
            seeds.push_back(line.substr(first, last - first + 1));
        }
        if (file.bad()) throw std::runtime_error("could not read seed file: " + opt.seedFile);
        if (seeds.empty()) throw std::runtime_error("the seed file is empty");
    }
    if (!seeds.empty() && !opt.cfg.length) {
        if (seeds.front().size() > maxLength) throw std::runtime_error("seed length exceeds 4096");
        opt.cfg.length = static_cast<int>(seeds.front().size());
    }
    for (size_t i = 0; i < seeds.size(); ++i) {
        if (seeds[i].size() != opt.cfg.length || seeds[i].find_first_not_of("01") != std::string::npos) {
            throw std::runtime_error("invalid length or nonbinary characters in seed " + std::to_string(i + 1));
        }
    }
    return seeds;
}

static void mirror(Spin* s, int length) {
    const int mid = length / 2;
    for (int j = 1; j <= mid; ++j) s[mid + j] = static_cast<Spin>((j & 1) ? -s[mid - j] : s[mid - j]);
}

static std::vector<Spin> initialize(const Options& opt, const std::vector<std::string>& seeds) {
    const Config& cfg = opt.cfg;
    const int levels[] = {0, 2, 4, 6, 10, 16, 24};
    std::mt19937_64 rng(opt.seed);
    std::vector<Spin> spins;
    std::vector<int> indices(cfg.active);
    std::iota(indices.begin(), indices.end(), cfg.frozen);
    const auto add = [&](const std::string* seed, int level, const Spin* prefix) {
        const size_t offset = spins.size();
        spins.resize(offset + cfg.length);
        Spin* s = spins.data() + offset;
        for (int j = 0; j < cfg.free; ++j) {
            s[j] = seed ? ((*seed)[j] == '1' ? 1 : -1) : ((rng() & 1) ? 1 : -1);
        }
        if (prefix) std::copy_n(prefix, cfg.frozen, s);
        if (level) {
            std::shuffle(indices.begin(), indices.end(), rng);
            for (int j = 0; j < std::min(level, cfg.active); ++j) s[indices[j]] *= -1;
            if (cfg.active > 1) {
                const int start = static_cast<int>(rng() % (cfg.active - 1));
                for (int j = 0; j < cfg.active - 1; ++j) {
                    const int a = cfg.frozen + (start + j) % (cfg.active - 1);
                    if (s[a] == s[a + 1]) continue;
                    std::swap(s[a], s[a + 1]);
                    break;
                }
            }
        }
        if (opt.skew) mirror(s, cfg.length);
    };
    if (opt.algo != Pt || seeds.empty()) {
        const size_t count = std::max(static_cast<size_t>(opt.blocks), seeds.size());
        std::vector<Spin> prefix;
        for (size_t i = 0; i < count; ++i) {
            if (!seeds.empty()) add(&seeds[i % seeds.size()], levels[(i / seeds.size()) % 7], nullptr);
            else {
                if (opt.algo == Pt && i % opt.replicas == 0) prefix.clear();
                add(nullptr, 0, prefix.empty() ? nullptr : prefix.data());
                if (opt.algo == Pt && i % opt.replicas == 0) {
                    const auto first = spins.end() - cfg.length;
                    prefix.assign(first, first + cfg.frozen);
                }
            }
        }
        return spins;
    }
    std::map<std::string, std::vector<const std::string*>> byPrefix;
    for (const auto& seed : seeds) byPrefix[seed.substr(0, cfg.frozen)].push_back(&seed);
    for (const auto& group : byPrefix) {
        const auto& list = group.second;
        for (size_t i = 0; i < list.size(); i += opt.replicas) {
            const int originals = static_cast<int>(std::min(list.size() - i, static_cast<size_t>(opt.replicas)));
            for (int r = 0; r < opt.replicas; ++r) add(list[i + r % originals], levels[(r / originals) % 7], nullptr);
        }
    }
    while (spins.size() / cfg.length < static_cast<size_t>(opt.blocks)) {
        for (const auto& group : byPrefix) {
            const auto& list = group.second;
            for (int r = 0; r < opt.replicas; ++r) {
                const size_t ladder = spins.size() / cfg.length / opt.replicas;
                add(list[(ladder + r) % list.size()], levels[(ladder + r) % 7], nullptr);
            }
            if (spins.size() / cfg.length >= static_cast<size_t>(opt.blocks)) break;
        }
    }
    return spins;
}

static i64 exactEnergy(const Spin* s, int length);

struct Gpu {
    DeviceArray<Spin> current, best, seed, sequences;
    DeviceArray<i64> tabu;
    DeviceArray<uint32_t> visited;
    DeviceArray<Walker> walkers;
    DeviceArray<u64> keys, exchanges;
    DeviceArray<int> slots;
    DeviceArray<double> beta;
    DeviceArray<ArchiveEntry> entries;
    Buffers buffers{};
    size_t archiveSize = 0;
    int count;

    Gpu(const Options& opt, const std::vector<Spin>& initial) : count(static_cast<int>(initial.size() / opt.cfg.length)) {
        const Config& cfg = opt.cfg;
        std::vector<u64> hostKeys(cfg.free);
        for (int i = 0; i < cfg.free; ++i) hostKeys[i] = mix(opt.seed + (i + 1) * 0x9e3779b97f4a7c15ULL);
        std::vector<Walker> hostWalkers(count);
        for (int i = 0; i < count; ++i) {
            auto& walk = hostWalkers[i];
            walk.best = emptyEnergy;
            walk.rng = static_cast<uint32_t>(mix(opt.seed ^ (i + 1) * 0xd1342543de82ef95ULL)) | 1u;
            const Spin* s = initial.data() + static_cast<size_t>(i) * cfg.length;
            for (int j = 0; j < cfg.free; ++j) if (s[j] > 0) walk.hash ^= hostKeys[j];
            if (opt.selftest && opt.algo != Pt) {
                // Start a legitimate stalled walk so every reheating path is exercised.
                walk.best = exactEnergy(s, cfg.length);
                walk.tick = cfg.stall;
            }
        }
        keys.upload(hostKeys);
        walkers.upload(hostWalkers);
        current.upload(initial);
        if (opt.selftest && opt.algo != Pt) best.upload(initial);
        else {
            best.allocate(initial.size());
            best.clear(initial.size());
        }
        if (opt.selftest) seed.upload(initial);
        if (opt.algo == Rtabu) {
            const size_t size = static_cast<size_t>(count) * cfg.free;
            tabu.allocate(size);
            tabu.clear(size);
        }
        if (opt.algo == Saw) {
            const size_t size = static_cast<size_t>(count) * filterWords;
            visited.allocate(size);
            visited.clear(size);
        }
        if (opt.algo == Pt) {
            std::vector<int> placement(count);
            std::iota(placement.begin(), placement.end(), 0);
            slots.upload(placement);
            std::vector<double> inverse(count);
            for (int i = 0; i < count; ++i) {
                const double f = static_cast<double>(i % opt.replicas) / (opt.replicas - 1);
                inverse[i] = std::exp(-((1 - f) * std::log(opt.tMin) + f * std::log(opt.tMax)));
            }
            beta.upload(inverse);
            exchanges.allocate(1);
            exchanges.clear(1);
        }
        if (cfg.archive) {
            archiveSize = static_cast<size_t>(count) * cfg.archive;
            entries.upload(std::vector<ArchiveEntry>(archiveSize, {emptyEnergy, 0}));
            sequences.allocate(archiveSize * cfg.length);
        }
        buffers = {current.data, best.data, tabu.data, visited.data, walkers.data, keys.data, seed.data,
                   slots.data, beta.data, entries.data, sequences.data};
    }
};

template<bool Skew, Algorithm Algo, bool Verify>
static void launch(const Options& opt, const Gpu& gpu, int offset, int blocks) {
    const Config cfg = opt.cfg;
    const size_t shared = cfg.length * (sizeof(int) + 4 * sizeof(Spin))
                        + (Algo == Rtabu ? cfg.free * sizeof(i64) : 0)
                        + (Algo == Saw ? filterWords * sizeof(uint32_t) : 0);
    if (shared > 47 * 1024) {
        check(cudaFuncSetAttribute(search<Skew, Algo, Verify>, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(shared)));
    }
    search<Skew, Algo, Verify><<<blocks, opt.threads, shared>>>(gpu.buffers, cfg, offset);
    check(cudaGetLastError());
}

template<bool Verify, bool Skew>
static void dispatch(const Options& opt, const Gpu& gpu, int offset, int blocks) {
    switch (opt.algo) {
        case Rtabu: launch<Skew, Rtabu, Verify>(opt, gpu, offset, blocks); break;
        case Saw: launch<Skew, Saw, Verify>(opt, gpu, offset, blocks); break;
        case Pt: launch<Skew, Pt, Verify>(opt, gpu, offset, blocks); break;
    }
}

static i64 exactEnergy(const Spin* s, int length) {
    i64 energy = 0;
    for (int k = 1; k < length; ++k) {
        int correlation = 0;
        for (int i = 0; i + k < length; ++i) correlation += s[i] * s[i + k];
        energy += static_cast<i64>(correlation) * correlation;
    }
    return energy;
}

static void printResults(const Options& opt, const Gpu& gpu, const std::vector<Walker>& walkers) {
    const int length = opt.cfg.length;
    struct Candidate { i64 energy; size_t slot; };
    std::vector<Candidate> candidates;
    std::vector<Spin> sequences;
    if (opt.cfg.archive) {
        const auto entries = gpu.entries.download(gpu.archiveSize);
        sequences = gpu.sequences.download(gpu.archiveSize * length);
        for (size_t i = 0; i < entries.size(); ++i) if (entries[i].energy != emptyEnergy) candidates.push_back({entries[i].energy, i});
    } else {
        sequences = gpu.best.download(static_cast<size_t>(gpu.count) * length);
        for (size_t i = 0; i < walkers.size(); ++i) if (walkers[i].best != emptyEnergy) candidates.push_back({walkers[i].best, i});
    }
    std::stable_sort(candidates.begin(), candidates.end(), [](Candidate a, Candidate b) { return a.energy < b.energy; });
    std::vector<std::string> output;
    for (const auto& candidate : candidates) {
        const Spin* s = sequences.data() + candidate.slot * length;
        std::string bits(length, '0');
        for (int i = 0; i < length; ++i) if (s[i] > 0) bits[i] = '1';
        if (std::find(output.begin(), output.end(), bits) != output.end()) continue;
        if (exactEnergy(s, length) != candidate.energy) throw std::runtime_error("GPU result failed CPU energy verification");
        const double merit = candidate.energy ? static_cast<double>(length) * length / (2.0 * candidate.energy)
                                              : std::numeric_limits<double>::infinity();
        printf("%d\t%lld\t%.12g\t%s\n", length, candidate.energy, merit, bits.c_str());
        output.push_back(std::move(bits));
        if (output.size() == opt.topk) break;
    }
}

static void exchangeWave(const Options& opt, const Gpu& gpu, int offset, int blocks, u64 round) {
    const int ladders = blocks / opt.replicas;
    const int pairs = ladders * (opt.replicas / 2);
    const int parity = opt.replicas == 2 ? 0 : static_cast<int>(round & 1);
    exchange<<<(pairs + 127) / 128, 128>>>(gpu.slots.data, gpu.walkers.data, gpu.beta.data,
        offset, opt.replicas, ladders, parity, round, opt.seed, gpu.exchanges.data);
    check(cudaGetLastError());
}

static int run(const Options& opt, const std::vector<std::string>& seeds) {
    const auto initial = initialize(opt, seeds);
    Gpu gpu(opt, initial);
    const int waves = (gpu.count - 1) / opt.blocks + 1;
    std::vector<u64> rounds(waves, 0);
    const auto start = Clock::now();
    double elapsed = 0, previous = 0;
    int launches = 0, wave = 0;
    Options batch = opt;
    do {
        const int offset = wave * opt.blocks;
        const int blocks = std::min(opt.blocks, gpu.count - offset);
        if (opt.bench && previous > 0) {
            // Keep the final benchmark launch short under other GPU workloads.
            const double fraction = std::min(1.0, (opt.seconds - elapsed) / (2 * previous));
            batch.cfg.steps = std::max(1, static_cast<int>(batch.cfg.steps * fraction));
        }
        if (!opt.cfg.active) batch.cfg.steps = 0;
        const auto before = Clock::now();
        if (opt.skew) dispatch<false, true>(batch, gpu, offset, blocks);
        else dispatch<false, false>(batch, gpu, offset, blocks);
        if (opt.algo == Pt && opt.cfg.active) exchangeWave(opt, gpu, offset, blocks, rounds[wave]++);
        check(cudaDeviceSynchronize());
        const auto after = Clock::now();
        elapsed = std::chrono::duration<double>(after - start).count();
        previous = std::chrono::duration<double>(after - before).count();
        ++launches;
        wave = (wave + 1) % waves;
    } while (opt.cfg.active ? (elapsed + (opt.bench ? 0.01 : 0.0) < opt.seconds) : (wave != 0));

    const auto walkers = gpu.walkers.download(gpu.count);
    u64 flips = 0, moves = 0, kicks = 0, swaps = 0;
    for (const Walker& walk : walkers) {
        flips += walk.spinsFlipped;
        moves += walk.moves;
        kicks += walk.kicks;
        swaps += walk.swaps;
    }
    const u64 exchanges = opt.algo == Pt ? gpu.exchanges.download(1)[0] : 0;
    fprintf(stderr, "L=%d mode=%s algo=%s freeze=%d blocks=%d walkers=%d launches=%d time=%.3fs "
                    "flips=%llu Mflips/sec=%.3f moves=%llu swaps=%llu kicks=%llu exchanges=%llu\n",
        opt.cfg.length, opt.skew ? "skew" : "full", algoName(opt.algo), opt.cfg.frozen, opt.blocks,
        gpu.count, launches, elapsed, flips, flips / elapsed / 1e6, moves, swaps, kicks, exchanges);
    printResults(opt, gpu, walkers);
    return 0;
}

static int selftest() {
    u64 allChecks = 0, allErrors = 0;
    for (int dimension = 0; dimension < 4; ++dimension) {
        for (Algorithm algo : {Rtabu, Saw, Pt}) {
            Options opt;
            opt.selftest = true;
            opt.algo = algo;
            opt.skew = dimension >= 2;
            opt.cfg.length = dimension == 0 ? 130 : 451;
            opt.cfg.frozen = dimension % 2 ? 65 : 0;
            opt.cfg.steps = 23;
            opt.cfg.stall = 7;
            opt.blocks = 8;
            opt.threads = 128;
            opt.replicas = 4;
            opt.topk = 5;
            opt.tMin = 10000;
            opt.tMax = 10000;
            configure(opt);
            const auto starts = initialize(opt, {});
            Gpu gpu(opt, starts);
            for (int round = 0; round < 2; ++round) {
                if (opt.skew) dispatch<true, true>(opt, gpu, 0, opt.blocks);
                else dispatch<true, false>(opt, gpu, 0, opt.blocks);
                if (algo == Pt) exchangeWave(opt, gpu, 0, opt.blocks, round);
            }
            check(cudaDeviceSynchronize());
            u64 checks = 0, errors = 0, swaps = 0, kicks = 0;
            const auto walks = gpu.walkers.download(gpu.count);
            const auto best = gpu.best.download(starts.size());
            const auto entries = gpu.entries.download(gpu.archiveSize);
            const auto archived = gpu.sequences.download(gpu.archiveSize * opt.cfg.length);
            for (int i = 0; i < gpu.count; ++i) {
                checks += walks[i].checks;
                errors += walks[i].errors;
                swaps += walks[i].swaps;
                kicks += walks[i].kicks;
                const size_t base = static_cast<size_t>(i) * opt.cfg.length;
                errors += exactEnergy(best.data() + base, opt.cfg.length) != walks[i].best;
                errors += !std::equal(best.begin() + base, best.begin() + base + opt.cfg.frozen, starts.begin() + base);
                i64 archiveBest = emptyEnergy;
                for (int k = 0; k < opt.cfg.archive; ++k) {
                    const size_t entry = static_cast<size_t>(i) * opt.cfg.archive + k;
                    if (entries[entry].energy == emptyEnergy) continue;
                    archiveBest = std::min(archiveBest, entries[entry].energy);
                    const Spin* saved = archived.data() + entry * opt.cfg.length;
                    errors += exactEnergy(saved, opt.cfg.length) != entries[entry].energy;
                    errors += !std::equal(saved, saved + opt.cfg.frozen, starts.data() + base);
                }
                errors += archiveBest != walks[i].best;
            }
            if (algo == Pt) {
                const auto slots = gpu.slots.download(gpu.count);
                // Equal temperatures accept all four even and both odd exchanges.
                const int expected[] = {1, 3, 0, 2, 5, 7, 4, 6};
                errors += !std::equal(slots.begin(), slots.end(), expected);
                errors += gpu.exchanges.download(1)[0] != 6;
                errors += swaps == 0;
            } else {
                errors += kicks == 0;
            }
            printf("selftest L=%d mode=%s algo=%s freeze=%d checks=%llu mismatches=%llu %s\n",
                   opt.cfg.length, opt.skew ? "skew" : "full", algoName(algo), opt.cfg.frozen,
                   checks, errors, errors ? "FAIL" : "OK");
            allChecks += checks;
            allErrors += errors;
        }
    }
    printf("GPU SELFTEST %s (%llu checks, %llu mismatches)\n", allErrors ? "FAIL" : "PASS", allChecks, allErrors);
    return allErrors ? 1 : 0;
}

int main(int argc, char** argv) {
    if (argc == 1 || (argc == 2 && std::string(argv[1]) == "--help")) {
        usage();
        return argc == 1 ? 2 : 0;
    }
    try {
        Options opt = parse(argc, argv);
        if (opt.selftest) return selftest();
        const auto seeds = loadSeeds(opt);
        configure(opt);
        return run(opt, seeds);
    } catch (const std::exception& error) {
        fprintf(stderr, "labs_gpu_v2: %s\n", error.what());
        return 2;
    }
}
