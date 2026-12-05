// Based on the exact incremental LABS energy in solvers/ref/labs_gpu.cu.
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <climits>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#define CUDA(call) checkCuda(call, #call)
static void checkCuda(cudaError_t status, const char* call) {
    if (status != cudaSuccess) {
        throw std::runtime_error(std::string(call) + ": " + cudaGetErrorString(status));
    }
}

constexpr int kThreads = 128;
constexpr int kMaxLength = 1024;
constexpr int kMoveBits = 10;
constexpr int kMoveScale = 1 << kMoveBits;

struct Search {
    int length, seedCount, iterations, stall, threshold, capacity;
    unsigned int seed;
    bool focusedStarts;
};

struct Record {
    int energy;
    char sequence[kMaxLength];
};

template<typename T>
class DeviceBuffer {
public:
    explicit DeviceBuffer(size_t count) {
        if (count) CUDA(cudaMalloc(&data, count * sizeof(T)));
    }
    ~DeviceBuffer() { cudaFree(data); }
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;
    T* data = nullptr;
};

__device__ __forceinline__ unsigned int nextRandom(unsigned int& state) {
    state ^= state << 13;
    state ^= state >> 17;
    state ^= state << 5;
    return state;
}

__device__ unsigned int blockSeed(unsigned int seed, unsigned int block) {
    unsigned int state = seed + (block + 1) * 0x9e3779b9u;
    state = (state ^ (state >> 16)) * 0x7feb352du;
    state = (state ^ (state >> 15)) * 0x846ca68bu;
    state ^= state >> 16;
    return state ? state : 1;
}

template<bool Skew>
__device__ __forceinline__ int changedCorrelation(const int* spins, int a, int b,
                                                   int sa, int sb, int lag) {
    int change = -2 * sa * (spins[a - lag] + spins[a + lag]);
    if (Skew && a != b) {
        change -= 2 * sb * (spins[b - lag] + spins[b + lag]);
        // Their mutual product is unchanged when both endpoints flip.
        if (lag == b - a) change += 4 * sa * sb;
    }
    return change;
}

template<bool Skew>
__device__ __forceinline__ int evaluate(const int* spins, const int* correlations,
                                         int length, int move) {
    const int mirror = length - 1 - move;
    const int sa = spins[move];
    const int sb = Skew ? spins[mirror] : 0;
    constexpr int lagStep = Skew ? 2 : 1;
    int delta = 0;
    for (int lag = lagStep; lag < length; lag += lagStep) {
        int change = changedCorrelation<Skew>(spins, move, mirror, sa, sb, lag);
        delta += change * (2 * correlations[lag] + change);
    }
    return delta;
}

template<bool Skew>
__device__ __forceinline__ void applyMove(int* spins, int* correlations, int length, int move) {
    const int mirror = length - 1 - move;
    const int sa = spins[move];
    const int sb = Skew ? spins[mirror] : 0;
    constexpr int lagStep = Skew ? 2 : 1;
    for (int lag = (threadIdx.x + 1) * lagStep; lag < length; lag += blockDim.x * lagStep) {
        correlations[lag] += changedCorrelation<Skew>(spins, move, mirror, sa, sb, lag);
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        spins[move] = -sa;
        if (Skew && move != mirror) spins[mirror] = -sb;
    }
    __syncthreads();
}

template<bool Skew>
__device__ void rebuild(const int* spins, int* correlations, int length, int& energy) {
    constexpr int lagStep = Skew ? 2 : 1;
    for (int lag = (threadIdx.x + 1) * lagStep; lag < length; lag += blockDim.x * lagStep) {
        int correlation = 0;
        for (int i = 0; i + lag < length; ++i) correlation += spins[i] * spins[i + lag];
        correlations[lag] = correlation;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        energy = 0;
        for (int lag = lagStep; lag < length; lag += lagStep) {
            energy += correlations[lag] * correlations[lag];
        }
    }
    __syncthreads();
}

template<bool Skew>
__device__ void flip(int* spins, int length, int move) {
    spins[move] = -spins[move];
    const int mirror = length - 1 - move;
    if (Skew && move != mirror) spins[mirror] = -spins[mirror];
}

template<bool Skew>
__device__ void kick(int* spins, int length, int nfree, int style, int count,
                     unsigned int& rng) {
    if (style == 0) {
        // Rejection sampling gives exactly count distinct free-variable flips.
        unsigned int used[kMaxLength / 32] = {};
        for (int picked = 0; picked < count;) {
            const int move = nextRandom(rng) % nfree;
            const unsigned int mask = 1u << (move & 31);
            if (used[move >> 5] & mask) continue;
            used[move >> 5] |= mask;
            flip<Skew>(spins, length, move);
            ++picked;
        }
        return;
    }

    for (int pick = 0; pick < count; ++pick) {
        int left = nextRandom(rng) % (nfree - 1);
        const int end = left;
        while (spins[left] == spins[left + 1]) {
            left = (left + 1) % (nfree - 1);
            if (left == end) {
                flip<Skew>(spins, length, left);
                return;
            }
        }
        if (style == 1) {
            flip<Skew>(spins, length, left);
            flip<Skew>(spins, length, left + 1);
        } else {
            // Extend one run into its neighbor by up to three spins.
            const int direction = (nextRandom(rng) & 1) ? 1 : -1;
            int move = left + (direction == 1);
            const int sign = spins[move];
            const int width = 1 + nextRandom(rng) % 3;
            for (int step = 0; step < width && move >= 0 && move < nfree
                 && spins[move] == sign; ++step, move += direction) {
                flip<Skew>(spins, length, move);
            }
        }
    }
}

__device__ __forceinline__ long long warpMin(long long key) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        const long long other = __shfl_down_sync(0xffffffffu, key, offset);
        if (other < key) key = other;
    }
    return key;
}

__device__ __forceinline__ long long blockMin(long long key, long long* scratch) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    key = warpMin(key);
    if (lane == 0) scratch[warp] = key;
    __syncthreads();
    if (warp == 0) {
        key = warpMin(lane < kThreads / 32 ? scratch[lane] : LLONG_MAX);
        if (lane == 0) scratch[0] = key;
    }
    __syncthreads();
    return scratch[0];
}

__device__ void saveRecord(int energy, int length, const int* spins, Record& record) {
    if (threadIdx.x == 0) {
        record.energy = energy;
    }
    for (int i = threadIdx.x; i < length; i += blockDim.x) {
        record.sequence[i] = spins[i] == 1 ? '1' : '0';
    }
}

__device__ void logBelow(int energy, int length, const int* spins, Record* records,
                          int* count, int capacity, int& slot) {
    if (threadIdx.x == 0) slot = atomicAdd(count, 1);
    __syncthreads();
    if (slot < capacity) saveRecord(energy, length, spins, records[slot]);
    __syncthreads();
}

template<bool Skew>
__global__ void searchWalks(Search config, const int8_t* pool, Record* best,
                            Record* records, int* count, int* moves) {
    extern __shared__ int shared[];
    __shared__ long long scratch[kThreads / 32];
    __shared__ int energy, bestEnergy, lastBest, rotation, slot, firstFlip;
    const int tid = threadIdx.x;
    const int length = config.length;
    const int center = length / 2;
    const int nfree = Skew ? center + 1 : length;
    const int minimumTenure = max(1, nfree / 12);
    const int tenureSpan = max(1, nfree / 5 - minimumTenure + 1);
    const bool greedy = blockIdx.x == 0;
    int* spins = shared + length;
    int* correlations = shared + 3 * length;
    int* tabu = correlations + length;
    int* incumbent = tabu + nfree;
    unsigned int rng = 0;
    int performed = 0;

    for (int i = tid; i < 3 * length; i += blockDim.x) shared[i] = 0;
    if (tid == 0) {
        rng = blockSeed(config.seed, blockIdx.x);
        const bool systematic = config.focusedStarts && (blockIdx.x & 1);
        firstFlip = systematic ? static_cast<int>((config.seed % nfree + blockIdx.x / 2) % nfree) : -1;
        const int parentChoice = nextRandom(rng) % (2 * config.seedCount);
        const int parent = greedy || systematic ? 0 : max(0, parentChoice - config.seedCount);
        const int mate = nextRandom(rng) % config.seedCount;
        const unsigned int crossoverClass = config.focusedStarts ? 2 : 3;
        const bool crossover = !greedy && !systematic && config.seedCount > 1 && parent != mate
                            && blockIdx.x % 4 == crossoverClass;
        const int start = nextRandom(rng) % nfree;
        const int width = 1 + nextRandom(rng) % nfree;
        // Store the crossover choice in shared memory for the parallel copy.
        scratch[0] = parent;
        slot = crossover ? mate : parent;
        rotation = start;
        lastBest = width;
    }
    __syncthreads();
    for (int i = tid; i < length; i += blockDim.x) {
        int freeIndex = Skew && i > center ? length - 1 - i : i;
        int distance = freeIndex - rotation;
        if (distance < 0) distance += nfree;
        const int source = distance < lastBest ? slot : static_cast<int>(scratch[0]);
        int sign = pool[source * length + freeIndex];
        if (Skew && i > center && ((i - center) & 1)) sign = -sign;
        spins[i] = sign;
    }
    for (int i = tid; i < nfree; i += blockDim.x) tabu[i] = 0;
    __syncthreads();
    if (tid == 0 && firstFlip >= 0) {
        flip<Skew>(spins, length, firstFlip);
    } else if (!greedy && tid == 0) {
        const unsigned int stratum = config.focusedStarts ? blockIdx.x / 2 : blockIdx.x;
        const int style = stratum % 4 == 1 ? 1 : (stratum % 4 == 2 ? 2 : 0);
        const int limit = style ? 3 : (stratum % 8 == 0 ? 20 : 5);
        const int size = min(nfree, 1 + static_cast<int>(nextRandom(rng) % limit));
        kick<Skew>(spins, length, nfree, style, size, rng);
    }
    __syncthreads();
    rebuild<Skew>(spins, correlations, length, energy);

    for (int iteration = 0; iteration <= config.iterations; ++iteration) {
        if (__syncthreads_or(iteration == 0 || energy < bestEnergy)) {
            for (int i = tid; i < length; i += blockDim.x) incumbent[i] = spins[i];
            if (tid == 0) {
                bestEnergy = energy;
                lastBest = iteration;
            }
        }
        __syncthreads();
        if (energy < config.threshold) {
            logBelow(energy, length, spins, records, count, config.capacity, slot);
        }
        if (iteration == config.iterations) break;
        if (!greedy && iteration - lastBest >= config.stall) {
            for (int i = tid; i < length; i += blockDim.x) spins[i] = incumbent[i];
            for (int i = tid; i < nfree; i += blockDim.x) tabu[i] = 0;
            __syncthreads();
            if (tid == 0) {
                const int style = nextRandom(rng) % 3;
                const int maxKick = style ? 3 : 6 + (iteration / config.stall) % 15;
                const int size = min(nfree, 1 + static_cast<int>(nextRandom(rng) % maxKick));
                kick<Skew>(spins, length, nfree, style, size, rng);
                lastBest = iteration;
            }
            __syncthreads();
            rebuild<Skew>(spins, correlations, length, energy);
            continue;
        }

        if (tid == 0) rotation = nextRandom(rng) % nfree;
        __syncthreads();
        long long local = LLONG_MAX;
        for (int move = tid; move < nfree; move += blockDim.x) {
            // Force the best distinct second flip after a systematic one-flip start.
            if (iteration == 0 && move == firstFlip) continue;
            const int delta = evaluate<Skew>(spins, correlations, length, move);
            if (!greedy && iteration < tabu[move] && energy + delta >= bestEnergy) continue;
            int rank = move - rotation;
            if (rank < 0) rank += nfree;
            const long long key = static_cast<long long>(delta) * kMoveScale + rank;
            if (key < local) local = key;
        }
        const long long key = blockMin(local, scratch);
        if (greedy && key >= 0) break;
        int move = static_cast<int>(key & (kMoveScale - 1)) + rotation;
        if (move >= nfree) move -= nfree;
        const int delta = static_cast<int>(key >> kMoveBits);
        applyMove<Skew>(spins, correlations, length, move);
        if (tid == 0) {
            energy += delta;
            tabu[move] = iteration + 1 + minimumTenure + (nextRandom(rng) % tenureSpan);
            ++performed;
        }
        __syncthreads();
    }
    saveRecord(bestEnergy, length, incumbent, best[blockIdx.x]);
    if (tid == 0) moves[blockIdx.x] = performed;
}

template<bool Skew>
__global__ void testMoves(const int8_t* input, int length, int repetitions, int* mismatches) {
    extern __shared__ int shared[];
    __shared__ int energy, move, delta;
    __shared__ int exact[kThreads];
    int* spins = shared + length;
    int* correlations = shared + 3 * length;
    const int tid = threadIdx.x;
    for (int i = tid; i < 3 * length; i += blockDim.x) {
        shared[i] = (i >= length && i < 2 * length) ? input[blockIdx.x * length + i - length] : 0;
    }
    __syncthreads();
    rebuild<Skew>(spins, correlations, length, energy);
    unsigned int rng = blockSeed(1, blockIdx.x);
    for (int rep = 0; rep < repetitions; ++rep) {
        if (tid == 0) {
            move = nextRandom(rng) % (Skew ? length / 2 + 1 : length);
            delta = evaluate<Skew>(spins, correlations, length, move);
        }
        __syncthreads();
        applyMove<Skew>(spins, correlations, length, move);
        int partial = 0;
        for (int lag = tid + 1; lag < length; lag += blockDim.x) {
            int correlation = 0;
            for (int i = 0; i + lag < length; ++i) correlation += spins[i] * spins[i + lag];
            partial += correlation * correlation;
        }
        exact[tid] = partial;
        __syncthreads();
        if (tid == 0) {
            energy += delta;
            int reference = 0;
            for (int value : exact) reference += value;
            if (reference != energy) atomicAdd(mismatches, 1);
        }
        __syncthreads();
    }
}

static void enforceSkew(std::string& sequence) {
    const size_t center = sequence.size() / 2;
    for (size_t j = 1; j <= center; ++j) {
        sequence[center + j] = sequence[center - j] ^ (j & 1);
    }
}

static int exactEnergy(const std::string& sequence) {
    const int length = static_cast<int>(sequence.size());
    int energy = 0;
    for (int lag = 1; lag < length; ++lag) {
        int correlation = 0;
        for (int i = 0; i + lag < length; ++i) {
            correlation += sequence[i] == sequence[i + lag] ? 1 : -1;
        }
        energy += correlation * correlation;
    }
    return energy;
}

static int selftest() {
    constexpr int walks = 24, repetitions = 80;
    int total = 0;
    const std::pair<int, bool> configurations[] = {{451, false}, {455, true}, {578, false}, {579, true}};
    for (const auto& config : configurations) {
        const int length = config.first;
        const bool skew = config.second;
        std::mt19937 rng(0x5eed1234u);
        std::vector<int8_t> input;
        for (int walk = 0; walk < walks; ++walk) {
            std::string sequence(length, '0');
            for (char& bit : sequence) bit += rng() & 1;
            if (skew) enforceSkew(sequence);
            for (char bit : sequence) input.push_back(bit == '1' ? 1 : -1);
        }
        DeviceBuffer<int8_t> deviceInput(input.size());
        DeviceBuffer<int> deviceMismatches(1);
        CUDA(cudaMemcpy(deviceInput.data, input.data(), input.size(), cudaMemcpyHostToDevice));
        CUDA(cudaMemset(deviceMismatches.data, 0, sizeof(int)));
        const size_t sharedSize = 4 * length * sizeof(int);
        if (skew) {
            testMoves<true><<<walks, kThreads, sharedSize>>>(deviceInput.data, length, repetitions,
                                                          deviceMismatches.data);
        } else {
            testMoves<false><<<walks, kThreads, sharedSize>>>(deviceInput.data, length, repetitions,
                                                           deviceMismatches.data);
        }
        CUDA(cudaGetLastError());
        int mismatches = 0;
        CUDA(cudaMemcpy(&mismatches, deviceMismatches.data, sizeof(int), cudaMemcpyDeviceToHost));
        std::cout << "L=" << length << " mode=" << (skew ? "skew" : "full")
                  << " flips=" << walks * repetitions << " mismatches=" << mismatches << '\n';
        total += mismatches;
    }
    return total != 0;
}

static void emit(const char* kind, int length, int energy, const std::string& sequence) {
    std::cout << kind << '\t' << length << '\t' << energy << '\t'
              << std::setprecision(12) << (double(length) * length / (2.0 * energy))
              << '\t' << sequence << '\n';
}

static int run(Search config, bool skew, int blocks, int top, std::vector<std::string> seeds) {
    const int length = config.length;
    const auto started = std::chrono::steady_clock::now();
    std::vector<int8_t> input;
    for (auto& sequence : seeds) {
        if (skew) enforceSkew(sequence);
        for (char bit : sequence) input.push_back(bit == '1' ? 1 : -1);
    }
    DeviceBuffer<int8_t> deviceInput(input.size());
    DeviceBuffer<Record> deviceBest(blocks);
    DeviceBuffer<int> deviceCount(1), deviceMoves(blocks);
    CUDA(cudaMemcpy(deviceInput.data, input.data(), input.size(), cudaMemcpyHostToDevice));
    std::map<std::string, int> records;
    std::vector<Record> best(blocks);
    const int nfree = skew ? length / 2 + 1 : length;
    const size_t sharedSize = (4 * length + nfree + length) * sizeof(int);
    for (;;) {
        DeviceBuffer<Record> deviceRecords(config.capacity);
        CUDA(cudaMemset(deviceCount.data, 0, sizeof(int)));
        if (skew) {
            searchWalks<true><<<blocks, kThreads, sharedSize>>>(
                config, deviceInput.data, deviceBest.data, deviceRecords.data,
                deviceCount.data, deviceMoves.data);
        } else {
            searchWalks<false><<<blocks, kThreads, sharedSize>>>(
                config, deviceInput.data, deviceBest.data, deviceRecords.data,
                deviceCount.data, deviceMoves.data);
        }
        CUDA(cudaGetLastError());
        int count = 0;
        CUDA(cudaMemcpy(&count, deviceCount.data, sizeof(int), cudaMemcpyDeviceToHost));
        // Replay from identical seeds if the event buffer overflowed.
        if (count > config.capacity) {
            config.capacity = count;
            continue;
        }
        if (count) {
            std::vector<Record> events(count);
            CUDA(cudaMemcpy(events.data(), deviceRecords.data, count * sizeof(Record),
                            cudaMemcpyDeviceToHost));
            for (const Record& event : events) {
                const auto found = records.emplace(std::string(event.sequence, length), event.energy);
                if (!found.second && found.first->second != event.energy) {
                    throw std::runtime_error("inconsistent CUDA records for one sequence");
                }
            }
        }
        break;
    }

    CUDA(cudaMemcpy(best.data(), deviceBest.data, blocks * sizeof(Record), cudaMemcpyDeviceToHost));
    std::vector<int> moves(blocks);
    CUDA(cudaMemcpy(moves.data(), deviceMoves.data, blocks * sizeof(int), cudaMemcpyDeviceToHost));
    std::map<std::string, int> unique;
    for (const auto& sequence : seeds) unique.emplace(sequence, exactEnergy(sequence));
    for (const Record& record : best) {
        std::string sequence(record.sequence, length);
        const auto found = unique.emplace(sequence, record.energy);
        if (!found.second && found.first->second != record.energy) {
            throw std::runtime_error("inconsistent CUDA elites for one sequence");
        }
    }
    for (const auto& entry : records) emit("record", length, entry.second, entry.first);
    std::vector<std::pair<int, std::string>> ranked;
    for (const auto& entry : unique) ranked.emplace_back(entry.second, entry.first);
    std::sort(ranked.begin(), ranked.end());
    for (int i = 0; i < top && i < static_cast<int>(ranked.size()); ++i) {
        const auto& candidate = ranked[i];
        if (exactEnergy(candidate.second) != candidate.first) {
            throw std::runtime_error("CUDA elite failed independent CPU energy check");
        }
        emit("elite", length, candidate.first, candidate.second);
    }
    long long totalMoves = 0;
    for (int count : moves) totalMoves += count;
    std::cerr << "L=" << length << " mode=" << (skew ? "skew" : "full")
              << " blocks=" << blocks << " seeds=" << seeds.size()
              << " moves=" << totalMoves << " records=" << records.size()
              << " seconds=" << std::chrono::duration<double>(
                     std::chrono::steady_clock::now() - started).count() << '\n';
    return 0;
}

static unsigned int number(const std::string& value, unsigned int maximum = INT_MAX) {
    size_t end;
    const auto parsed = std::stoull(value, &end, 10);
    if (end != value.size() || parsed > maximum) throw std::runtime_error("invalid number: " + value);
    return static_cast<unsigned int>(parsed);
}

int main(int argc, char** argv) {
    try {
        Search config{0, 0, 1000, 48, 0, 0, 1, false};
        bool skew = false;
        int blocks = 408, top = 24;
        std::vector<std::string> seeds;
        for (int i = 1; i < argc; ++i) {
            const std::string flag = argv[i];
            if (flag == "--selftest") return selftest();
            if (flag == "--focused-starts") {
                config.focusedStarts = true;
                continue;
            }
            if (flag == "--help") {
                std::cout << "Usage: labs_gpu_mts.exe --selftest | --mode full|skew "
                             "--seed-file FILE [--L N] [--iters N] [--seed-rng N] "
                             "[--stall-limit N] [--blocks N] [--top N] [--record-below E] "
                             "[--focused-starts]\n"
                             "Seed files accept one binary sequence per line or TSV rows ending "
                             "in a binary sequence. Prefix headers with #.\n"
                             "Skew mode mirrors the first half of each odd-length seed.\n";
                return 0;
            }
            if (++i == argc) throw std::runtime_error("missing value for " + flag);
            const std::string value = argv[i];
            if (flag == "--mode") {
                if (value != "full" && value != "skew") throw std::runtime_error("invalid mode");
                skew = value == "skew";
            } else if (flag == "--L") config.length = number(value);
            else if (flag == "--iters") config.iterations = number(value, 100000);
            else if (flag == "--seed-rng") config.seed = number(value, UINT_MAX);
            else if (flag == "--stall-limit") config.stall = number(value);
            else if (flag == "--blocks") blocks = number(value, 4096);
            else if (flag == "--top") top = number(value, 4096);
            else if (flag == "--record-below") config.threshold = number(value);
            else if (flag == "--seed-seq") seeds.push_back(value);
            else if (flag == "--seed-file") {
                std::ifstream file(value);
                if (!file) throw std::runtime_error("cannot read seed file: " + value);
                for (std::string line; std::getline(file, line);) {
                    std::istringstream fields(line);
                    std::string token;
                    if (!(fields >> token) || token.front() == '#') continue;
                    for (std::string next; fields >> next;) token = next;
                    seeds.push_back(token);
                }
            } else throw std::runtime_error("unknown option: " + flag);
        }
        if (seeds.empty()) throw std::runtime_error("at least one seed sequence is required");
        if (config.length == 0) config.length = static_cast<int>(seeds.front().size());
        if (config.length < 3 || config.length > kMaxLength || (skew && config.length % 2 == 0)
            || config.stall < 1 || blocks < 1 || top < 1) {
            throw std::runtime_error("invalid length, mode, stall limit, blocks or top count");
        }
        std::vector<std::string> matching;
        for (auto& seed : seeds) {
            if (seed.size() != static_cast<size_t>(config.length)) continue;
            if (seed.find_first_not_of("01") != std::string::npos) {
                throw std::runtime_error("nonbinary sequence in seeds");
            }
            if (std::find(matching.begin(), matching.end(), seed) == matching.end()) {
                matching.push_back(std::move(seed));
            }
        }
        if (matching.empty()) throw std::runtime_error("no seed of the requested length");
        config.seedCount = static_cast<int>(matching.size());
        config.capacity = config.threshold > 0 ? std::max(4096, 16 * blocks) : 0;
        return run(config, skew, blocks, top, std::move(matching));
    } catch (const std::exception& error) {
        std::cerr << "labs_gpu_mts: " << error.what() << '\n';
        return 1;
    }
}
