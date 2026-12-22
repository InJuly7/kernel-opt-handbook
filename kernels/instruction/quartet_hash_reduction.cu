#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

constexpr int Count = 1 << 18, Threads = 128, Rounds = 64;

__host__ __device__ unsigned contribution(unsigned bits, unsigned role) {
    unsigned multiplier = role == 0 ? 0x9e3779b1u : role == 1 ? 0x85ebca77u : role == 2 ? 0xc2b2ae3du : 0x27d4eb2fu;
    return bits * multiplier;
}
__host__ __device__ unsigned random16(unsigned hash, unsigned role) {
    hash ^= hash >> 16;
    hash *= 0x7feb352du;
    hash ^= hash >> 15;
    hash *= role < 2 ? 0x846ca68bu : 0xd35a2d97u;
    hash ^= hash >> 16;
    return (hash >> ((role & 1) * 16)) & 0xffffu;
}

// Each logical quartet is distributed over four lanes spaced by four, as in
// a swap-AB output fragment. Its sum and per-role random bits are independent
// of the physical lane that owns the contribution.
__global__ void hash_baseline(const unsigned* input, unsigned* output) {
    unsigned tid = blockIdx.x * blockDim.x + threadIdx.x, lane = tid & 31;
    unsigned role = (lane >> 2) & 3, base = tid - role * 4;
    unsigned quartet = (tid / 32) * 8 + (lane / 16) * 4 + lane % 4;
    // A sequence of output fragments evolves independently per physical lane.
    // Keep their current words resident, and measure the hash work rather than
    // reading and writing eight separate global arrays.
    unsigned value = input[tid], result = 0;
#pragma unroll 1
    for (int f = 0; f < Rounds; ++f) {
        unsigned sum = 0;
        {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                unsigned other = __shfl_sync(0xffffffff, value, (base & 31u) + j * 4);
                sum += contribution(other, j);
            }
        }
        result = result * 33u + random16(sum + quartet + f * (Count / 4), role);
        value = (value ^ (value >> 13)) * 1664525u + 1013904223u + role;
    }
    output[tid] = result;
}

__global__ void hash_optimized(const unsigned* input, unsigned* output) {
    unsigned tid = blockIdx.x * blockDim.x + threadIdx.x, lane = tid & 31;
    unsigned role = (lane >> 2) & 3, base = tid - role * 4;
    unsigned quartet = (tid / 32) * 8 + (lane / 16) * 4 + lane % 4;
    // A sequence of output fragments evolves independently per physical lane.
    // Keep their current words resident, and measure the hash work rather than
    // reading and writing eight separate global arrays.
    unsigned value = input[tid], result = 0;
#pragma unroll 1
    for (int f = 0; f < Rounds; ++f) {
        unsigned sum = 0;
        {
            sum = contribution(value, role);
            sum += __shfl_xor_sync(0xffffffff, sum, 4);
            sum += __shfl_xor_sync(0xffffffff, sum, 8);
        }
        result = result * 33u + random16(sum + quartet + f * (Count / 4), role);
        value = (value ^ (value >> 13)) * 1664525u + 1013904223u + role;
    }
    output[tid] = result;
}

// Host-only allocation, verification and CUDA Event timing.
namespace bench {
inline void check(cudaError_t status, const char* expression, int line) {
    if (status != cudaSuccess) {
        std::fprintf(stderr, "line %d: %s: %s\n", line, expression, cudaGetErrorString(status));
        std::exit(EXIT_FAILURE);
    }
}
#define CUDA_CHECK(expr) ::bench::check((expr), #expr, __LINE__)

template <typename T>
class DeviceBuffer {
   public:
    explicit DeviceBuffer(size_t count) : count_(count) { CUDA_CHECK(cudaMalloc(&data_, count * sizeof(T))); }
    explicit DeviceBuffer(const std::vector<T>& host) : DeviceBuffer(host.size()) {
        CUDA_CHECK(cudaMemcpy(data_, host.data(), count_ * sizeof(T), cudaMemcpyHostToDevice));
    }
    ~DeviceBuffer() { cudaFree(data_); }
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;
    T* data() const { return data_; }
    size_t size() const { return count_; }
    std::vector<T> download() const {
        std::vector<T> host(count_);
        CUDA_CHECK(cudaMemcpy(host.data(), data_, count_ * sizeof(T), cudaMemcpyDeviceToHost));
        return host;
    }
    void clear() const { CUDA_CHECK(cudaMemset(data_, 0, count_ * sizeof(T))); }
    void poison() const { CUDA_CHECK(cudaMemset(data_, 0xff, count_ * sizeof(T))); }

   private:
    T* data_ = nullptr;
    size_t count_;
};

struct Options {
    int repeats = 30;
    int samples = 7;
    int warmup = 5;
    std::string profile;
};

inline Options options(int argc, char** argv) {
    Options result;
    for (int i = 1; i < argc; ++i) {
        const std::string key = argv[i];
        if (++i == argc) throw std::runtime_error("missing option value: " + key);
        const std::string value = argv[i];
        if (key == "--profile")
            result.profile = value;
        else if (key == "--repeats")
            result.repeats = std::stoi(value);
        else if (key == "--samples")
            result.samples = std::stoi(value);
        else if (key == "--warmup")
            result.warmup = std::stoi(value);
        else
            throw std::runtime_error("unknown option: " + key);
    }
    if (result.repeats < 1 || result.samples < 3 || result.warmup < 0 ||
        (!result.profile.empty() && result.profile != "baseline" && result.profile != "optimized"))
        throw std::runtime_error("invalid benchmark options");
    return result;
}

inline int blocks(size_t count, int threads) { return static_cast<int>((count + threads - 1) / threads); }

inline std::vector<float> input(size_t n, unsigned seed = 1) {
    std::vector<float> values(n);
    for (auto& value : values) {
        seed = seed * 1664525u + 1013904223u;
        value = float(int((seed >> 16) & 255) - 128) / 128.0f;
    }
    return values;
}

template <typename T>
void verify(const std::vector<T>& actual, const std::vector<T>& expected, const char* variant, double atol = 0, double rtol = 0) {
    if (actual.size() != expected.size()) throw std::runtime_error("size mismatch");
    for (size_t i = 0; i < actual.size(); ++i) {
        const double a = static_cast<double>(actual[i]);
        const double b = static_cast<double>(expected[i]);
        if (a == b) continue;
        if (!std::isfinite(a) || !std::isfinite(b) || std::abs(a - b) > atol + rtol * std::abs(b)) {
            std::fprintf(stderr, "%s mismatch [%zu]: actual %.9g, expected %.9g\n", variant, i, a, b);
            std::exit(EXIT_FAILURE);
        }
    }
}

class Events {
   public:
    Events() {
        CUDA_CHECK(cudaEventCreate(&begin_));
        CUDA_CHECK(cudaEventCreate(&end_));
    }
    ~Events() {
        cudaEventDestroy(begin_);
        cudaEventDestroy(end_);
    }
    template <typename Launch>
    float sample(Launch launch, int repeats) {
        CUDA_CHECK(cudaEventRecord(begin_));
        for (int i = 0; i < repeats; ++i) launch();
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaEventRecord(end_));
        CUDA_CHECK(cudaEventSynchronize(end_));
        float ms = 0;
        CUDA_CHECK(cudaEventElapsedTime(&ms, begin_, end_));
        return 1000 * ms / repeats;
    }

   private:
    cudaEvent_t begin_, end_;
};

inline float median(std::vector<float> values) {
    std::sort(values.begin(), values.end());
    return values[values.size() / 2];
}
inline void print_samples(const std::vector<float>& samples) {
    std::printf("[");
    for (size_t i = 0; i < samples.size(); ++i) std::printf("%s%.6f", i ? "," : "", samples[i]);
    std::printf("]");
}

template <typename Baseline, typename Optimized, typename Verify>
void compare(const char* id, const Options& opt, Baseline baseline, Optimized optimized, Verify verify_output) {
    if (!opt.profile.empty()) {
        if (opt.profile == "baseline")
            baseline();
        else
            optimized();
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaDeviceSynchronize());
        return;
    }
    std::printf("Verifying %s\n", id);
    baseline();
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    verify_output("baseline");
    optimized();
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    verify_output("optimized");
    for (int i = 0; i < opt.warmup; ++i) {
        baseline();
        optimized();
    }
    CUDA_CHECK(cudaDeviceSynchronize());
    Events events;
    std::vector<float> b, o;
    for (int i = 0; i < opt.samples; ++i) {
        if (i % 2) {
            o.push_back(events.sample(optimized, opt.repeats));
            b.push_back(events.sample(baseline, opt.repeats));
        } else {
            b.push_back(events.sample(baseline, opt.repeats));
            o.push_back(events.sample(optimized, opt.repeats));
        }
    }
    const float base_us = median(b), opt_us = median(o);
    std::printf(
        "RESULT {\"id\":\"%s\",\"correct\":true,\"baseline_us\":%.6f,\"optimized_us\":%.6f,\"speedup\":%.6f,\"repeats\":%d,\"baseline_samples_us\":",
        id,
        base_us,
        opt_us,
        base_us / opt_us,
        opt.repeats);
    print_samples(b);
    std::printf(",\"optimized_samples_us\":");
    print_samples(o);
    std::printf("}\n");
}

template <typename T, typename Baseline, typename Optimized>
void compare(const char* id,
             const Options& opt,
             Baseline baseline,
             Optimized optimized,
             const DeviceBuffer<T>& output,
             const std::vector<T>& expected,
             double atol = 0,
             double rtol = 0) {
    // Poison before both correctness launches so missing writes cannot inherit previous results.
    int calls = 0;
    auto checked_base = [&] {
        if (calls++ == 0 && opt.profile.empty()) output.poison();
        baseline();
    };
    int optimized_calls = 0;
    auto checked_opt = [&] {
        if (optimized_calls++ == 0 && opt.profile.empty()) output.poison();
        optimized();
    };
    compare(id, opt, checked_base, checked_opt, [&](const char* variant) { verify(output.download(), expected, variant, atol, rtol); });
}
}  // namespace bench

int main(int argc, char** argv) {
    std::vector<unsigned> values(Count), expected(Count);
    unsigned seed = 42;
    for (auto& v : values) {
        seed = seed * 1664525u + 1013904223u;
        v = seed;
    }
    for (unsigned q = 0; q < Count / 4; ++q) {
        unsigned warp = q / 8, group = q % 8;
        unsigned base = warp * 32 + (group / 4) * 16 + group % 4;
        unsigned group_values[4], hashes[4] = {};
        for (unsigned i = 0; i < 4; ++i) group_values[i] = values[base + i * 4];
        for (unsigned f = 0; f < Rounds; ++f) {
            unsigned sum = q + f * (Count / 4);
            for (unsigned i = 0; i < 4; ++i) sum += contribution(group_values[i], i);
            for (unsigned i = 0; i < 4; ++i) {
                hashes[i] = hashes[i] * 33u + random16(sum, i);
                unsigned v = group_values[i];
                group_values[i] = (v ^ (v >> 13)) * 1664525u + 1013904223u + i;
            }
        }
        for (unsigned i = 0; i < 4; ++i) expected[base + i * 4] = hashes[i];
    }
    bench::DeviceBuffer<unsigned> data(values), out(Count);
    bench::compare(
        "quartet-hash-reduction",
        bench::options(argc, argv),
        [&] { hash_baseline<<<Count / Threads, Threads>>>(data.data(), out.data()); },
        [&] { hash_optimized<<<Count / Threads, Threads>>>(data.data(), out.data()); },
        out,
        expected);
}
