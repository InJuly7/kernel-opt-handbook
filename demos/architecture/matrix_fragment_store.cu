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
#include <cstdint>

// Inline PTX instruction macros.
// LeetCUDA: kernels/flash-attn/utils/utils.h (adapted)
#define STMATRIX_X4_T(addr, R0, R1, R2, R3) \
    asm volatile("stmatrix.sync.aligned.x4.m8n8.shared.b16.trans [%0], {%1,%2,%3,%4};" ::"r"(addr), "r"(R0), "r"(R1), "r"(R2), "r"(R3) : "memory")

constexpr int Blocks = 512, Rounds = 128, Lanes = 32, Matrices = 4, Area = 64;

__host__ __device__ unsigned pack_value(unsigned seed, int matrix, int round) {
    unsigned lo = (seed + matrix * 19 + round * 3) & 65535u;
    unsigned hi = (seed * 3 + matrix * 41 + round * 7) & 65535u;
    return lo | (hi << 16);
}

__global__ void store_fragment_baseline(const unsigned* input, unsigned* output) {
    __shared__ __align__(128) uint16_t stage[Matrices * Area];
    int lane = threadIdx.x;
    unsigned seed = input[blockIdx.x * Lanes + lane];
    unsigned total = 0;
    for (int round = 0; round < Rounds; ++round) {
        unsigned v[4];
#pragma unroll
        for (int m = 0; m < Matrices; ++m) v[m] = pack_value(seed, m, round);
        {
            int column = lane / 4, row = (lane % 4) * 2;
#pragma unroll
            for (int m = 0; m < Matrices; ++m) {
                stage[m * Area + row * 8 + column] = uint16_t(v[m]);
                stage[m * Area + (row + 1) * 8 + column] = uint16_t(v[m] >> 16);
            }
        }
        __syncwarp();
        // The coalesced consumers observe every element before shared reuse.
        auto read = reinterpret_cast<const uint4*>(stage)[lane];
        total += read.x ^ read.y ^ read.z ^ read.w;
        __syncwarp();
    }
    output[blockIdx.x * Lanes + lane] = total;
}

__global__ void store_fragment_optimized(const unsigned* input, unsigned* output) {
    __shared__ __align__(128) uint16_t stage[Matrices * Area];
    int lane = threadIdx.x;
    unsigned seed = input[blockIdx.x * Lanes + lane];
    unsigned total = 0;
    for (int round = 0; round < Rounds; ++round) {
        unsigned v[4];
#pragma unroll
        for (int m = 0; m < Matrices; ++m) v[m] = pack_value(seed, m, round);
        {
            // Each lane supplies the row address of one of four 8x8 matrices.
            // .trans places its two packed halves in different output rows.
            unsigned address = static_cast<unsigned>(__cvta_generic_to_shared(stage + lane / 8 * Area + lane % 8 * 8));
            STMATRIX_X4_T(address, v[0], v[1], v[2], v[3]);
        }
        __syncwarp();
        // The coalesced consumers observe every element before shared reuse.
        auto read = reinterpret_cast<const uint4*>(stage)[lane];
        total += read.x ^ read.y ^ read.z ^ read.w;
        __syncwarp();
    }
    output[blockIdx.x * Lanes + lane] = total;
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
    std::vector<unsigned> input(Blocks * Lanes), expected(input.size());
    for (size_t i = 0; i < input.size(); ++i) input[i] = unsigned(i * 19 + 11);
    for (int block = 0; block < Blocks; ++block)
        for (int round = 0; round < Rounds; ++round) {
            uint16_t stage[Matrices * Area];
            for (int m = 0; m < Matrices; ++m)
                for (int r = 0; r < 8; ++r)
                    for (int c = 0; c < 8; ++c) {
                        unsigned value = pack_value(input[block * Lanes + c * 4 + r / 2], m, round);
                        stage[m * Area + r * 8 + c] = (r & 1) ? uint16_t(value >> 16) : uint16_t(value);
                    }
            for (int lane = 0; lane < Lanes; ++lane) {
                unsigned result = 0;
                for (int j = 0; j < 4; ++j) result ^= unsigned(stage[lane * 8 + j * 2]) | (unsigned(stage[lane * 8 + j * 2 + 1]) << 16);
                expected[block * Lanes + lane] += result;
            }
        }
    bench::DeviceBuffer<unsigned> data(input), out(expected.size());
    bench::compare(
        "matrix-fragment-store",
        bench::options(argc, argv),
        [&] { store_fragment_baseline<<<Blocks, Lanes>>>(data.data(), out.data()); },
        [&] { store_fragment_optimized<<<Blocks, Lanes>>>(data.data(), out.data()); },
        out,
        expected);
}
