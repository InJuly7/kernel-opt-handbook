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

// Inline PTX instruction macros.
// LeetCUDA: kernels/flash-attn/utils/utils.h (adapted)
#define CP_ASYNC_CG(dst, src, bytes) asm volatile("cp.async.cg.shared.global [%0],[%1], %2;" ::"r"(dst), "l"(src), "n"(bytes) : "memory")
// LeetCUDA: kernels/flash-attn/utils/utils.h (adapted)
#define CP_ASYNC_COMMIT_GROUP() asm volatile("cp.async.commit_group;" ::: "memory")
// LeetCUDA: kernels/flash-attn/utils/utils.h (adapted)
#define CP_ASYNC_WAIT_GROUP(n) asm volatile("cp.async.wait_group %0;" ::"n"(n) : "memory")

namespace pipeline_demo {
constexpr int Threads = 128, Blocks = 512, Tiles = 32, Tile = Threads * 4;
constexpr size_t N = size_t(Blocks) * Tiles * Tile;

__device__ __forceinline__ float consume(float4 x, float sum) {
    // Four independent contributions, simple dot-like tile accumulation.
    return sum + (x.x + x.y + x.z + x.w);
}
__global__ void pipelined_baseline(const float4* input, float* output) {
    __shared__ float4 buffer[2][Threads];
    int t = threadIdx.x, base = blockIdx.x * Tiles * Threads;
    float sum = 0;
    // Fill the ring. A CTA barrier after consumption protects the reused slot.
#pragma unroll
    for (int s = 0; s < 2; ++s) {
        CP_ASYNC_CG(static_cast<unsigned>(__cvta_generic_to_shared(&buffer[s][t])), input + base + s * Threads + t, 16);
        CP_ASYNC_COMMIT_GROUP();
    }
    for (int tile = 0; tile < Tiles; ++tile) {
        if (tile + 2 <= Tiles)
            CP_ASYNC_WAIT_GROUP(2 - 1);
        else
            CP_ASYNC_WAIT_GROUP(0);
        __syncthreads();
        sum = consume(buffer[tile % 2][(t + 1) % Threads], sum);
        __syncthreads();
        if (tile + 2 < Tiles) {
            CP_ASYNC_CG(static_cast<unsigned>(__cvta_generic_to_shared(&buffer[tile % 2][t])), input + base + (tile + 2) * Threads + t, 16);
            CP_ASYNC_COMMIT_GROUP();
        }
    }
    CP_ASYNC_WAIT_GROUP(0);
    output[blockIdx.x * Threads + t] = sum;
}
__global__ void pipelined_optimized(const float4* input, float* output) {
    __shared__ float4 buffer[4][Threads];
    int t = threadIdx.x, base = blockIdx.x * Tiles * Threads;
    float sum = 0;
    // Fill the ring. A CTA barrier after consumption protects the reused slot.
#pragma unroll
    for (int s = 0; s < 4; ++s) {
        CP_ASYNC_CG(static_cast<unsigned>(__cvta_generic_to_shared(&buffer[s][t])), input + base + s * Threads + t, 16);
        CP_ASYNC_COMMIT_GROUP();
    }
    for (int tile = 0; tile < Tiles; ++tile) {
        if (tile + 4 <= Tiles)
            CP_ASYNC_WAIT_GROUP(4 - 1);
        else
            CP_ASYNC_WAIT_GROUP(0);
        __syncthreads();
        sum = consume(buffer[tile % 4][(t + 1) % Threads], sum);
        __syncthreads();
        if (tile + 4 < Tiles) {
            CP_ASYNC_CG(static_cast<unsigned>(__cvta_generic_to_shared(&buffer[tile % 4][t])), input + base + (tile + 4) * Threads + t, 16);
            CP_ASYNC_COMMIT_GROUP();
        }
    }
    CP_ASYNC_WAIT_GROUP(0);
    output[blockIdx.x * Threads + t] = sum;
}
}  // namespace pipeline_demo
using namespace pipeline_demo;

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
    const char* id = "multistage-pipeline";
    auto host = bench::input(N);
    std::vector<float> expected(Blocks * Threads, 0);
    for (int block = 0; block < Blocks; ++block)
        for (int t = 0; t < Threads; ++t) {
            float sum = 0;
            for (int tile = 0; tile < Tiles; ++tile) {
                size_t i = (size_t(block) * Tiles * Threads + tile * Threads + (t + 1) % Threads) * 4;
                sum += host[i] + host[i + 1] + host[i + 2] + host[i + 3];
            }
            expected[block * Threads + t] = sum;
        }
    bench::DeviceBuffer<float> input(host), output(expected.size());
    const float4* source = reinterpret_cast<const float4*>(input.data());
    auto baseline = [&] { pipelined_baseline<<<Blocks, Threads>>>(source, output.data()); };
    auto optimized = [&] { pipelined_optimized<<<Blocks, Threads>>>(source, output.data()); };
    bench::compare(id, bench::options(argc, argv), baseline, optimized, output, expected);
    return 0;
}
