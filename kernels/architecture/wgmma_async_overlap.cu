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
#include <cuda_fp16.h>
#include <cstdint>

// Inline PTX instruction macros.
// LeetCUDA: kernels/hgemm/wgmma/hgemm_wgmma_fp16acc_stages_tn.cu
#define WGMMA_COMMIT_GROUP() asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory")
// LeetCUDA: kernels/hgemm/wgmma/hgemm_wgmma_fp16acc_stages_tn.cu
#define WGMMA_WAIT_GROUP(n) asm volatile("wgmma.wait_group.sync.aligned %0;\n" : : "n"(n) : "memory")
// LeetCUDA: kernels/hgemm/wgmma/hgemm_wgmma_fp16acc_stages_tn.cu
#define WGMMA_FENCE() asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory")
#define WGMMA_M64N32K16_F32F16F16_SS(d0, d1, d2, d3, d4, d5, d6, d7, d8, d9, d10, d11, d12, d13, d14, d15, s0, s1) \
    asm volatile(                                                                                                  \
        "{.reg .pred p; setp.ne.u32 p,0,0; wgmma.mma_async.sync.aligned.m64n32k16.f32.f16.f16 "                    \
        "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15},%16,%17,p,1,1,0,0;}"                              \
        : "=f"(d0),                                                                                                \
          "=f"(d1),                                                                                                \
          "=f"(d2),                                                                                                \
          "=f"(d3),                                                                                                \
          "=f"(d4),                                                                                                \
          "=f"(d5),                                                                                                \
          "=f"(d6),                                                                                                \
          "=f"(d7),                                                                                                \
          "=f"(d8),                                                                                                \
          "=f"(d9),                                                                                                \
          "=f"(d10),                                                                                               \
          "=f"(d11),                                                                                               \
          "=f"(d12),                                                                                               \
          "=f"(d13),                                                                                               \
          "=f"(d14),                                                                                               \
          "=f"(d15)                                                                                                \
        : "l"(s0), "l"(s1)                                                                                         \
        : "memory")
#define FENCE_REGISTERS_16(d0, d1, d2, d3, d4, d5, d6, d7, d8, d9, d10, d11, d12, d13, d14, d15) \
    asm volatile(""                                                                              \
                 : "+f"(d0),                                                                     \
                   "+f"(d1),                                                                     \
                   "+f"(d2),                                                                     \
                   "+f"(d3),                                                                     \
                   "+f"(d4),                                                                     \
                   "+f"(d5),                                                                     \
                   "+f"(d6),                                                                     \
                   "+f"(d7),                                                                     \
                   "+f"(d8),                                                                     \
                   "+f"(d9),                                                                     \
                   "+f"(d10),                                                                    \
                   "+f"(d11),                                                                    \
                   "+f"(d12),                                                                    \
                   "+f"(d13),                                                                    \
                   "+f"(d14),                                                                    \
                   "+f"(d15))
#define FMA_RN_F32(d, s0, s1, s2) asm volatile("fma.rn.f32 %0,%1,%2,%3;" : "=f"(d) : "f"(s0), "f"(s1), "f"(s2))
#define FENCE_PROXY_ASYNC_SHARED_CTA() asm volatile("fence.proxy.async.shared::cta;" ::: "memory")

namespace wgmma_demo {
constexpr int Threads = 128, Blocks = 512;
__device__ __forceinline__ unsigned long long descriptor(const void* p) {
    unsigned long long address = __cvta_generic_to_shared(p);
    return (address >> 4) | (8ull << 16) | (16ull << 32);
}

}  // namespace wgmma_demo

constexpr int Steps = 128, Threads = 128;

// Two independent matrix result slots. Critical dependency is the scalar
// epilogue reading the completed tile, as in a QK-to-softmax pipeline.
__device__ __forceinline__ void issue(float (&c)[16], unsigned long long a, unsigned long long b) {
    WGMMA_FENCE();
    WGMMA_M64N32K16_F32F16F16_SS(c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7], c[8], c[9], c[10], c[11], c[12], c[13], c[14], c[15], a, b);
    WGMMA_COMMIT_GROUP();
}
__device__ __forceinline__ float consume(float (&c)[16], float scalar, float bias) {
    FENCE_REGISTERS_16(c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7], c[8], c[9], c[10], c[11], c[12], c[13], c[14], c[15]);
    float value = __fmaf_rn(c[0], 0.0625f, bias);
#pragma unroll
    for (int j = 0; j < 32; ++j) {
        float next;
        FMA_RN_F32(next, scalar, 0.875f, value);
        scalar = next;
    }
    return scalar;
}
__global__ void matmul_baseline(const float* input, float* output) {
    __shared__ __align__(128) __half a[64 * 16], b[32 * 16];
    int t = threadIdx.x;
    float x = input[2 * blockIdx.x], y = input[2 * blockIdx.x + 1];
    for (int i = t; i < 64 * 16; i += Threads) a[i] = __float2half(x);
    for (int i = t; i < 32 * 16; i += Threads) b[i] = __float2half(y);
    FENCE_PROXY_ASYNC_SHARED_CTA();
    __syncthreads();
    auto da = wgmma_demo::descriptor(a), db = wgmma_demo::descriptor(b);
    float current[16], next[16], scalar = 0;
    {
#pragma unroll 1
        for (int i = 0; i < Steps; ++i) {
            issue(current, da, db);
            WGMMA_WAIT_GROUP(0);
            scalar = consume(current, scalar, y);
        }
    }
    output[blockIdx.x * Threads + t] = scalar;
}

__global__ void matmul_optimized(const float* input, float* output) {
    __shared__ __align__(128) __half a[64 * 16], b[32 * 16];
    int t = threadIdx.x;
    float x = input[2 * blockIdx.x], y = input[2 * blockIdx.x + 1];
    for (int i = t; i < 64 * 16; i += Threads) a[i] = __float2half(x);
    for (int i = t; i < 32 * 16; i += Threads) b[i] = __float2half(y);
    FENCE_PROXY_ASYNC_SHARED_CTA();
    __syncthreads();
    auto da = wgmma_demo::descriptor(a), db = wgmma_demo::descriptor(b);
    float current[16], next[16], scalar = 0;
    {
        issue(current, da, db);
        WGMMA_WAIT_GROUP(0);
#pragma unroll 1
        for (int i = 0; i < Steps; i += 2) {
            issue(next, da, db);
            scalar = consume(current, scalar, y);
            WGMMA_WAIT_GROUP(0);
            if (i + 2 < Steps) {
                issue(current, da, db);
                scalar = consume(next, scalar, y);
                WGMMA_WAIT_GROUP(0);
            } else
                scalar = consume(next, scalar, y);
        }
    }
    output[blockIdx.x * Threads + t] = scalar;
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
    int blocks = 0;
    CUDA_CHECK(cudaDeviceGetAttribute(&blocks, cudaDevAttrMultiProcessorCount, 0));
    auto host = bench::input(blocks * 2);
    std::vector<float> expected(blocks * Threads);
    for (int b = 0; b < blocks; ++b) {
        float scalar = 0, value = std::fma(16 * host[2 * b] * host[2 * b + 1], 0.0625f, host[2 * b + 1]);
        for (int i = 0; i < Steps * 32; ++i) scalar = std::fma(scalar, 0.875f, value);
        for (int t = 0; t < Threads; ++t) expected[b * Threads + t] = scalar;
    }
    bench::DeviceBuffer<float> input(host), output(expected.size());
    bench::compare(
        "wgmma-async-overlap",
        bench::options(argc, argv),
        [&] { matmul_baseline<<<blocks, Threads>>>(input.data(), output.data()); },
        [&] { matmul_optimized<<<blocks, Threads>>>(input.data(), output.data()); },
        output,
        expected,
        1e-5,
        1e-5);
}
