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
#define FENCE_REGISTERS_4(d0, d1, d2, d3) asm volatile("" : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3))
// LeetCUDA: kernels/hgemm/wgmma/hgemm_wgmma_fp16acc_stages_tn.cu
#define WGMMA_FENCE() asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory")
#define WGMMA_M64N8K16_F32F16F16_SS(d0, d1, d2, d3, s0, s1)                                                                            \
    asm volatile("{.reg .pred p; setp.ne.u32 p,1,0; wgmma.mma_async.sync.aligned.m64n8k16.f32.f16.f16 {%0,%1,%2,%3},%4,%5,p,1,1,0,0;}" \
                 : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)                                                                              \
                 : "l"(s0), "l"(s1)                                                                                                    \
                 : "memory")
// LeetCUDA: kernels/hgemm/wgmma/hgemm_wgmma_fp16acc_stages_tn.cu
#define WGMMA_COMMIT_GROUP() asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory")
// LeetCUDA: kernels/hgemm/wgmma/hgemm_wgmma_fp16acc_stages_tn.cu
#define WGMMA_WAIT_GROUP(n) asm volatile("wgmma.wait_group.sync.aligned %0;\n" : : "n"(n) : "memory")
#define FENCE_PROXY_ASYNC_SHARED_CTA() asm volatile("fence.proxy.async.shared::cta;" ::: "memory")

namespace wgmma_demo {
constexpr int Threads = 128, Blocks = 512;
__device__ __forceinline__ unsigned long long descriptor(const void* p) {
    unsigned long long address = __cvta_generic_to_shared(p);
    return (address >> 4) | (8ull << 16) | (16ull << 32);
}
__device__ __forceinline__ void fence(float& c0, float& c1, float& c2, float& c3) {
    FENCE_REGISTERS_4(c0, c1, c2, c3);
    WGMMA_FENCE();
}
__device__ __forceinline__ void ss(float& d0, float& d1, float& d2, float& d3, unsigned long long a, unsigned long long b) {
    WGMMA_M64N8K16_F32F16F16_SS(d0, d1, d2, d3, a, b);
}

}  // namespace wgmma_demo

constexpr int Blocks = 312, Threads = 256, Stages = 4, Rounds = 128;

__global__ void descriptor_work_baseline(const float* values, float* output) {
    __shared__ __align__(128) __half a[2][Stages][64 * 16], b[Stages][8 * 16];
    int tid = threadIdx.x, group = tid / 128;
    for (int i = tid; i < 2 * Stages * 64 * 16; i += Threads) {
        int wg = i / (Stages * 64 * 16), s = i / (64 * 16) % Stages;
        reinterpret_cast<__half*>(a)[i] = __float2half(values[(blockIdx.x * 3 + wg) * Stages + s]);
    }
    for (int i = tid; i < Stages * 8 * 16; i += Threads) {
        int s = i / (8 * 16);
        reinterpret_cast<__half*>(b)[i] = __float2half(values[(blockIdx.x * 3 + 2) * Stages + s]);
    }
    FENCE_PROXY_ASYNC_SHARED_CTA();
    __syncthreads();

    auto da = wgmma_demo::descriptor(a[group][0]);
    auto db = wgmma_demo::descriptor(b[0]);
    unsigned alo = static_cast<unsigned>(da), blo = static_cast<unsigned>(db);

    float c[4] = {};
    wgmma_demo::fence(c[0], c[1], c[2], c[3]);
#pragma unroll 1
    for (int r = 0; r < Rounds; ++r) {
        unsigned stage = (r + (blockIdx.x & 3)) & 3;
        unsigned long long ad = (da & 0xffffffff00000000ull) | (alo + stage * (64 * 16 * sizeof(__half) / 16));
        unsigned long long bd = (db & 0xffffffff00000000ull) | (blo + stage * (8 * 16 * sizeof(__half) / 16));
        wgmma_demo::ss(c[0], c[1], c[2], c[3], ad, bd);
        if ((r & 3) == 3) {
            WGMMA_COMMIT_GROUP();
            WGMMA_WAIT_GROUP(0);
        }
    }
    FENCE_REGISTERS_4(c[0], c[1], c[2], c[3]);
    for (int i = 0; i < 4; ++i) output[(blockIdx.x * Threads + tid) * 4 + i] = c[i];
}

__global__ void descriptor_work_optimized(const float* values, float* output) {
    __shared__ __align__(128) __half a[2][Stages][64 * 16], b[Stages][8 * 16];
    int tid = threadIdx.x, group = tid / 128;
    for (int i = tid; i < 2 * Stages * 64 * 16; i += Threads) {
        int wg = i / (Stages * 64 * 16), s = i / (64 * 16) % Stages;
        reinterpret_cast<__half*>(a)[i] = __float2half(values[(blockIdx.x * 3 + wg) * Stages + s]);
    }
    for (int i = tid; i < Stages * 8 * 16; i += Threads) {
        int s = i / (8 * 16);
        reinterpret_cast<__half*>(b)[i] = __float2half(values[(blockIdx.x * 3 + 2) * Stages + s]);
    }
    FENCE_PROXY_ASYNC_SHARED_CTA();
    __syncthreads();
    group = __shfl_sync(0xffffffff, group, 0);
    auto da = wgmma_demo::descriptor(a[group][0]);
    auto db = wgmma_demo::descriptor(b[0]);
    unsigned alo = static_cast<unsigned>(da), blo = static_cast<unsigned>(db);
    {
        alo = __shfl_sync(0xffffffff, alo, 0);
        blo = __shfl_sync(0xffffffff, blo, 0);
    }
    float c[4] = {};
    wgmma_demo::fence(c[0], c[1], c[2], c[3]);
#pragma unroll 1
    for (int r = 0; r < Rounds; ++r) {
        unsigned stage = (r + (blockIdx.x & 3)) & 3;
        unsigned long long ad = (da & 0xffffffff00000000ull) | (alo + stage * (64 * 16 * sizeof(__half) / 16));
        unsigned long long bd = (db & 0xffffffff00000000ull) | (blo + stage * (8 * 16 * sizeof(__half) / 16));
        wgmma_demo::ss(c[0], c[1], c[2], c[3], ad, bd);
        if ((r & 3) == 3) {
            WGMMA_COMMIT_GROUP();
            WGMMA_WAIT_GROUP(0);
        }
    }
    FENCE_REGISTERS_4(c[0], c[1], c[2], c[3]);
    for (int i = 0; i < 4; ++i) output[(blockIdx.x * Threads + tid) * 4 + i] = c[i];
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
    auto values = bench::input(Blocks * 3 * Stages, 31);
    std::vector<float> expected(Blocks * Threads * 4);
    for (int b = 0; b < Blocks; ++b)
        for (int wg = 0; wg < 2; ++wg) {
            float sum = 0;
            for (int r = 0; r < Rounds; ++r) {
                int s = (r + (b & 3)) & 3;
                sum += 16 * values[(b * 3 + wg) * Stages + s] * values[(b * 3 + 2) * Stages + s];
            }
            for (int t = wg * 128; t < (wg + 1) * 128; ++t)
                for (int i = 0; i < 4; ++i) expected[(b * Threads + t) * 4 + i] = sum;
        }
    bench::DeviceBuffer<float> data(values), out(expected.size());
    bench::compare(
        "warp-uniform-registers",
        bench::options(argc, argv),
        [&] { descriptor_work_baseline<<<Blocks, Threads>>>(data.data(), out.data()); },
        [&] { descriptor_work_optimized<<<Blocks, Threads>>>(data.data(), out.data()); },
        out,
        expected);
}
