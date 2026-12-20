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
#include <cooperative_groups.h>

// Inline PTX instruction macros.
#define MBARRIER_INIT_SHARED_CTA_B64(s0) asm volatile("mbarrier.init.shared::cta.b64 [%0],1;" ::"r"(s0) : "memory")
#define FENCE_MBARRIER_INIT_RELEASE_CLUSTER() asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory")
#define FENCE_PROXY_ASYNC_SHARED_CTA() asm volatile("fence.proxy.async.shared::cta;" ::: "memory")
#define TCGEN05_ALLOC_CTA_GROUP_1_SYNC_ALIGNED_SHARED_CTA_B32(s0) \
    asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0],32;" ::"r"(s0) : "memory")
#define TCGEN05_RELINQUISH_ALLOC_PERMIT_CTA_GROUP_1_SYNC_ALIGNED() \
    asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;" ::: "memory")
#define TCGEN05_MMA_CTA_GROUP_1_KIND_F16(s0, s1, s2, s3, s4, s5)                                                                    \
    asm volatile("{.reg .pred p; setp.ne.u32 p,%4,0; tcgen05.mma.cta_group::1.kind::f16 [%0],%1,%2,%3,{%5,%5,%5,%5},p;}" ::"r"(s0), \
                 "l"(s1),                                                                                                           \
                 "l"(s2),                                                                                                           \
                 "r"(s3),                                                                                                           \
                 "r"(s4),                                                                                                           \
                 "r"(s5)                                                                                                            \
                 : "memory")
#define TCGEN05_COMMIT_CTA_GROUP_1_MBARRIER_ARRIVE_ONE_B64(s0) \
    asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.b64 [%0];" ::"r"(s0) : "memory")
#define MBARRIER_TRY_WAIT_PARITY(d, s0)                                                                                  \
    asm volatile("{.reg .pred p; mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p,[%1],0; selp.u32 %0,1,0,p;}" \
                 : "=r"(d)                                                                                               \
                 : "r"(s0)                                                                                               \
                 : "memory")
#define TCGEN05_FENCE_AFTER_THREAD_SYNC() asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory")
#define TCGEN05_LD_SYNC_ALIGNED_32X32B_X1_B32(d, s0) asm volatile("tcgen05.ld.sync.aligned.32x32b.x1.b32 {%0},[%1];" : "=r"(d) : "r"(s0) : "memory")
#define TCGEN05_WAIT_LD_SYNC_ALIGNED() asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory")
#define TCGEN05_FENCE_BEFORE_THREAD_SYNC() asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory")
#define TCGEN05_DEALLOC_CTA_GROUP_1_SYNC_ALIGNED_B32(s0) asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0,32;" ::"r"(s0) : "memory")
#define TCGEN05_ALLOC_CTA_GROUP_2_SYNC_ALIGNED_SHARED_CTA_B32(s0) \
    asm volatile("tcgen05.alloc.cta_group::2.sync.aligned.shared::cta.b32 [%0],32;" ::"r"(s0) : "memory")
#define TCGEN05_RELINQUISH_ALLOC_PERMIT_CTA_GROUP_2_SYNC_ALIGNED() \
    asm volatile("tcgen05.relinquish_alloc_permit.cta_group::2.sync.aligned;" ::: "memory")
#define TCGEN05_MMA_CTA_GROUP_2_KIND_F16(s0, s1, s2, s3, s4, s5)                                                                                \
    asm volatile("{.reg .pred p; setp.ne.u32 p,%4,0; tcgen05.mma.cta_group::2.kind::f16 [%0],%1,%2,%3,{%5,%5,%5,%5,%5,%5,%5,%5},p;}" ::"r"(s0), \
                 "l"(s1),                                                                                                                       \
                 "l"(s2),                                                                                                                       \
                 "r"(s3),                                                                                                                       \
                 "r"(s4),                                                                                                                       \
                 "r"(s5)                                                                                                                        \
                 : "memory")
#define TCGEN05_COMMIT_CTA_GROUP_2_MBARRIER_ARRIVE_ONE_SHARED_CLUSTER_MULTICAST_CLUSTER_B64(s0, s1) \
    asm volatile("tcgen05.commit.cta_group::2.mbarrier::arrive::one.shared::cluster.multicast::cluster.b64 [%0],%1;" ::"r"(s0), "h"(s1) : "memory")
#define TCGEN05_DEALLOC_CTA_GROUP_2_SYNC_ALIGNED_B32(s0) asm volatile("tcgen05.dealloc.cta_group::2.sync.aligned.b32 %0,32;" ::"r"(s0) : "memory")

namespace cg = cooperative_groups;

constexpr int Blocks = 312, Threads = 128, K = 16, N = 16, Steps = 32;

__device__ unsigned smem_addr(void* p) { return static_cast<unsigned>(__cvta_generic_to_shared(p)); }
__device__ unsigned long long descriptor(void* ptr) { return (__cvta_generic_to_shared(ptr) >> 4) | (8ull << 16) | (16ull << 32) | (1ull << 46); }

__global__ void __cluster_dims__(2, 1, 1) multiply_baseline(const float* params, float* output) {
    __shared__ __align__(128) __half a[128 * K], b[N * K];
    __shared__ __align__(8) unsigned long long barrier;
    __shared__ unsigned base;
    auto cluster = cg::this_cluster();
    int rank = cluster.block_rank(), t = threadIdx.x;
    float av = params[blockIdx.x], bv = params[Blocks + blockIdx.x / 2];
    for (int i = t; i < 128 * K; i += Threads) a[i] = __float2half(av);
    for (int i = t; i < N * K; i += Threads) b[i] = __float2half(bv);
    auto bar = smem_addr(&barrier);
    if (t == 0) {
        MBARRIER_INIT_SHARED_CTA_B64(bar);
        FENCE_MBARRIER_INIT_RELEASE_CLUSTER();
    }
    FENCE_PROXY_ASYNC_SHARED_CTA();
    if (t < 32) {
        unsigned addr = smem_addr(&base);
        {
            TCGEN05_ALLOC_CTA_GROUP_1_SYNC_ALIGNED_SHARED_CTA_B32(addr);
            TCGEN05_RELINQUISH_ALLOC_PERMIT_CTA_GROUP_1_SYNC_ALIGNED();
        }
    }
    cluster.sync();
    if (t == 0 && (!false || rank == 0)) {
        auto da = descriptor(a), db = descriptor(b);
        unsigned idesc = (8u) << 24 | (unsigned(N / 8) << 17) | (1u << 4);
        for (int step = 0; step < Steps; ++step) {
            unsigned accumulate = step != 0;
            { TCGEN05_MMA_CTA_GROUP_1_KIND_F16(base, da, db, idesc, accumulate, 0u); }
        }
        TCGEN05_COMMIT_CTA_GROUP_1_MBARRIER_ARRIVE_ONE_B64(bar);
    }
    unsigned done;
    do {
        MBARRIER_TRY_WAIT_PARITY(done, bar);
    } while (!done);
    TCGEN05_FENCE_AFTER_THREAD_SYNC();
    for (int n = 0; n < N; ++n) {
        unsigned addr = base + ((t / 32) * 32u << 16) + n, bits;
        TCGEN05_LD_SYNC_ALIGNED_32X32B_X1_B32(bits, addr);
        TCGEN05_WAIT_LD_SYNC_ALIGNED();
        output[(blockIdx.x * Threads + t) * N + n] = __uint_as_float(bits);
    }
    TCGEN05_FENCE_BEFORE_THREAD_SYNC();
    cluster.sync();
    if (t < 32) {
        TCGEN05_DEALLOC_CTA_GROUP_1_SYNC_ALIGNED_B32(base);
    }
}

__global__ void __cluster_dims__(2, 1, 1) multiply_optimized(const float* params, float* output) {
    __shared__ __align__(128) __half a[128 * K], b[N * K];
    __shared__ __align__(8) unsigned long long barrier;
    __shared__ unsigned base;
    auto cluster = cg::this_cluster();
    int rank = cluster.block_rank(), t = threadIdx.x;
    float av = params[blockIdx.x], bv = params[Blocks + blockIdx.x / 2];
    for (int i = t; i < 128 * K; i += Threads) a[i] = __float2half(av);
    for (int i = t; i < N * K; i += Threads) b[i] = __float2half(bv);
    auto bar = smem_addr(&barrier);
    if (t == 0) {
        MBARRIER_INIT_SHARED_CTA_B64(bar);
        FENCE_MBARRIER_INIT_RELEASE_CLUSTER();
    }
    FENCE_PROXY_ASYNC_SHARED_CTA();
    if (t < 32) {
        unsigned addr = smem_addr(&base);
        {
            TCGEN05_ALLOC_CTA_GROUP_2_SYNC_ALIGNED_SHARED_CTA_B32(addr);
            TCGEN05_RELINQUISH_ALLOC_PERMIT_CTA_GROUP_2_SYNC_ALIGNED();
        }
    }
    cluster.sync();
    if (t == 0 && (!true || rank == 0)) {
        auto da = descriptor(a), db = descriptor(b);
        unsigned idesc = (16u) << 24 | (unsigned(N / 8) << 17) | (1u << 4);
        for (int step = 0; step < Steps; ++step) {
            unsigned accumulate = step != 0;
            { TCGEN05_MMA_CTA_GROUP_2_KIND_F16(base, da, db, idesc, accumulate, 0u); }
        }
        {
            uint16_t mask = 3;
            TCGEN05_COMMIT_CTA_GROUP_2_MBARRIER_ARRIVE_ONE_SHARED_CLUSTER_MULTICAST_CLUSTER_B64(bar, mask);
        }
    }
    unsigned done;
    do {
        MBARRIER_TRY_WAIT_PARITY(done, bar);
    } while (!done);
    TCGEN05_FENCE_AFTER_THREAD_SYNC();
    for (int n = 0; n < N; ++n) {
        unsigned addr = base + ((t / 32) * 32u << 16) + n, bits;
        TCGEN05_LD_SYNC_ALIGNED_32X32B_X1_B32(bits, addr);
        TCGEN05_WAIT_LD_SYNC_ALIGNED();
        output[(blockIdx.x * Threads + t) * N + n] = __uint_as_float(bits);
    }
    TCGEN05_FENCE_BEFORE_THREAD_SYNC();
    cluster.sync();
    if (t < 32) {
        TCGEN05_DEALLOC_CTA_GROUP_2_SYNC_ALIGNED_B32(base);
    }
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
    auto params = bench::input(Blocks + Blocks / 2, 31);
    std::vector<float> expected(Blocks * Threads * N);
    for (int i = 0; i < Blocks; ++i) {
        float dot = params[i] * params[Blocks + i / 2] * K * Steps;
        for (int t = 0; t < Threads * N; ++t) expected[i * Threads * N + t] = dot;
    }
    bench::DeviceBuffer<float> input(params), out(expected.size());
    bench::compare(
        "tcgen05-two-cta-umma",
        bench::options(argc, argv),
        [&] { multiply_baseline<<<Blocks, Threads>>>(input.data(), out.data()); },
        [&] { multiply_optimized<<<Blocks, Threads>>>(input.data(), out.data()); },
        out,
        expected);
}
