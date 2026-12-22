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
#include <cuda.h>

// Inline PTX instruction macros.
#define MBARRIER_ARRIVE_EXPECT_TX_SHARED_CTA_B64(s0, imm1) \
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _,[%0],%1;" ::"r"(s0), "n"(imm1) : "memory")
#define CP_ASYNC_BULK_TENSOR_2D_SHARED_CLUSTER_GLOBAL_MBARRIER_COMPLETE_TX_BYTES(s0, s1, s2, s3)                                                  \
    asm volatile(                                                                                                                                 \
        "cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0],[%1,{0,%2}],[%3];" ::"r"(s0), "l"(s1), "r"(s2), "r"(s3) \
        : "memory")
#define MBARRIER_TRY_WAIT_PARITY(d, s0, s1) \
    asm volatile("{.reg .pred p; mbarrier.try_wait.parity.shared.b64 p,[%1],%2;selp.u32 %0,1,0,p;}" : "=r"(d) : "r"(s0), "r"(s1) : "memory")
#define MBARRIER_INIT_SHARED_B64(s0) asm volatile("mbarrier.init.shared.b64 [%0],1;" ::"r"(s0) : "memory")
#define FENCE_PROXY_ASYNC_SHARED_CTA() asm volatile("fence.proxy.async.shared::cta;" ::: "memory")
#define BAR_SYNC(s0) asm volatile("bar.sync %0,128;" ::"r"(s0) : "memory")
#define BAR_ARRIVE(s0) asm volatile("bar.arrive %0,128;" ::"r"(s0) : "memory")

constexpr int Blocks = 512, Threads = 128, Consumers = 96, Tiles = 64, Width = 128, Height = 3;
constexpr int Tile = Width * Height;

__device__ unsigned address(void* p) { return static_cast<unsigned>(__cvta_generic_to_shared(p)); }
__device__ void issue(const CUtensorMap* map, float* stage, unsigned long long* barrier, int y) {
    unsigned bar = address(barrier), dst = address(stage);
    MBARRIER_ARRIVE_EXPECT_TX_SHARED_CTA_B64(bar, Tile * sizeof(float));
    CP_ASYNC_BULK_TENSOR_2D_SHARED_CLUSTER_GLOBAL_MBARRIER_COMPLETE_TX_BYTES(dst, map, y, bar);
}
__device__ void wait(unsigned long long* barrier, int parity) {
    unsigned bar = address(barrier), done;
    do {
        MBARRIER_TRY_WAIT_PARITY(done, bar, parity);
    } while (!done);
}
__device__ float compute(float4 value, float sum) {
    float product = value.x * value.y + value.z * value.w;
#pragma unroll
    for (int j = 0; j < 32; ++j) sum = __fmaf_rn(sum, 0.984375f, product);
    return sum;
}

__global__ void pipeline_baseline(const __grid_constant__ CUtensorMap map, float* output) {
    __shared__ __align__(128) float stage[2][Tile];
    __shared__ __align__(8) unsigned long long barrier[2];
    int t = threadIdx.x, base = blockIdx.x * Tiles * Height;
    if (t == 0) {
        MBARRIER_INIT_SHARED_B64(address(&barrier[0]));
        MBARRIER_INIT_SHARED_B64(address(&barrier[1]));
        FENCE_PROXY_ASYNC_SHARED_CTA();
    }
    __syncthreads();
    float sum = 0;
    {
        for (int tile = 0; tile < Tiles; ++tile) {
            if (t == 0) {
                issue(&map, stage[0], &barrier[0], base + tile * Height);
                wait(&barrier[0], tile & 1);
            }
            __syncthreads();
            if (t >= 32) sum = compute(reinterpret_cast<float4*>(stage[0])[t - 32], sum);
            __syncthreads();
        }
    }
    if (t >= 32) output[blockIdx.x * Consumers + t - 32] = sum;
}

__global__ void pipeline_optimized(const __grid_constant__ CUtensorMap map, float* output) {
    __shared__ __align__(128) float stage[2][Tile];
    __shared__ __align__(8) unsigned long long barrier[2];
    int t = threadIdx.x, base = blockIdx.x * Tiles * Height;
    if (t == 0) {
        MBARRIER_INIT_SHARED_B64(address(&barrier[0]));
        MBARRIER_INIT_SHARED_B64(address(&barrier[1]));
        FENCE_PROXY_ASYNC_SHARED_CTA();
    }
    __syncthreads();
    float sum = 0;
    if (t < 32) {
        for (int tile = 0; tile < Tiles; ++tile) {
            unsigned slot = tile & 1, id = 1 + slot;
            if (tile >= 2) BAR_SYNC(id);
            if (t == 0) issue(&map, stage[slot], &barrier[slot], base + tile * Height);
        }
    } else {
        for (int tile = 0; tile < Tiles; ++tile) {
            unsigned slot = tile & 1, id = 1 + slot;
            wait(&barrier[slot], (tile / 2) & 1);
            sum = compute(reinterpret_cast<float4*>(stage[slot])[t - 32], sum);
            if (tile + 2 < Tiles) BAR_ARRIVE(id);
        }
    }
    if (t >= 32) output[blockIdx.x * Consumers + t - 32] = sum;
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
    auto host = bench::input(Blocks * Tiles * Tile);
    std::vector<float> expected(Blocks * Consumers, 0);
    for (int b = 0; b < Blocks; ++b)
        for (int t = 0; t < Consumers; ++t)
            for (int tile = 0; tile < Tiles; ++tile) {
                int i = (b * Tiles + tile) * Tile + t * 4;
                float product = host[i] * host[i + 1] + host[i + 2] * host[i + 3];
                for (int j = 0; j < 32; ++j) expected[b * Consumers + t] = std::fma(expected[b * Consumers + t], 0.984375f, product);
            }
    bench::DeviceBuffer<float> input(host), output(expected.size());
    alignas(64) CUtensorMap map{};
    uint64_t dims[] = {Width, Blocks * Tiles * Height}, stride[] = {Width * sizeof(float)};
    uint32_t box[] = {Width, Height}, steps[] = {1, 1};
    CUresult status = cuTensorMapEncodeTiled(&map,
                                             CU_TENSOR_MAP_DATA_TYPE_FLOAT32,
                                             2,
                                             input.data(),
                                             dims,
                                             stride,
                                             box,
                                             steps,
                                             CU_TENSOR_MAP_INTERLEAVE_NONE,
                                             CU_TENSOR_MAP_SWIZZLE_NONE,
                                             CU_TENSOR_MAP_L2_PROMOTION_NONE,
                                             CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    if (status != CUDA_SUCCESS) {
        std::fprintf(stderr, "tensor map error %d\n", int(status));
        return 2;
    }
    bench::compare(
        "warp-specialization",
        bench::options(argc, argv),
        [&] { pipeline_baseline<<<Blocks, Threads>>>(map, output.data()); },
        [&] { pipeline_optimized<<<Blocks, Threads>>>(map, output.data()); },
        output,
        expected,
        1e-5,
        1e-5);
}
