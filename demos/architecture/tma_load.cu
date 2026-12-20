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
#include <cstdint>

// Inline PTX instruction macros.
#define FENCE_PROXY_ASYNC_SHARED_CTA() asm volatile("fence.proxy.async.shared::cta;" ::: "memory")
#define MBARRIER_INIT_SHARED_B64(s0) asm volatile("mbarrier.init.shared.b64 [%0],1;" ::"r"(s0) : "memory")
#define MBARRIER_ARRIVE_EXPECT_TX_SHARED_CTA_B64(s0, imm1) \
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _,[%0],%1;" ::"r"(s0), "n"(imm1) : "memory")
#define CP_ASYNC_BULK_TENSOR_2D_SHARED_CLUSTER_GLOBAL_MBARRIER_COMPLETE_TX_BYTES(s0, s1, s2, s3, s4)                              \
    asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0],[%1,{%2,%3}],[%4];" ::"r"(s0), \
                 "l"(s1),                                                                                                         \
                 "r"(s2),                                                                                                         \
                 "r"(s3),                                                                                                         \
                 "r"(s4)                                                                                                          \
                 : "memory")
#define MBARRIER_TRY_WAIT_PARITY(d, s0) \
    asm volatile("{.reg .pred p; mbarrier.try_wait.parity.shared.b64 p,[%1],0; selp.u32 %0,1,0,p;}" : "=r"(d) : "r"(s0) : "memory")

namespace tma_demo {
constexpr int Width = 4096, Height = 4096, Tile = 64, Threads = 128;
inline void driver_check(CUresult status) {
    if (status != CUDA_SUCCESS) {
        const char* name = nullptr;
        cuGetErrorName(status, &name);
        std::fprintf(stderr, "driver error %s\n", name ? name : "unknown");
        std::exit(EXIT_FAILURE);
    }
}
inline CUtensorMap make_map(float* base) {
    alignas(64) CUtensorMap map{};
    uint64_t dims[] = {Width, Height}, strides[] = {Width * sizeof(float)};
    uint32_t box[] = {Tile, Tile}, steps[] = {1, 1};
    driver_check(cuTensorMapEncodeTiled(&map,
                                        CU_TENSOR_MAP_DATA_TYPE_FLOAT32,
                                        2,
                                        base,
                                        dims,
                                        strides,
                                        box,
                                        steps,
                                        CU_TENSOR_MAP_INTERLEAVE_NONE,
                                        CU_TENSOR_MAP_SWIZZLE_NONE,
                                        CU_TENSOR_MAP_L2_PROMOTION_NONE,
                                        CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE));
    return map;
}
__device__ __forceinline__ unsigned shared_address(void* p) { return static_cast<unsigned>(__cvta_generic_to_shared(p)); }

__device__ __forceinline__ void read_tma(const CUtensorMap* map, float* shared, unsigned long long* barrier, int x, int y) {
    unsigned bar = shared_address(barrier), dst = shared_address(shared);
    MBARRIER_INIT_SHARED_B64(bar);
    FENCE_PROXY_ASYNC_SHARED_CTA();
    MBARRIER_ARRIVE_EXPECT_TX_SHARED_CTA_B64(bar, Tile * Tile * sizeof(float));
    CP_ASYNC_BULK_TENSOR_2D_SHARED_CLUSTER_GLOBAL_MBARRIER_COMPLETE_TX_BYTES(dst, map, x, y, bar);
    unsigned done;
    do {
        MBARRIER_TRY_WAIT_PARITY(done, bar);
    } while (!done);
}
__global__ void copy_tile_baseline(const __grid_constant__ CUtensorMap map, const float* input, float* output) {
    __shared__ __align__(128) float stage[Tile * Tile];
    __shared__ __align__(8) unsigned long long barrier;
    int x = blockIdx.x * Tile, y = blockIdx.y * Tile, t = threadIdx.x;
    {
        for (int i = t; i < Tile * Tile / 4; i += Threads) {
            int row = i / (Tile / 4), col = i % (Tile / 4) * 4;
            reinterpret_cast<float4*>(stage)[i] = reinterpret_cast<const float4*>(input + (y + row) * Width + x + col)[0];
        }
    }
    __syncthreads();
    {
        for (int i = t; i < Tile * Tile / 4; i += Threads) {
            int row = i / (Tile / 4), col = i % (Tile / 4) * 4;
            float4 value = reinterpret_cast<float4*>(stage)[i];
            value.x += 1;
            value.y += 1;
            value.z += 1;
            value.w += 1;
            reinterpret_cast<float4*>(output + (y + row) * Width + x + col)[0] = value;
        }
    }
}
__global__ void copy_tile_optimized(const __grid_constant__ CUtensorMap map, const float* input, float* output) {
    __shared__ __align__(128) float stage[Tile * Tile];
    __shared__ __align__(8) unsigned long long barrier;
    int x = blockIdx.x * Tile, y = blockIdx.y * Tile, t = threadIdx.x;
    {
        if (t == 0) read_tma(&map, stage, &barrier, x, y);
    }
    __syncthreads();
    {
        for (int i = t; i < Tile * Tile / 4; i += Threads) {
            int row = i / (Tile / 4), col = i % (Tile / 4) * 4;
            float4 value = reinterpret_cast<float4*>(stage)[i];
            value.x += 1;
            value.y += 1;
            value.z += 1;
            value.w += 1;
            reinterpret_cast<float4*>(output + (y + row) * Width + x + col)[0] = value;
        }
    }
}
}  // namespace tma_demo
using namespace tma_demo;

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
    const char* id = "tma-load";
    auto host = bench::input(Width * Height), expected = host;
    for (float& x : expected) x += 1;
    bench::DeviceBuffer<float> input(host), output(host.size());
    CUtensorMap map = make_map(input.data());
    dim3 grid(Width / Tile, Height / Tile);
    bench::compare(
        id,
        bench::options(argc, argv),
        [&] { copy_tile_baseline<<<grid, Threads>>>(map, input.data(), output.data()); },
        [&] { copy_tile_optimized<<<grid, Threads>>>(map, input.data(), output.data()); },
        output,
        expected);
    return 0;
}
