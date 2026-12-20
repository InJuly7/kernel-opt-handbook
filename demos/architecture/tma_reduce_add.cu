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
#define CP_REDUCE_ASYNC_BULK_TENSOR_2D_GLOBAL_SHARED_CTA_ADD_TILE_BULK_GROUP(s0, s1, s2, s3)                                                     \
    asm volatile("cp.reduce.async.bulk.tensor.2d.global.shared::cta.add.tile.bulk_group [%0,{%1,%2}],[%3];" ::"l"(s0), "r"(s1), "r"(s2), "r"(s3) \
                 : "memory")
// LeetCUDA: song/hopper_SM90/33_async_proxy_fence.cu
#define CP_ASYNC_BULK_COMMIT_GROUP() asm volatile("cp.async.bulk.commit_group;\n" ::: "memory")
// LeetCUDA: kernels/flash-attn/utils/utils.h (adapted)
#define CP_ASYNC_BULK_WAIT_GROUP(n) asm volatile("cp.async.bulk.wait_group %0;" ::"n"(n) : "memory")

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
__device__ __forceinline__ unsigned shared_address(void* p) { return static_cast<unsigned>(__cvta_generic_to_shared(p)); }

}  // namespace tma_demo

constexpr int Side = 1024, Tile = 64, Threads = 128, Splits = 16;
constexpr int Tiles = Side / Tile;

CUtensorMap encode(float* output) {
    alignas(64) CUtensorMap map{};
    uint64_t dims[] = {Side, Side}, stride[] = {Side * sizeof(float)};
    uint32_t box[] = {Tile, Tile}, step[] = {1, 1};
    tma_demo::driver_check(cuTensorMapEncodeTiled(&map,
                                                  CU_TENSOR_MAP_DATA_TYPE_FLOAT32,
                                                  2,
                                                  output,
                                                  dims,
                                                  stride,
                                                  box,
                                                  step,
                                                  CU_TENSOR_MAP_INTERLEAVE_NONE,
                                                  CU_TENSOR_MAP_SWIZZLE_NONE,
                                                  CU_TENSOR_MAP_L2_PROMOTION_NONE,
                                                  CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE));
    return map;
}

__global__ void reduce_tiles_baseline(const __grid_constant__ CUtensorMap map, const float* partial, float* output) {
    __shared__ __align__(128) float stage[Tile * Tile];
    int x = blockIdx.x * Tile, y = blockIdx.y * Tile, split = blockIdx.z;
    int tile = blockIdx.y * Tiles + blockIdx.x;
    float seed = partial[split * Tiles * Tiles + tile];
    for (int i = threadIdx.x; i < Tile * Tile; i += Threads) stage[i] = seed + float(i % 7);
    __syncthreads();
    {
        for (int i = threadIdx.x; i < Tile * Tile; i += Threads) atomicAdd(output + (y + i / Tile) * Side + x + i % Tile, stage[i]);
    }
}

__global__ void reduce_tiles_optimized(const __grid_constant__ CUtensorMap map, const float* partial, float* output) {
    __shared__ __align__(128) float stage[Tile * Tile];
    int x = blockIdx.x * Tile, y = blockIdx.y * Tile, split = blockIdx.z;
    int tile = blockIdx.y * Tiles + blockIdx.x;
    float seed = partial[split * Tiles * Tiles + tile];
    for (int i = threadIdx.x; i < Tile * Tile; i += Threads) stage[i] = seed + float(i % 7);
    __syncthreads();
    {
        // TMA consumes shared memory in the async proxy.
        FENCE_PROXY_ASYNC_SHARED_CTA();
        __syncthreads();
        if (threadIdx.x == 0) {
            unsigned shared = tma_demo::shared_address(stage);
            CP_REDUCE_ASYNC_BULK_TENSOR_2D_GLOBAL_SHARED_CTA_ADD_TILE_BULK_GROUP(&map, x, y, shared);
            CP_ASYNC_BULK_COMMIT_GROUP();
            CP_ASYNC_BULK_WAIT_GROUP(0);
        }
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
    std::vector<float> seed(Splits * Tiles * Tiles), expected(Side * Side);
    for (int s = 0; s < Splits; ++s)
        for (int t = 0; t < Tiles * Tiles; ++t) seed[s * Tiles * Tiles + t] = float((s * 3 + t) % 13);
    for (int y = 0; y < Side; ++y)
        for (int x = 0; x < Side; ++x) {
            int tile = y / Tile * Tiles + x / Tile, i = (y % Tile) * Tile + x % Tile;
            for (int s = 0; s < Splits; ++s) expected[y * Side + x] += seed[s * Tiles * Tiles + tile] + float(i % 7);
        }
    bench::DeviceBuffer<float> partial(seed), out(expected.size());
    CUtensorMap map = encode(out.data());
    dim3 grid(Tiles, Tiles, Splits);
    bench::compare(
        "tma-reduce-add",
        bench::options(argc, argv),
        [&] {
            out.clear();
            reduce_tiles_baseline<<<grid, Threads>>>(map, partial.data(), out.data());
        },
        [&] {
            out.clear();
            reduce_tiles_optimized<<<grid, Threads>>>(map, partial.data(), out.data());
        },
        [&](const char* variant) { bench::verify(out.download(), expected, variant); });
}
