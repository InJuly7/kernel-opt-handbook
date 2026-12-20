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

// Baseline: build descriptors on the host, then consume. Optimized: patch descriptors on the device, then consume.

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
#define TENSORMAP_REPLACE_TILE_GLOBAL_ADDRESS_SHARED_CTA_B1024_B64(s0, s1) \
    asm volatile("tensormap.replace.tile.global_address.shared::cta.b1024.b64 [%0], %1;" ::"r"(s0), "l"(s1) : "memory")
#define TENSORMAP_REPLACE_TILE_GLOBAL_DIM_SHARED_CTA_B1024_B32(s0, s1) \
    asm volatile("tensormap.replace.tile.global_dim.shared::cta.b1024.b32 [%0], 1, %1;" ::"r"(s0), "r"(s1) : "memory")
#define TENSORMAP_CP_FENCEPROXY_GLOBAL_SHARED_CTA_TENSORMAP_GENERIC_RELEASE_GPU_SYNC_ALIGNED(s0, s1)                                          \
    asm volatile("tensormap.cp_fenceproxy.global.shared::cta.tensormap::generic.release.gpu.sync.aligned [%0], [%1], 128;" ::"l"(s0), "r"(s1) \
                 : "memory")
#define FENCE_PROXY_TENSORMAP_GENERIC_ACQUIRE_GPU(s0) asm volatile("fence.proxy.tensormap::generic.acquire.gpu [%0], 128;" ::"l"(s0) : "memory")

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
}  // namespace tma_demo

constexpr int Groups = 128, Side = tma_demo::Tile, Area = Side * Side;

CUtensorMap encode(float* data, unsigned rows) {
    alignas(64) CUtensorMap map{};
    uint64_t dims[] = {Side, rows}, stride[] = {Side * sizeof(float)};
    uint32_t box[] = {Side, Side}, step[] = {1, 1};
    tma_demo::driver_check(cuTensorMapEncodeTiled(&map,
                                                  CU_TENSOR_MAP_DATA_TYPE_FLOAT32,
                                                  2,
                                                  data,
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

__global__ void patch_maps(const __grid_constant__ CUtensorMap prototype, float* data, const int* rows, const int* order, CUtensorMap* maps) {
    __shared__ __align__(128) CUtensorMap local;
    int group = blockIdx.x;
    if (threadIdx.x == 0) {
        local = prototype;
        unsigned shared = tma_demo::shared_address(&local);
        unsigned long long address = reinterpret_cast<unsigned long long>(data + order[group] * Area);
        unsigned dimension = rows[group];
        TENSORMAP_REPLACE_TILE_GLOBAL_ADDRESS_SHARED_CTA_B1024_B64(shared, address);
        TENSORMAP_REPLACE_TILE_GLOBAL_DIM_SHARED_CTA_B1024_B32(shared, dimension);
    }
    __syncwarp();
    // Full warp copies the descriptor and publishes it to the TMA proxy.
    unsigned shared = tma_demo::shared_address(&local);
    TENSORMAP_CP_FENCEPROXY_GLOBAL_SHARED_CTA_TENSORMAP_GENERIC_RELEASE_GPU_SYNC_ALIGNED(maps + group, shared);
}

__global__ void consume_maps(const CUtensorMap* maps, float* output) {
    __shared__ __align__(128) float tile[Area];
    __shared__ __align__(8) unsigned long long barrier;
    const CUtensorMap* map = maps + blockIdx.x;
    if (threadIdx.x == 0) {
        FENCE_PROXY_TENSORMAP_GENERIC_ACQUIRE_GPU(map);
        tma_demo::read_tma(map, tile, &barrier, 0, 0);
    }
    __syncthreads();
    for (int i = threadIdx.x; i < Area; i += blockDim.x) output[blockIdx.x * Area + i] = tile[i];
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
    auto input = bench::input(Groups * Area, 14);
    std::vector<int> rows(Groups), order(Groups);
    for (int i = 0; i < Groups; ++i) {
        rows[i] = 1 + (i * 37) % Side;
        order[i] = (i * 19) % Groups;
    }
    auto reference = [&](const std::vector<int>& lengths, const std::vector<int>& permutation) {
        std::vector<float> result(Groups * Area, 0);
        for (int i = 0; i < Groups; ++i)
            for (int j = 0; j < lengths[i] * Side; ++j) result[i * Area + j] = input[permutation[i] * Area + j];
        return result;
    };
    auto expected = reference(rows, order);
    bench::DeviceBuffer<float> data(input), out(expected.size());
    bench::DeviceBuffer<int> drows(rows), dorder(order);
    bench::DeviceBuffer<CUtensorMap> maps(Groups);
    CUtensorMap prototype = encode(data.data(), Side);
    // Metadata is GPU-resident. The conventional host-managed path must read
    // it back, encode each descriptor, then upload the descriptor array.
    alignas(64) CUtensorMap host_maps[Groups];
    auto opt = bench::options(argc, argv);
    auto launch_device = [&] {
        patch_maps<<<Groups, 32>>>(prototype, data.data(), drows.data(), dorder.data(), maps.data());
        consume_maps<<<Groups, 128>>>(maps.data(), out.data());
    };
    if (opt.profile.empty()) {
        // Reuse the same descriptor addresses across different pointer/shape
        // values, exercising the tensor-map proxy acquire/release contract.
        auto upload = [&](const std::vector<int>& lengths, const std::vector<int>& permutation) {
            CUDA_CHECK(cudaMemcpy(drows.data(), lengths.data(), Groups * sizeof(int), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(dorder.data(), permutation.data(), Groups * sizeof(int), cudaMemcpyHostToDevice));
        };
        launch_device();
        CUDA_CHECK(cudaDeviceSynchronize());
        bench::verify(out.download(), expected, "initial descriptors");
        auto other_rows = rows, other_order = order;
        for (int i = 0; i < Groups; ++i) {
            other_rows[i] = Side + 1 - rows[i];
            other_order[i] = (order[i] + 5) % Groups;
        }
        upload(other_rows, other_order);
        launch_device();
        CUDA_CHECK(cudaDeviceSynchronize());
        bench::verify(out.download(), reference(other_rows, other_order), "rewritten descriptors");
        upload(rows, order);
    }
    bench::compare(
        "device-tma-descriptor",
        opt,
        [&] {
            auto actual_rows = drows.download(), actual_order = dorder.download();
            for (int i = 0; i < Groups; ++i) host_maps[i] = encode(data.data() + actual_order[i] * Area, actual_rows[i]);
            CUDA_CHECK(cudaMemcpyAsync(maps.data(), host_maps, sizeof(host_maps), cudaMemcpyHostToDevice));
            consume_maps<<<Groups, 128>>>(maps.data(), out.data());
        },
        launch_device,
        out,
        expected);
}
