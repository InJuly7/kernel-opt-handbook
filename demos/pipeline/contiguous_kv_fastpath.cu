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
#define MBARRIER_TRY_WAIT_PARITY(d, s0) \
    asm volatile("{.reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p,[%1],0; selp.u32 %0,1,0,p;}" : "=r"(d) : "r"(s0) : "memory")
#define MBARRIER_INIT_SHARED_CTA_B64(s0) asm volatile("mbarrier.init.shared::cta.b64 [%0],1;" ::"r"(s0) : "memory")
#define FENCE_PROXY_ASYNC_SHARED_CTA() asm volatile("fence.proxy.async.shared::cta;" ::: "memory")
#define MBARRIER_ARRIVE_EXPECT_TX_SHARED_CTA_B64(s0, imm1) \
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _,[%0],%1;" ::"r"(s0), "n"(imm1) : "memory")
#define CP_ASYNC_BULK_SHARED_CLUSTER_GLOBAL_MBARRIER_COMPLETE_TX_BYTES(s0, s1, imm2, s3)                                                       \
    asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0],[%1],%2,[%3];" ::"r"(s0), "l"(s1), "n"(imm2), "r"(s3) \
                 : "memory")
// LeetCUDA: kernels/flash-attn/utils/utils.h (adapted)
#define CP_ASYNC_CG(dst, src, bytes) asm volatile("cp.async.cg.shared::cta.global [%0],[%1], %2;" ::"r"(dst), "l"(src), "n"(bytes) : "memory")
// LeetCUDA: kernels/flash-attn/utils/utils.h (adapted)
#define CP_ASYNC_COMMIT_GROUP() asm volatile("cp.async.commit_group;" ::: "memory")
// LeetCUDA: kernels/flash-attn/utils/utils.h (adapted)
#define CP_ASYNC_WAIT_GROUP(n) asm volatile("cp.async.wait_group %0;" ::"n"(n) : "memory")

constexpr int Groups = 2048, Rows = 1 << 16, Tokens = 32, Width = 512, Threads = 128;
constexpr int VectorsPerRow = Width / 4, TileVectors = Tokens * VectorsPerRow;

__device__ void wait_tx(unsigned barrier) {
    unsigned done;
    do {
        MBARRIER_TRY_WAIT_PARITY(done, barrier);
    } while (!done);
}

__global__ void gather_baseline(const float4* kv, const int* indices, float* output) {
    extern __shared__ __align__(128) float4 stage[];
    __shared__ int row_ids[Tokens];
    __shared__ int contiguous;
    __shared__ __align__(8) unsigned long long ready;
    int t = threadIdx.x;
    if (t < Tokens) row_ids[t] = indices[blockIdx.x * Tokens + t];
    __syncthreads();
    if (t < 32) {
        bool ordered = row_ids[t] == row_ids[0] + t;
        int all = __all_sync(0xffffffffu, ordered);
        if (t == 0) contiguous = all;
    }
    __syncthreads();
    if (false && contiguous) {
        if (t == 0) {
            unsigned bar = static_cast<unsigned>(__cvta_generic_to_shared(&ready));
            unsigned dst = static_cast<unsigned>(__cvta_generic_to_shared(stage));
            MBARRIER_INIT_SHARED_CTA_B64(bar);
            FENCE_PROXY_ASYNC_SHARED_CTA();
            MBARRIER_ARRIVE_EXPECT_TX_SHARED_CTA_B64(bar, (TileVectors * sizeof(float4)));
            CP_ASYNC_BULK_SHARED_CLUSTER_GLOBAL_MBARRIER_COMPLETE_TX_BYTES(dst, kv + row_ids[0] * VectorsPerRow, (TileVectors * sizeof(float4)), bar);
            wait_tx(bar);
        }
    } else {
        for (int i = t; i < TileVectors; i += Threads) {
            unsigned addr = static_cast<unsigned>(__cvta_generic_to_shared(stage + i));
            const float4* src = kv + row_ids[i / VectorsPerRow] * VectorsPerRow + i % VectorsPerRow;
            CP_ASYNC_CG(addr, src, 16);
        }
        CP_ASYNC_COMMIT_GROUP();
        CP_ASYNC_WAIT_GROUP(0);
    }
    __syncthreads();
    float sum = 0;
    for (int i = (t + 1) % Threads; i < TileVectors; i += Threads) {
        float4 v = stage[i];
        sum += v.x + v.y + v.z + v.w;
    }
    output[blockIdx.x * Threads + t] = sum;
}

__global__ void gather_optimized(const float4* kv, const int* indices, float* output) {
    extern __shared__ __align__(128) float4 stage[];
    __shared__ int row_ids[Tokens];
    __shared__ int contiguous;
    __shared__ __align__(8) unsigned long long ready;
    int t = threadIdx.x;
    if (t < Tokens) row_ids[t] = indices[blockIdx.x * Tokens + t];
    __syncthreads();
    if (t < 32) {
        bool ordered = row_ids[t] == row_ids[0] + t;
        int all = __all_sync(0xffffffffu, ordered);
        if (t == 0) contiguous = all;
    }
    __syncthreads();
    if (true && contiguous) {
        if (t == 0) {
            unsigned bar = static_cast<unsigned>(__cvta_generic_to_shared(&ready));
            unsigned dst = static_cast<unsigned>(__cvta_generic_to_shared(stage));
            MBARRIER_INIT_SHARED_CTA_B64(bar);
            FENCE_PROXY_ASYNC_SHARED_CTA();
            MBARRIER_ARRIVE_EXPECT_TX_SHARED_CTA_B64(bar, (TileVectors * sizeof(float4)));
            CP_ASYNC_BULK_SHARED_CLUSTER_GLOBAL_MBARRIER_COMPLETE_TX_BYTES(dst, kv + row_ids[0] * VectorsPerRow, (TileVectors * sizeof(float4)), bar);
            wait_tx(bar);
        }
    } else {
        for (int i = t; i < TileVectors; i += Threads) {
            unsigned addr = static_cast<unsigned>(__cvta_generic_to_shared(stage + i));
            const float4* src = kv + row_ids[i / VectorsPerRow] * VectorsPerRow + i % VectorsPerRow;
            CP_ASYNC_CG(addr, src, 16);
        }
        CP_ASYNC_COMMIT_GROUP();
        CP_ASYNC_WAIT_GROUP(0);
    }
    __syncthreads();
    float sum = 0;
    for (int i = (t + 1) % Threads; i < TileVectors; i += Threads) {
        float4 v = stage[i];
        sum += v.x + v.y + v.z + v.w;
    }
    output[blockIdx.x * Threads + t] = sum;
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
    auto input = bench::input(size_t(Rows) * Width, 29);
    std::vector<int> lists(Groups * Tokens);
    std::vector<float> expected(Groups * Threads);
    for (int g = 0; g < Groups; ++g) {
        int base = (g * 2459) % (Rows - Tokens * 43);
        for (int k = 0; k < Tokens; ++k) lists[g * Tokens + k] = base + k * (g % 5 ? 1 : 43);
        for (int t = 0; t < Threads; ++t) {
            float sum = 0;
            for (int i = (t + 1) % Threads; i < TileVectors; i += Threads) {
                int row = lists[g * Tokens + i / VectorsPerRow], col = i % VectorsPerRow * 4;
                for (int j = 0; j < 4; ++j) sum += input[row * Width + col + j];
            }
            expected[g * Threads + t] = sum;
        }
    }
    bench::DeviceBuffer<float> data(input), out(expected.size());
    bench::DeviceBuffer<int> ids(lists);
    auto x = reinterpret_cast<const float4*>(data.data());
    constexpr int Bytes = TileVectors * sizeof(float4);
    CUDA_CHECK(cudaFuncSetAttribute(gather_baseline, cudaFuncAttributeMaxDynamicSharedMemorySize, Bytes));
    CUDA_CHECK(cudaFuncSetAttribute(gather_optimized, cudaFuncAttributeMaxDynamicSharedMemorySize, Bytes));
    bench::compare(
        "contiguous-kv-fastpath",
        bench::options(argc, argv),
        [&] { gather_baseline<<<Groups, Threads, Bytes>>>(x, ids.data(), out.data()); },
        [&] { gather_optimized<<<Groups, Threads, Bytes>>>(x, ids.data(), out.data()); },
        out,
        expected);
}
