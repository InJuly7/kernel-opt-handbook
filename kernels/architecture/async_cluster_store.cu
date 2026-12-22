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
#include <cooperative_groups.h>

// Inline PTX instruction macros.
#define MAPA_SHARED_CLUSTER_U32(d, s0, s1) asm("mapa.shared::cluster.u32 %0,%1,%2;" : "=r"(d) : "r"(s0), "r"(s1))
#define ST_SHARED_CLUSTER_V4_U32(s0, s1, s2, s3, s4) \
    asm volatile("st.shared::cluster.v4.u32 [%0], {%1,%2,%3,%4};" ::"r"(s0), "r"(s1), "r"(s2), "r"(s3), "r"(s4) : "memory")
#define MBARRIER_INIT_SHARED_CTA_B64(s0) asm volatile("mbarrier.init.shared::cta.b64 [%0],1;" ::"r"(s0) : "memory")
#define FENCE_MBARRIER_INIT_RELEASE_CLUSTER() asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory")
#define MBARRIER_ARRIVE_EXPECT_TX_SHARED_CTA_B64(s0, imm1) \
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _,[%0],%1;" ::"r"(s0), "n"(imm1) : "memory")
#define ST_ASYNC_SHARED_CLUSTER_MBARRIER_COMPLETE_TX_BYTES_V4_U32(s0, s1, s2, s3, s4, s5)                           \
    asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.u32 [%0],{%1,%2,%3,%4},[%5];" ::"r"(s0), \
                 "r"(s1),                                                                                           \
                 "r"(s2),                                                                                           \
                 "r"(s3),                                                                                           \
                 "r"(s4),                                                                                           \
                 "r"(s5)                                                                                            \
                 : "memory")
#define MBARRIER_TRY_WAIT_PARITY(d, s0, s1) \
    asm volatile("{.reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p,[%1],%2; selp.u32 %0,1,0,p;}" : "=r"(d) : "r"(s0), "r"(s1) : "memory")

namespace cg = cooperative_groups;

constexpr int Ranks = 2, Blocks = 312, Threads = 128, Rounds = 32;

__device__ unsigned shared_address(void* ptr) { return static_cast<unsigned>(__cvta_generic_to_shared(ptr)); }
__device__ unsigned remote_address(unsigned ptr, unsigned rank) {
    unsigned mapped;
    MAPA_SHARED_CLUSTER_U32(mapped, ptr, rank);
    return mapped;
}

__global__ void exchange_tiles_baseline(const unsigned* seeds, unsigned* output) {
    __shared__ __align__(16) uint4 stage[Threads];
    __shared__ __align__(8) unsigned long long full;
    auto cluster = cg::this_cluster();
    unsigned peer = cluster.block_rank() ^ 1u;
    unsigned barrier = shared_address(&full);
    unsigned peer_barrier = remote_address(barrier, peer);
    unsigned dst = remote_address(shared_address(stage + threadIdx.x), peer);

    unsigned tid = blockIdx.x * Threads + threadIdx.x;
    unsigned value = seeds[tid], sum = 0;
    for (int phase = 0; phase < Rounds; ++phase) {
        // Rendezvous protects both the previous tile's reads and the next
        // destination barrier's initialization/transaction expectation.
        cluster.sync();
        value = value * 1664525u + 1013904223u;
        uint4 payload = make_uint4(value, value ^ 0xabcdu, value + 31u, value * 7u);
        {
            ST_SHARED_CLUSTER_V4_U32(dst, payload.x, payload.y, payload.z, payload.w);
            cluster.sync();
        }
        uint4 rx = stage[(threadIdx.x + 17) % Threads];
        sum += rx.x + rx.y * 3u + rx.z * 5u + rx.w * 7u;
    }
    cluster.sync();
    output[tid] = sum;
}

__global__ void exchange_tiles_optimized(const unsigned* seeds, unsigned* output) {
    __shared__ __align__(16) uint4 stage[Threads];
    __shared__ __align__(8) unsigned long long full;
    auto cluster = cg::this_cluster();
    unsigned peer = cluster.block_rank() ^ 1u;
    unsigned barrier = shared_address(&full);
    unsigned peer_barrier = remote_address(barrier, peer);
    unsigned dst = remote_address(shared_address(stage + threadIdx.x), peer);
    {
        if (threadIdx.x == 0) {
            MBARRIER_INIT_SHARED_CTA_B64(barrier);
            FENCE_MBARRIER_INIT_RELEASE_CLUSTER();
        }
    }
    unsigned tid = blockIdx.x * Threads + threadIdx.x;
    unsigned value = seeds[tid], sum = 0;
    for (int phase = 0; phase < Rounds; ++phase) {
        {
            if (threadIdx.x == 0) MBARRIER_ARRIVE_EXPECT_TX_SHARED_CTA_B64(barrier, Threads * sizeof(uint4));
        }
        // Rendezvous protects both the previous tile's reads and the next
        // destination barrier's initialization/transaction expectation.
        cluster.sync();
        value = value * 1664525u + 1013904223u;
        uint4 payload = make_uint4(value, value ^ 0xabcdu, value + 31u, value * 7u);
        {
            ST_ASYNC_SHARED_CLUSTER_MBARRIER_COMPLETE_TX_BYTES_V4_U32(dst, payload.x, payload.y, payload.z, payload.w, peer_barrier);
            unsigned done;
            do {
                MBARRIER_TRY_WAIT_PARITY(done, barrier, phase & 1);
            } while (!done);
        }
        uint4 rx = stage[(threadIdx.x + 17) % Threads];
        sum += rx.x + rx.y * 3u + rx.z * 5u + rx.w * 7u;
    }
    cluster.sync();
    output[tid] = sum;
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
    constexpr int Count = Blocks * Threads;
    std::vector<unsigned> seeds(Count), expected(Count);
    for (int i = 0; i < Count; ++i) seeds[i] = unsigned(i) * 137u + 11u;
    for (int i = 0; i < Count; ++i) {
        unsigned value = seeds[((i / Threads) ^ 1) * Threads + (i % Threads + 17) % Threads], sum = 0;
        for (int r = 0; r < Rounds; ++r) {
            value = value * 1664525u + 1013904223u;
            sum += value + (value ^ 0xabcdu) * 3u + (value + 31u) * 5u + (value * 7u) * 7u;
        }
        expected[i] = sum;
    }
    bench::DeviceBuffer<unsigned> in(seeds), out(Count);
    cudaLaunchConfig_t config{};
    config.gridDim = Blocks;
    config.blockDim = Threads;
    cudaLaunchAttribute attr{};
    attr.id = cudaLaunchAttributeClusterDimension;
    attr.val.clusterDim = {Ranks, 1, 1};
    config.attrs = &attr;
    config.numAttrs = 1;
    bench::compare(
        "async-cluster-store",
        bench::options(argc, argv),
        [&] { CUDA_CHECK(cudaLaunchKernelEx(&config, exchange_tiles_baseline, in.data(), out.data())); },
        [&] { CUDA_CHECK(cudaLaunchKernelEx(&config, exchange_tiles_optimized, in.data(), out.data())); },
        out,
        expected);
}
