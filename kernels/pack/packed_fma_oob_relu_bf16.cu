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
#include <cuda_bf16.h>
#include <cstdint>
#include <type_traits>
#include <cuda.h>

// The sample_oob kernel prepares identical operands before timing. Baseline: scalar FMA. Optimized: packed FMA.

// Inline PTX instruction macros.
#define MBARRIER_INIT_SHARED_B64(s0) asm volatile("mbarrier.init.shared.b64 [%0],1;" ::"r"(s0) : "memory")
#define FENCE_PROXY_ASYNC_SHARED_CTA() asm volatile("fence.proxy.async.shared::cta;" ::: "memory")
#define MBARRIER_ARRIVE_EXPECT_TX_SHARED_CTA_B64(s0) asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _,[%0],64;" ::"r"(s0) : "memory")
#define CP_ASYNC_BULK_TENSOR_2D_SHARED_CLUSTER_GLOBAL_MBARRIER_COMPLETE_TX_BYTES(s0, s1, s2)                                                     \
    asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0],[%1,{0,0}],[%2];" ::"r"(s0), "l"(s1), "r"(s2) \
                 : "memory")
#define MBARRIER_TRY_WAIT_PARITY(d, s0) \
    asm volatile("{.reg .pred p;mbarrier.try_wait.parity.shared.b64 p,[%1],0;selp.u32 %0,1,0,p;}" : "=r"(d) : "r"(s0) : "memory")
#define FMA_RN_OOB_RELU_BF16(d, s0, s1, s2) asm volatile("fma.rn.oob.relu.bf16 %0,%1,%2,%3;" : "=h"(d) : "h"(s0), "h"(s1), "h"(s2))
#define FMA_RN_OOB_RELU_BF16X2(d, s0, s1, s2) asm volatile("fma.rn.oob.relu.bf16x2 %0,%1,%2,%3;" : "=r"(d) : "r"(s0), "r"(s1), "r"(s2))

namespace packed_math {
using Scalar = __nv_bfloat16;
constexpr int Threads = 128, Pairs = 1 << 17;
inline uint16_t encode(float value) {
    Scalar scalar = Scalar(value);
    uint16_t bits;
    std::memcpy(&bits, &scalar, sizeof(bits));
    return bits;
}
inline float decode(uint16_t bits) {
    Scalar scalar;
    std::memcpy(&scalar, &bits, sizeof(bits));
    return float(scalar);
}
}  // namespace packed_math

constexpr int N = 1 << 21, Threads = 256;

// Obtain the hardware-defined OOB NaN from a real TMA out-of-bounds tile.
// Do not assume the special payload is a generic IEEE quiet NaN.
__global__ void sample_oob(const __grid_constant__ CUtensorMap map, uint16_t* output) {
    __shared__ __align__(128) uint16_t tile[32];
    __shared__ __align__(8) unsigned long long barrier;
    unsigned dst = static_cast<unsigned>(__cvta_generic_to_shared(tile)), bar = static_cast<unsigned>(__cvta_generic_to_shared(&barrier));
    if (threadIdx.x == 0) {
        MBARRIER_INIT_SHARED_B64(bar);
        FENCE_PROXY_ASYNC_SHARED_CTA();
        MBARRIER_ARRIVE_EXPECT_TX_SHARED_CTA_B64(bar);
        CP_ASYNC_BULK_TENSOR_2D_SHARED_CLUSTER_GLOBAL_MBARRIER_COMPLETE_TX_BYTES(dst, &map, bar);
        unsigned done;
        do {
            MBARRIER_TRY_WAIT_PARITY(done, bar);
        } while (!done);
        *output = tile[16];
    }
}
__global__ void baseline(const uint16_t* a, const uint16_t* b, const uint16_t* c, uint16_t* output) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    uint16_t d;
    FMA_RN_OOB_RELU_BF16(d, a[i], b[i], c[i]);
    output[i] = d;
}
__global__ void optimized(const uint32_t* a, const uint32_t* b, const uint32_t* c, uint32_t* output) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t d;
    FMA_RN_OOB_RELU_BF16X2(d, a[i], b[i], c[i]);
    output[i] = d;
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
    std::vector<uint16_t> tiny(16, packed_math::encode(1));
    bench::DeviceBuffer<uint16_t> seed(tiny), payload(1);
    alignas(64) CUtensorMap map{};
    uint64_t dims[] = {16, 1}, stride[] = {32};
    uint32_t box[] = {32, 1}, steps[] = {1, 1};
    auto type = 1 ? CU_TENSOR_MAP_DATA_TYPE_BFLOAT16 : CU_TENSOR_MAP_DATA_TYPE_FLOAT16;
    CUresult err = cuTensorMapEncodeTiled(&map,
                                          type,
                                          2,
                                          seed.data(),
                                          dims,
                                          stride,
                                          box,
                                          steps,
                                          CU_TENSOR_MAP_INTERLEAVE_NONE,
                                          CU_TENSOR_MAP_SWIZZLE_NONE,
                                          CU_TENSOR_MAP_L2_PROMOTION_NONE,
                                          CU_TENSOR_MAP_FLOAT_OOB_FILL_NAN_REQUEST_ZERO_FMA);
    if (err != CUDA_SUCCESS) {
        std::fprintf(stderr, "tensor map error %d\n", int(err));
        return 2;
    }
    sample_oob<<<1, 32>>>(map, payload.data());
    CUDA_CHECK(cudaDeviceSynchronize());
    uint16_t oob = payload.download()[0];
    if (!std::isnan(packed_math::decode(oob))) {
        std::fprintf(stderr, "expected TMA OOB NaN, got %04x\n", oob);
        return 2;
    }
    auto a = bench::input(N), b = bench::input(N, 3), c = bench::input(N, 9);
    std::vector<uint16_t> aa(N), bb(N), cc(N), expected(N);
    for (int i = 0; i < N; ++i) {
        aa[i] = i % 7 == 0 ? oob : packed_math::encode(a[i]);
        bb[i] = i % 11 == 0 ? oob : packed_math::encode(b[i]);
        cc[i] = packed_math::encode(c[i]);
        float result =
            aa[i] == oob || bb[i] == oob ? 0 : std::fma(packed_math::decode(aa[i]), packed_math::decode(bb[i]), packed_math::decode(cc[i]));
        result = std::max(result, 0.0f);
        expected[i] = packed_math::encode(result);
    }

    bench::DeviceBuffer<uint16_t> da(aa), db(bb), dc(cc), output(N);
    bench::compare(
        "packed-fma-oob-relu-bf16",
        bench::options(argc, argv),
        [&] { baseline<<<N / Threads, Threads>>>(da.data(), db.data(), dc.data(), output.data()); },
        [&] {
            optimized<<<N / 2 / Threads, Threads>>>(reinterpret_cast<uint32_t*>(da.data()),
                                                    reinterpret_cast<uint32_t*>(db.data()),
                                                    reinterpret_cast<uint32_t*>(dc.data()),
                                                    reinterpret_cast<uint32_t*>(output.data()));
        },
        output,
        expected);
}
