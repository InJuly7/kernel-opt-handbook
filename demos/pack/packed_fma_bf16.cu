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

// Inline PTX instruction macros.
#define FMA_RN_BF16(d, s0, s1, s2) asm volatile("fma.rn.bf16 %0, %1, %2, %3;" : "=h"(d) : "h"(s0), "h"(s1), "h"(s2))
#define FMA_RN_BF16X2(d, s0, s1, s2) asm volatile("fma.rn.bf16x2 %0, %1, %2, %3;" : "=r"(d) : "r"(s0), "r"(s1), "r"(s2))

namespace packed_math {
using Scalar = __nv_bfloat16;
constexpr int Threads = 128, Pairs = 1 << 17;
constexpr int Steps = 128;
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
inline float rounded(float value) { return decode(encode(value)); }
inline uint32_t pack(uint16_t lo, uint16_t hi) { return uint32_t(lo) | (uint32_t(hi) << 16); }
float reference(float a, float b, float c) { return std::fma(a, b, c); }
__global__ void baseline(const uint16_t* input, const uint16_t* b, const uint16_t* c, uint16_t* output) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    uint16_t x = input[i], y = b[i], z = c[i];
#pragma unroll 4
    for (int step = 0; step < Steps; ++step) {
        uint16_t d;

        FMA_RN_BF16(d, x, y, z);
        x = d;
    }
    output[i] = x;
}
__global__ void optimized(const uint32_t* input, const uint32_t* b, const uint32_t* c, uint32_t* output) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t x = input[i], y = b[i], z = c[i];
#pragma unroll 4
    for (int step = 0; step < Steps; ++step) {
        uint32_t d;

        FMA_RN_BF16X2(d, x, y, z);
        x = d;
    }
    output[i] = x;
}
}  // namespace packed_math
using namespace packed_math;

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
    const char* id = "packed-fma-bf16";
    const float b_center = 0.99609375f, b_range = 0.00390625f, c_center = 0.0078125f;
    const double tolerance = 0;

    auto data = bench::input(Pairs * 2, 17), other = bench::input(Pairs * 2, 38);
    std::vector<uint32_t> input(Pairs), b(Pairs), c(Pairs);
    std::vector<float> expected(Pairs * 2);
    for (int i = 0; i < Pairs; ++i) {
        uint16_t a0 = encode(data[2 * i] * 0.5f), a1 = encode(data[2 * i + 1] * 0.5f);
        uint16_t b0 = encode(b_center + b_range * other[2 * i]), b1 = encode(b_center + b_range * other[2 * i + 1]);
        uint16_t c0 = encode(c_center + other[2 * i] / 256), c1 = encode(c_center + other[2 * i + 1] / 256);
        input[i] = pack(a0, a1);
        b[i] = pack(b0, b1);
        c[i] = pack(c0, c1);
        float lo = decode(a0), hi = decode(a1);
        for (int step = 0; step < Steps; ++step) {
            lo = rounded(reference(lo, decode(b0), decode(c0)));
            hi = rounded(reference(hi, decode(b1), decode(c1)));
        }
        expected[2 * i] = lo;
        expected[2 * i + 1] = hi;
    }
    bench::DeviceBuffer<uint32_t> a(input), db(b), dc(c), output(Pairs);
    auto verify = [&](const char* variant) {
        auto actual = output.download();
        std::vector<float> unpacked(Pairs * 2);
        for (int i = 0; i < Pairs; ++i) {
            unpacked[2 * i] = decode(uint16_t(actual[i]));
            unpacked[2 * i + 1] = decode(uint16_t(actual[i] >> 16));
        }
        bench::verify(unpacked, expected, variant, tolerance, tolerance);
    };
    int call0 = 0, call1 = 0;
    auto options = bench::options(argc, argv);
    bench::compare(
        id,
        options,
        [&] {
            if (call0++ == 0 && options.profile.empty()) output.poison();
            baseline<<<Pairs * 2 / Threads, Threads>>>(reinterpret_cast<const uint16_t*>(a.data()),
                                                       reinterpret_cast<const uint16_t*>(db.data()),
                                                       reinterpret_cast<const uint16_t*>(dc.data()),
                                                       reinterpret_cast<uint16_t*>(output.data()));
        },
        [&] {
            if (call1++ == 0 && options.profile.empty()) output.poison();
            optimized<<<Pairs / Threads, Threads>>>(a.data(), db.data(), dc.data(), output.data());
        },
        verify);
    return 0;
}
