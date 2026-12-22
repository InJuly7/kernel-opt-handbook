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
#include <cuda_fp8.h>
#include <cstdint>

// Inline PTX instruction macros.
#define PRMT_B32(d, s0, s1, s2) asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(s0), "r"(s1), "r"(s2))

constexpr int Groups = 1 << 20, Threads = 256;

__device__ __forceinline__ float e2m1(unsigned nibble) {
    unsigned m = nibble & 7;
    float value = m < 4 ? 0.5f * m : (m < 6 ? float(m - 2) : float(2 * (m - 4)));
    return nibble & 8 ? -value : value;
}

// Baseline kernel.
__global__ void scalar_decode(const unsigned* packed, const unsigned char* shifts, uint2* output) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned data = packed[i];
    float scale = ldexpf(1.0f, int(shifts[i]) - 4);
    uint2 value = {0, 0};
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        unsigned nibble = (data >> (j * 4)) & 15;
        unsigned byte = __nv_cvt_float_to_fp8(e2m1(nibble) * scale, __NV_SATFINITE, __NV_E4M3);
        if (j < 4)
            value.x |= byte << (8 * j);
        else
            value.y |= byte << (8 * (j - 4));
    }
    output[i] = value;
}

// Optimized kernel.
__global__ void lut_decode(const unsigned* packed, const unsigned char* shifts, uint2* output) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned bits = packed[i], step = shifts[i];
    // E2M1 magnitudes are representable in E4M3 for scale 2^[-4,4].
    // Byte tables for scale 2^-4, then change the exponent of nonzero entries.
    unsigned table03 = 0x1c181000u + step * 0x08080800u;
    unsigned table47 = 0x2c282420u + step * 0x08080808u;
    unsigned selectors = bits & 0x77777777u;
    uint2 magnitude;
    PRMT_B32(magnitude.x, table03, table47, selectors);
    PRMT_B32(magnitude.y, table03, table47, selectors >> 16);
    // Spread the sign bit of each FP4 nibble to its corresponding output byte.
    unsigned low_signs = ((bits & 0x00000008u) << 4) | ((bits & 0x00000080u) << 8) | ((bits & 0x00000800u) << 12) | ((bits & 0x00008000u) << 16);
    unsigned high_signs = ((bits & 0x00080000u) >> 12) | ((bits & 0x00800000u) >> 8) | ((bits & 0x08000000u) >> 4) | (bits & 0x80000000u);
    output[i] = make_uint2(magnitude.x | low_signs, magnitude.y | high_signs);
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
    std::vector<unsigned> packed(Groups), expected(Groups * 2, 0);
    std::vector<unsigned char> shifts(Groups);
    const float magnitudes[] = {0, 0.5f, 1, 1.5f, 2, 3, 4, 6};
    unsigned seed = 921;
    for (int i = 0; i < Groups; ++i) {
        seed = 1664525u * seed + 1013904223u;
        packed[i] = seed;
        shifts[i] = i % 9;
        for (int j = 0; j < 8; ++j) {
            unsigned nibble = (seed >> (j * 4)) & 15;
            float mag = std::ldexp(magnitudes[nibble & 7], int(shifts[i]) - 4);
            // Build exact E4M3 normal encodings independently, preserving signed zero.
            unsigned quant = 0;
            if (mag != 0) {
                int exponent;
                float frac = std::frexp(mag, &exponent) * 2 - 1;
                quant = ((exponent - 1 + 7) << 3) | unsigned(frac * 8);
            }
            quant |= (nibble & 8) << 4;
            expected[i * 2 + j / 4] |= quant << (8 * (j % 4));
        }
    }
    bench::DeviceBuffer<unsigned> input(packed), out(expected.size());
    bench::DeviceBuffer<unsigned char> ds(shifts);
    auto result = reinterpret_cast<uint2*>(out.data());
    bench::compare(
        "packed-fp4-software-decode",
        bench::options(argc, argv),
        [&] { scalar_decode<<<Groups / Threads, Threads>>>(input.data(), ds.data(), result); },
        [&] { lut_decode<<<Groups / Threads, Threads>>>(input.data(), ds.data(), result); },
        out,
        expected);
}
