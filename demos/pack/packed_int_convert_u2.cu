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
#include <cstdint>
#include <type_traits>

// Baseline: convert elements, then pack. Optimized: convert and pack in one instruction sequence.

// Inline PTX instruction macros.
#define CVT_PACK_SAT_U2_S32_B32(d, s0, s1, s2) asm volatile("cvt.pack.sat.u2.s32.b32 %0,%1,%2,%3;" : "=r"(d) : "r"(s0), "r"(s1), "r"(s2))

constexpr int N = 1 << 22, Threads = 256, Items = 32 / 2;
constexpr uint32_t Mask = (1u << 2) - 1;
constexpr int Minimum = 1 ? 0 : -(1 << (2 - 1)), Maximum = 1 ? int(Mask) : (1 << (2 - 1)) - 1;
using Lane = uint8_t;
__host__ __device__ uint32_t scalar(int x) { return uint32_t(x < Minimum ? Minimum : x > Maximum ? Maximum : x) & Mask; }

// Scalar quantization stores narrow values. For sub-byte formats, a second
// conventional pass packs them; cvt.pack combines quantization and packing.
__global__ void convert_baseline(const int* input, Lane* output) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    output[i] = Lane(scalar(input[i]));
}
__global__ void pack_baseline(const Lane* input, uint32_t* output) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t value = 0;
#pragma unroll
    for (int j = 0; j < Items; ++j) value |= (uint32_t(input[i * Items + j]) & Mask) << (j * 2);
    output[i] = value;
}
__global__ void optimized(const int* input, uint32_t* output) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t value = 0;
    {
        // Two independent half-word chains remove half of the packing dependency depth.
        const int4* vectors = reinterpret_cast<const int4*>(input) + 4 * i;
        int4 p0 = vectors[0], p1 = vectors[1], p2 = vectors[2], p3 = vectors[3];
        int lo_values[] = {p0.x, p0.y, p0.z, p0.w, p1.x, p1.y, p1.z, p1.w};
        int hi_values[] = {p2.x, p2.y, p2.z, p2.w, p3.x, p3.y, p3.z, p3.w};
        uint32_t low = 0, high = 0;
#pragma unroll
        for (int j = 6; j >= 0; j -= 2) {
            uint32_t l, h;
            CVT_PACK_SAT_U2_S32_B32(l, lo_values[j + 1], lo_values[j], low);
            CVT_PACK_SAT_U2_S32_B32(h, hi_values[j + 1], hi_values[j], high);
            low = l;
            high = h;
        }
        value = low | (high << 16);
    }
    output[i] = value;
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
    std::vector<int> host(N);
    std::vector<uint32_t> expected(N / Items, 0);
    unsigned seed = 19;
    for (int i = 0; i < N; ++i) {
        seed = seed * 1664525u + 1013904223u;
        host[i] = int(seed >> 8) % (1 << (2 + 1)) - (1 << 2);
        expected[i / Items] |= scalar(host[i]) << ((i % Items) * 2);
    }

    bench::DeviceBuffer<int> input(host);
    bench::DeviceBuffer<uint32_t> output(expected.size());
    bench::DeviceBuffer<Lane> temporary(N);
    bench::compare(
        "packed-int-convert-u2",
        bench::options(argc, argv),
        [&] {
            {
                convert_baseline<<<N / Threads, Threads>>>(input.data(), temporary.data());
                pack_baseline<<<N / Items / Threads, Threads>>>(temporary.data(), output.data());
            }
        },
        [&] { optimized<<<N / Items / Threads, Threads>>>(input.data(), output.data()); },
        output,
        expected);
}
