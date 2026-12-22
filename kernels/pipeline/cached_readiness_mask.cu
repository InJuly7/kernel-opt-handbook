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
#define LD_ACQUIRE_GPU_GLOBAL_B64(d, s0) asm volatile("ld.acquire.gpu.global.b64 %0,[%1];" : "=l"(d) : "l"(s0) : "memory")
#define RED_RELEASE_GPU_GLOBAL_XOR_B64(s0, s1) asm volatile("red.release.gpu.global.xor.b64 [%0],%1;" ::"l"(s0), "l"(s1) : "memory")
#define LD_GLOBAL_CG_U32(d, s0) asm volatile("ld.global.cg.u32 %0,[%1];" : "=r"(d) : "l"(s0) : "memory")

constexpr int Blocks = 624, Threads = 64, Slots = 16, Phases = 64;
constexpr unsigned long long Full = (1ull << Slots) - 1;

__device__ unsigned long long acquire(const unsigned long long* ptr) {
    unsigned long long value;
    LD_ACQUIRE_GPU_GLOBAL_B64(value, ptr);
    return value;
}

__global__ void dependency_baseline(const unsigned* seeds, unsigned* payloads, unsigned long long* readiness, unsigned* output) {
    auto mask = readiness + blockIdx.x;
    auto payload = payloads + blockIdx.x * Slots;
    int t = threadIdx.x;
    unsigned sum = 0;
    for (int phase = 0; phase < Phases; ++phase) {
        if (t < Slots) {
            payload[t] = seeds[blockIdx.x * Slots + t] + unsigned(phase) * 257u;
            unsigned long long flag = 1ull << t;
            RED_RELEASE_GPU_GLOBAL_XOR_B64(mask, flag);
        } else if (t == 32) {
            unsigned long long expected = phase & 1 ? 0 : Full, pending = Full;
            // The same mask is reused every generation. Once an acquired bit shows
            // that the current generation is ready, it cannot become unready before
            // the consumer finishes this phase and the CTA rendezvous.
            for (int slot = 0; slot < Slots; ++slot) {
                unsigned long long bit = 1ull << slot;
                if (!false || (pending & bit)) {
                    do {
                        pending = acquire(mask) ^ expected;
                    } while (pending & bit);
                }
                unsigned value;
                LD_GLOBAL_CG_U32(value, payload + slot);
                sum += value * (slot + 1u);
            }
        }
        __syncthreads();
    }
    if (t == 32) output[blockIdx.x] = sum;
}

__global__ void dependency_optimized(const unsigned* seeds, unsigned* payloads, unsigned long long* readiness, unsigned* output) {
    auto mask = readiness + blockIdx.x;
    auto payload = payloads + blockIdx.x * Slots;
    int t = threadIdx.x;
    unsigned sum = 0;
    for (int phase = 0; phase < Phases; ++phase) {
        if (t < Slots) {
            payload[t] = seeds[blockIdx.x * Slots + t] + unsigned(phase) * 257u;
            unsigned long long flag = 1ull << t;
            RED_RELEASE_GPU_GLOBAL_XOR_B64(mask, flag);
        } else if (t == 32) {
            unsigned long long expected = phase & 1 ? 0 : Full, pending = Full;
            // The same mask is reused every generation. Once an acquired bit shows
            // that the current generation is ready, it cannot become unready before
            // the consumer finishes this phase and the CTA rendezvous.
            for (int slot = 0; slot < Slots; ++slot) {
                unsigned long long bit = 1ull << slot;
                if (!true || (pending & bit)) {
                    do {
                        pending = acquire(mask) ^ expected;
                    } while (pending & bit);
                }
                unsigned value;
                LD_GLOBAL_CG_U32(value, payload + slot);
                sum += value * (slot + 1u);
            }
        }
        __syncthreads();
    }
    if (t == 32) output[blockIdx.x] = sum;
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
    std::vector<unsigned> seeds(Blocks * Slots), expected(Blocks);
    for (size_t i = 0; i < seeds.size(); ++i) seeds[i] = unsigned(i) * 137u + 31u;
    for (int b = 0; b < Blocks; ++b)
        for (int phase = 0; phase < Phases; ++phase)
            for (int slot = 0; slot < Slots; ++slot) expected[b] += (seeds[b * Slots + slot] + unsigned(phase) * 257u) * (slot + 1u);
    bench::DeviceBuffer<unsigned> ds(seeds), payload(seeds.size()), out(Blocks);
    bench::DeviceBuffer<unsigned long long> mask(Blocks);
    mask.clear();
    // Even phase count returns all bits to zero, so repeated launches use the
    // same initial state. Explicitly check the final mask as well as the sum.
    auto opt = bench::options(argc, argv);
    int calls[2] = {};
    auto launch = [&](bool cached) {
        if (calls[cached]++ == 0 && opt.profile.empty()) out.poison();
        if (cached)
            dependency_optimized<<<Blocks, Threads>>>(ds.data(), payload.data(), mask.data(), out.data());
        else
            dependency_baseline<<<Blocks, Threads>>>(ds.data(), payload.data(), mask.data(), out.data());
    };
    bench::compare(
        "cached-readiness-mask",
        opt,
        [&] { launch(false); },
        [&] { launch(true); },
        [&](const char* variant) {
            bench::verify(out.download(), expected, variant);
            bench::verify(mask.download(), std::vector<unsigned long long>(Blocks, 0), variant);
        });
}
