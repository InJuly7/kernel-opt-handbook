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

// Baseline: stage input before casting. Optimized: cast aligned input directly. Both kernels implement the same cast.

constexpr int Rows = 4096, Width = 1024, Gran = 128, Threads = 128;

__global__ void cast_fp8_baseline(const float* input, uint8_t* output, float* scales, int width, int stride) {
    int g = (blockIdx.x * Threads + threadIdx.x) / 32;
    int groups_per_row = stride / Gran, row = g / groups_per_row, group = g % groups_per_row;
    if (row >= Rows) return;
    int lane = threadIdx.x & 31, col = group * Gran + lane * 4;
    float4 values = reinterpret_cast<const float4*>(input + row * stride)[col / 4];
    float amax = fmaxf(fmaxf(fabsf(values.x), fabsf(values.y)), fmaxf(fabsf(values.z), fabsf(values.w)));
#pragma unroll
    for (int d = 16; d; d /= 2) amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, d));
    float scale = fmaxf(amax, 1e-4f) / 448.0f;
    if (lane == 0) scales[g] = scale;
    float vals[] = {values.x, values.y, values.z, values.w};
#pragma unroll
    for (int i = 0; i < 4; ++i)
        if (col + i < width) output[row * width + col + i] = __nv_cvt_float_to_fp8(vals[i] / scale, __NV_SATFINITE, __NV_E4M3);
}

__global__ void cast_fp8_optimized(const float* input, uint8_t* output, float* scales, int width, int stride) {
    int g = (blockIdx.x * Threads + threadIdx.x) / 32;
    int groups_per_row = stride / Gran, row = g / groups_per_row, group = g % groups_per_row;
    if (row >= Rows) return;
    int lane = threadIdx.x & 31, col = group * Gran + lane * 4;
    float4 values = reinterpret_cast<const float4*>(input + row * stride)[col / 4];
    float amax = fmaxf(fmaxf(fabsf(values.x), fabsf(values.y)), fmaxf(fabsf(values.z), fabsf(values.w)));
#pragma unroll
    for (int d = 16; d; d /= 2) amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, d));
    float scale = fmaxf(amax, 1e-4f) / 448.0f;
    if (lane == 0) scales[g] = scale;
    float vals[] = {values.x, values.y, values.z, values.w};
#pragma unroll
    for (int i = 0; i < 4; ++i)
        if (col + i < width) output[row * width + col + i] = __nv_cvt_float_to_fp8(vals[i] / scale, __NV_SATFINITE, __NV_E4M3);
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

void exercise(int width, const bench::Options& opt, bool timed) {
    int stride = (width + Gran - 1) / Gran * Gran;
    auto data = bench::input(Rows * width, 7);
    std::vector<uint8_t> expected(data.size());
    std::vector<float> sf_ref(Rows * stride / Gran);
    for (int r = 0; r < Rows; ++r)
        for (int g = 0; g < stride / Gran; ++g) {
            float amax = 1e-4f;
            for (int i = g * Gran; i < std::min(width, (g + 1) * Gran); ++i) amax = std::max(amax, std::abs(data[r * width + i]));
            float sf = amax / 448.0f;
            sf_ref[r * (stride / Gran) + g] = sf;
            for (int i = g * Gran; i < std::min(width, (g + 1) * Gran); ++i)
                expected[r * width + i] = __nv_cvt_float_to_fp8(data[r * width + i] / sf, __NV_SATFINITE, __NV_E4M3);
        }
    bench::DeviceBuffer<float> input(data), staged(Rows * stride), sf(sf_ref.size());
    bench::DeviceBuffer<uint8_t> out(data.size());
    auto launch = [&](bool elide) {
        const float* src = input.data();
        if (!elide || width != stride) {
            if (width != stride) CUDA_CHECK(cudaMemsetAsync(staged.data(), 0, Rows * stride * sizeof(float)));
            CUDA_CHECK(cudaMemcpy2DAsync(staged.data(),
                                         stride * sizeof(float),
                                         src,
                                         width * sizeof(float),
                                         width * sizeof(float),
                                         Rows,
                                         cudaMemcpyDeviceToDevice));
            src = staged.data();
        }
        if (elide)
            cast_fp8_optimized<<<bench::blocks(Rows * stride / Gran * 32, Threads), Threads>>>(src, out.data(), sf.data(), width, stride);
        else
            cast_fp8_baseline<<<bench::blocks(Rows * stride / Gran * 32, Threads), Threads>>>(src, out.data(), sf.data(), width, stride);
    };
    auto validate = [&](const char* variant) {
        bench::verify(out.download(), expected, variant);
        bench::verify(sf.download(), sf_ref, variant, 1e-9, 1e-6);
    };
    if (timed) {
        int calls[2] = {};
        auto checked = [&](bool elide) {
            if (calls[elide]++ == 0 && opt.profile.empty()) {
                out.poison();
                sf.poison();
            }
            launch(elide);
        };
        bench::compare("aligned-input-copy-elision", opt, [&] { checked(false); }, [&] { checked(true); }, validate);
    } else {
        // The same API must retain zero-padding for a real tail. Check both paths.
        for (bool elide : {false, true}) {
            out.poison();
            sf.poison();
            launch(elide);
            CUDA_CHECK(cudaGetLastError());
            CUDA_CHECK(cudaDeviceSynchronize());
            validate(elide ? "unaligned optimized" : "unaligned baseline");
        }
    }
}

int main(int argc, char** argv) {
    auto opt = bench::options(argc, argv);
    if (opt.profile.empty()) exercise(1000, opt, false);
    exercise(Width, opt, true);
}
