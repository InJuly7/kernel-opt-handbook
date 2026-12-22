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

constexpr int Rows = 64, Threads = 128, Groups = 4, Packs = 4096;

__global__ void scaled_dot_baseline(const int* a, const int* b, const float* scales, float* output) {
    int row = blockIdx.x;
    __shared__ float partial[Threads];
    float total = 0;
    for (int group = 0; group < Groups; ++group) {
        float scale = scales[row * Groups + group];
        float sum = 0;
        int integer_acc = 0;
        // Both paths use signed dp4a. Hoisting the per-group scale permits an
        // integer accumulator across many packed products before conversion.
        for (int j = threadIdx.x; j < Packs; j += Threads) {
            int i = group * Packs + j;
            int x = a[row * Groups * Packs + i], w = b[i];
            sum = fmaf(float(__dp4a(x, w, 0)), scale, sum);
        }
        total += sum;
    }
    partial[threadIdx.x] = total;
    __syncthreads();
    for (int delta = Threads / 2; delta; delta /= 2) {
        if (threadIdx.x < delta) partial[threadIdx.x] += partial[threadIdx.x + delta];
        __syncthreads();
    }
    if (threadIdx.x == 0) output[row] = partial[0];
}

__global__ void scaled_dot_optimized(const int* a, const int* b, const float* scales, float* output) {
    int row = blockIdx.x;
    __shared__ float partial[Threads];
    float total = 0;
    for (int group = 0; group < Groups; ++group) {
        float scale = scales[row * Groups + group];
        float sum = 0;
        int integer_acc = 0;
        // Both paths use signed dp4a. Hoisting the per-group scale permits an
        // integer accumulator across many packed products before conversion.
        for (int j = threadIdx.x; j < Packs; j += Threads) {
            int i = group * Packs + j;
            int x = a[row * Groups * Packs + i], w = b[i];
            integer_acc = __dp4a(x, w, integer_acc);
        }
        total += (float(integer_acc) * scale);
    }
    partial[threadIdx.x] = total;
    __syncthreads();
    for (int delta = Threads / 2; delta; delta /= 2) {
        if (threadIdx.x < delta) partial[threadIdx.x] += partial[threadIdx.x + delta];
        __syncthreads();
    }
    if (threadIdx.x == 0) output[row] = partial[0];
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
    std::vector<int> a(Rows * Groups * Packs), b(Groups * Packs);
    unsigned seed = 58;
    auto fill = [&](std::vector<int>& data) {
        for (int& item : data) {
            unsigned packed = 0;
            for (int j = 0; j < 4; ++j) {
                seed = seed * 1664525u + 1013904223u;
                int value = int((seed >> 24) & 31) - 16;
                packed |= (unsigned(value) & 255u) << (8 * j);
            }
            item = static_cast<int>(packed);
        }
    };
    fill(a);
    fill(b);
    std::vector<float> scales(Rows * Groups), expected(Rows);
    for (int row = 0; row < Rows; ++row) {
        double sum = 0;
        for (int group = 0; group < Groups; ++group) {
            float scale = scales[row * Groups + group] = std::ldexp(1.0f, (row + group) % 5 - 2);
            for (int j = 0; j < Packs; ++j) {
                int i = group * Packs + j;
                unsigned x = a[row * Groups * Packs + i], y = b[i];
                for (int k = 0; k < 4; ++k) {
                    int xv = int((x >> (8 * k)) & 255), yv = int((y >> (8 * k)) & 255);
                    if (xv >= 128) xv -= 256;
                    if (yv >= 128) yv -= 256;
                    sum += double(xv * yv) * scale;
                }
            }
        }
        expected[row] = sum;
    }
    bench::DeviceBuffer<int> da(a), db(b);
    bench::DeviceBuffer<float> ds(scales), out(Rows);
    bench::compare(
        "scale-hoisting",
        bench::options(argc, argv),
        [&] { scaled_dot_baseline<<<Rows, Threads>>>(da.data(), db.data(), ds.data(), out.data()); },
        [&] { scaled_dot_optimized<<<Rows, Threads>>>(da.data(), db.data(), ds.data(), out.data()); },
        out,
        expected);
}
