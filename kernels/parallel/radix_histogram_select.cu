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
#include <cub/block/block_radix_sort.cuh>

constexpr int Rows = 256, Width = 4096, K = 128, Threads = 256, Items = Width / Threads;

// Baseline kernel.
__global__ void sort_topk(const unsigned* input, unsigned* output) {
    using Sort = cub::BlockRadixSort<unsigned, Threads, Items>;
    __shared__ typename Sort::TempStorage scratch;
    unsigned keys[Items];
#pragma unroll
    for (int i = 0; i < Items; ++i) keys[i] = input[blockIdx.x * Width + threadIdx.x + i * Threads];
    Sort(scratch).SortDescending(keys);
#pragma unroll
    for (int i = 0; i < Items; ++i) {
        int rank = threadIdx.x * Items + i;
        if (rank < K) output[blockIdx.x * K + rank] = keys[i];
    }
}

// Optimized kernel.
__global__ void select_radix(const unsigned* input, unsigned* output) {
    __shared__ int histogram[256], remaining, count;
    __shared__ unsigned prefix;
    const unsigned* row = input + blockIdx.x * Width;
    unsigned keys[Items];
#pragma unroll
    for (int i = 0; i < Items; ++i) keys[i] = row[threadIdx.x + i * Threads];
    if (!threadIdx.x) {
        prefix = 0;
        remaining = K;
        count = 0;
    }
    __syncthreads();
    // Four high-to-low byte histograms identify the kth key without ordering
    // keys inside a bucket. The final collection handles ties separately.
    for (int shift = 24; shift >= 0; shift -= 8) {
        histogram[threadIdx.x] = 0;
        __syncthreads();
        unsigned chosen = prefix;
        unsigned mask = shift == 24 ? 0u : ~((1u << (shift + 8)) - 1u);
#pragma unroll
        for (int i = 0; i < Items; ++i)
            if ((keys[i] & mask) == chosen) atomicAdd(histogram + ((keys[i] >> shift) & 255), 1);
        __syncthreads();
        if (threadIdx.x == 0) {
            int bucket = 255, rank = remaining;
            for (; bucket >= 0; --bucket) {
                if (rank <= histogram[bucket]) break;
                rank -= histogram[bucket];
            }
            prefix |= unsigned(bucket) << shift;
            remaining = rank;
        }
        __syncthreads();
    }
    unsigned threshold = prefix;
#pragma unroll
    for (int i = 0; i < Items; ++i)
        if (keys[i] > threshold) {
            int j = atomicAdd(&count, 1);
            output[blockIdx.x * K + j] = keys[i];
        }
    __syncthreads();
    // The boundary bin may contain more ties than the remaining capacity.
    // Every strictly greater key is already admitted before any equal key.
#pragma unroll
    for (int i = 0; i < Items; ++i)
        if (keys[i] == threshold) {
            int j = atomicAdd(&count, 1);
            if (j < K) output[blockIdx.x * K + j] = keys[i];
        }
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
    std::vector<unsigned> keys(Rows * Width), expected(Rows * K);
    unsigned seed = 71;
    for (int r = 0; r < Rows; ++r) {
        std::vector<unsigned> row(Width);
        for (int i = 0; i < Width; ++i) {
            seed = 1664525u * seed + 1013904223u;
            row[i] = (seed & 0xfffff000u) | i;            // typical unique score key
            if (r == 0) row[i] = 17;                      // all equal
            if (r == 1) row[i] = i % 11 == 0 ? 32 : 31;   // many selected ties
            if (r == 2) row[i] = i % 97 == 0 ? ~0u : 42;  // ties at rank K
            keys[r * Width + i] = row[i];
        }
        std::partial_sort(row.begin(), row.begin() + K, row.end(), std::greater<unsigned>());
        std::copy_n(row.begin(), K, expected.begin() + r * K);
    }
    bench::DeviceBuffer<unsigned> data(keys), out(expected.size());
    auto verify = [&](const char* v) {
        auto actual = out.download();
        for (int r = 0; r < Rows; ++r) std::sort(actual.begin() + r * K, actual.begin() + (r + 1) * K, std::greater<unsigned>());
        bench::verify(actual, expected, v);
    };
    bench::compare(
        "radix-histogram-select",
        bench::options(argc, argv),
        [&] { sort_topk<<<Rows, Threads>>>(data.data(), out.data()); },
        [&] { select_radix<<<Rows, Threads>>>(data.data(), out.data()); },
        verify);
}
