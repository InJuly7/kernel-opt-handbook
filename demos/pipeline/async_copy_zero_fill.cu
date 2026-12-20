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
#define CP_ASYNC_CG_ZFILL(dst, src, bytes) \
    asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16, %2;" ::"r"(dst), "l"(src), "r"(bytes) : "memory")
// LeetCUDA: kernels/flash-attn/utils/utils.h (adapted)
#define CP_ASYNC_COMMIT_GROUP() asm volatile("cp.async.commit_group;" ::: "memory")
// LeetCUDA: kernels/flash-attn/utils/utils.h (adapted)
#define CP_ASYNC_WAIT_GROUP(n) asm volatile("cp.async.wait_group %0;" ::"n"(n) : "memory")

constexpr int Threads = 128, Blocks = 512, Tiles = 32;
constexpr int Batch = 4, Vectors = Blocks * Tiles * Threads;

__device__ void async_copy(uint4* dst, const uint4* src, int valid) {
    unsigned address = static_cast<unsigned>(__cvta_generic_to_shared(dst));
    CP_ASYNC_CG_ZFILL(address, src, valid * 4);
}

__global__ void copy_ragged_baseline(const uint4* input, const unsigned char* counts, unsigned* output) {
    __shared__ uint4 stage[Batch][Threads];
    int lane = threadIdx.x;
    unsigned sum = 0;
    for (int tile = 0; tile < Tiles; tile += Batch) {
#pragma unroll
        for (int b = 0; b < Batch; ++b) {
            int i = (blockIdx.x * Tiles + tile + b) * Threads + lane;
            int valid = counts[i];
            if (valid == 4) {
                async_copy(stage[b] + lane, input + i, 4);
            } else {
                const unsigned* src = reinterpret_cast<const unsigned*>(input + i);
                stage[b][lane] = make_uint4(valid > 0 ? src[0] : 0, valid > 1 ? src[1] : 0, valid > 2 ? src[2] : 0, 0);
            }
        }
        CP_ASYNC_COMMIT_GROUP();
        CP_ASYNC_WAIT_GROUP(0);
        __syncthreads();
#pragma unroll
        for (int b = 0; b < Batch; ++b) {
            uint4 value = stage[b][(lane + 1) % Threads];
            sum += value.x + value.y * 3u + value.z * 5u + value.w * 7u;
        }
        __syncthreads();
    }
    output[blockIdx.x * Threads + lane] = sum;
}

__global__ void copy_ragged_optimized(const uint4* input, const unsigned char* counts, unsigned* output) {
    __shared__ uint4 stage[Batch][Threads];
    int lane = threadIdx.x;
    unsigned sum = 0;
    for (int tile = 0; tile < Tiles; tile += Batch) {
#pragma unroll
        for (int b = 0; b < Batch; ++b) {
            int i = (blockIdx.x * Tiles + tile + b) * Threads + lane;
            int valid = counts[i];
            { async_copy(stage[b] + lane, input + i, valid); }
        }
        CP_ASYNC_COMMIT_GROUP();
        CP_ASYNC_WAIT_GROUP(0);
        __syncthreads();
#pragma unroll
        for (int b = 0; b < Batch; ++b) {
            uint4 value = stage[b][(lane + 1) % Threads];
            sum += value.x + value.y * 3u + value.z * 5u + value.w * 7u;
        }
        __syncthreads();
    }
    output[blockIdx.x * Threads + lane] = sum;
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
    std::vector<uint4> data(Vectors);
    std::vector<unsigned char> counts(Vectors);
    std::vector<unsigned> expected(Blocks * Threads);
    unsigned seed = 42;
    for (int i = 0; i < Vectors; ++i) {
        seed = seed * 1664525u + 1013904223u;
        data[i] = make_uint4(seed, seed ^ 0xabcd1234u, seed + 17, seed * 31);
        counts[i] = (seed >> 16) % 5;
    }
    for (int b = 0; b < Blocks; ++b)
        for (int t = 0; t < Threads; ++t) {
            unsigned sum = 0;
            for (int s = 0; s < Tiles; ++s) {
                int i = (b * Tiles + s) * Threads + (t + 1) % Threads;
                const auto v = data[i];
                unsigned words[] = {v.x, v.y, v.z, v.w};
                for (int k = 0; k < counts[i]; ++k) sum += words[k] * (2 * k + 1);
            }
            expected[b * Threads + t] = sum;
        }
    bench::DeviceBuffer<uint4> input(data);
    bench::DeviceBuffer<unsigned char> valid(counts);
    bench::DeviceBuffer<unsigned> out(expected.size());
    bench::compare(
        "async-copy-zero-fill",
        bench::options(argc, argv),
        [&] { copy_ragged_baseline<<<Blocks, Threads>>>(input.data(), valid.data(), out.data()); },
        [&] { copy_ragged_optimized<<<Blocks, Threads>>>(input.data(), valid.data(), out.data()); },
        out,
        expected);
}
