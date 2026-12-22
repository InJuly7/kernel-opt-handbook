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
#include <mma.h>

namespace gemm_demo {
using namespace nvcuda;
// Integer-valued low-rank inputs allow a full independent O(M*N) reference.
// B is column-major (N contiguous vectors of length K) for both SIMT and WMMA.
template <typename T>
struct Data {
    std::vector<T> a, b;
    std::vector<float> expected;
    Data(int m, int n, int k) : a(size_t(m) * k), b(size_t(n) * k), expected(size_t(m) * n) {
        int pp = 0, pq = 0, qq = 0;
        for (int j = 0; j < k; ++j) {
            int p = j % 7 - 3, q = j % 5 - 2;
            pp += p * p;
            pq += p * q;
            qq += q * q;
        }
        for (int r = 0; r < m; ++r)
            for (int j = 0; j < k; ++j) a[r * k + j] = T(float((r % 7 - 3) * (j % 7 - 3) + (r % 5 - 2) * (j % 5 - 2)));
        for (int c = 0; c < n; ++c)
            for (int j = 0; j < k; ++j) b[c * k + j] = T(float((c % 3 - 1) * (j % 7 - 3) + (c % 11 - 5) * (j % 5 - 2)));
        for (int r = 0; r < m; ++r)
            for (int c = 0; c < n; ++c) {
                int ap = r % 7 - 3, aq = r % 5 - 2, bp = c % 3 - 1, bq = c % 11 - 5;
                expected[r * n + c] = float(ap * bp * pp + (ap * bq + aq * bp) * pq + aq * bq * qq);
            }
    }
};
__global__ void tiled_baseline(const float* a, const float* b, float* c, int m, int n, int k) {
    constexpr int Block = 16, Tile = Block * 1;
    extern __shared__ float smem[];
    float* sa = smem;
    float* sb = smem + Tile * 1024;
    int tx = threadIdx.x, ty = threadIdx.y, tid = ty * Block + tx;
    int row0 = blockIdx.y * Tile, col0 = blockIdx.x * Tile;
    float accum[1][1] = {};
    for (int start = 0; start < k; start += 1024) {
        for (int i = tid; i < Tile * 1024; i += Block * Block) {
            int r = i / 1024, j = i % 1024;
            sa[r * 1024 + j] = float(a[(row0 + r) * k + start + j]);
            sb[r * 1024 + j] = float(b[(col0 + r) * k + start + j]);
        }
        __syncthreads();
#pragma unroll 8
        for (int j = 0; j < 1024; ++j) {
            float ar[1], br[1];
#pragma unroll
            for (int v = 0; v < 1; ++v) {
                ar[v] = sa[(ty + v * Block) * 1024 + j];
                br[v] = sb[(tx + v * Block) * 1024 + j];
            }
#pragma unroll
            for (int r = 0; r < 1; ++r)
#pragma unroll
                for (int col = 0; col < 1; ++col) accum[r][col] = fmaf(ar[r], br[col], accum[r][col]);
        }
        __syncthreads();
    }
#pragma unroll
    for (int r = 0; r < 1; ++r)
#pragma unroll
        for (int col = 0; col < 1; ++col) c[(row0 + ty + r * Block) * n + col0 + tx + col * Block] = accum[r][col];
}
__global__ void tiled_optimized(const float* a, const float* b, float* c, int m, int n, int k) {
    constexpr int Block = 16, Tile = Block * 1;
    extern __shared__ float smem[];
    float* sa = smem;
    float* sb = smem + Tile * 64;
    int tx = threadIdx.x, ty = threadIdx.y, tid = ty * Block + tx;
    int row0 = blockIdx.y * Tile, col0 = blockIdx.x * Tile;
    float accum[1][1] = {};
    for (int start = 0; start < k; start += 64) {
        for (int i = tid; i < Tile * 64; i += Block * Block) {
            int r = i / 64, j = i % 64;
            sa[r * 64 + j] = float(a[(row0 + r) * k + start + j]);
            sb[r * 64 + j] = float(b[(col0 + r) * k + start + j]);
        }
        __syncthreads();
#pragma unroll 8
        for (int j = 0; j < 64; ++j) {
            float ar[1], br[1];
#pragma unroll
            for (int v = 0; v < 1; ++v) {
                ar[v] = sa[(ty + v * Block) * 64 + j];
                br[v] = sb[(tx + v * Block) * 64 + j];
            }
#pragma unroll
            for (int r = 0; r < 1; ++r)
#pragma unroll
                for (int col = 0; col < 1; ++col) accum[r][col] = fmaf(ar[r], br[col], accum[r][col]);
        }
        __syncthreads();
    }
#pragma unroll
    for (int r = 0; r < 1; ++r)
#pragma unroll
        for (int col = 0; col < 1; ++col) c[(row0 + ty + r * Block) * n + col0 + tx + col * Block] = accum[r][col];
}
}  // namespace gemm_demo
using namespace gemm_demo;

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
    const char* id = "fine-grained-tiling";
    const int m = 1024, n = m;
    const int k = 1024;
    using T = float;
    Data<T> data(m, n, k);
    bench::DeviceBuffer<T> a(data.a), b(data.b);
    bench::DeviceBuffer<float> c(data.expected.size());
    auto baseline = [&] {
        tiled_baseline<<<dim3(n / 16, m / 16), dim3(16, 16), 2 * 16 * 1024 * sizeof(float)>>>(a.data(), b.data(), c.data(), m, n, k);
    };
    auto optimized = [&] {
        tiled_optimized<<<dim3(n / 16, m / 16), dim3(16, 16), 2 * 16 * 64 * sizeof(float)>>>(a.data(), b.data(), c.data(), m, n, k);
    };
    CUDA_CHECK(cudaFuncSetAttribute(tiled_baseline, cudaFuncAttributeMaxDynamicSharedMemorySize, 2 * 16 * 1024 * sizeof(float)));
    bench::compare(id, bench::options(argc, argv), baseline, optimized, c, data.expected);
    return 0;
}
