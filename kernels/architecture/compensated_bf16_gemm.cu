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
#include <cuda_bf16.h>
#include <mma.h>

using namespace nvcuda;
constexpr int M = 256, N = 256, K = 2048, Tile = 16;
constexpr float ResidualScale = 1.f / 256.f;

// Shared-memory SIMT matmul with full FP32 weights and BF16 activations.
// Baseline kernel.
__global__ void simt(const __nv_bfloat16* a, const float* b, float* c) {
    __shared__ float sa[Tile][Tile], sb[Tile][Tile + 1];
    int x = threadIdx.x, y = threadIdx.y;
    int row = blockIdx.y * Tile + y, col = blockIdx.x * Tile + x;
    float acc = 0;
    for (int start = 0; start < K; start += Tile) {
        sa[y][x] = __bfloat162float(a[row * K + start + x]);
        sb[y][x] = b[(blockIdx.x * Tile + y) * K + start + x];
        __syncthreads();
#pragma unroll
        for (int t = 0; t < Tile; ++t) acc = fmaf(sa[y][t], sb[x][t], acc);
        __syncthreads();
    }
    c[row * N + col] = acc;
}

// Optimized kernel.
__global__ void compensated(const __nv_bfloat16* a, const __nv_bfloat16* bh, const __nv_bfloat16* bl, float* c) {
    // Four warps compute four neighboring N tiles. Both products reuse A.
    int warp = threadIdx.x / 32;
    int row = blockIdx.y * Tile, col = (blockIdx.x * 4 + warp) * Tile;
    wmma::fragment<wmma::matrix_a, Tile, Tile, Tile, __nv_bfloat16, wmma::row_major> af;
    wmma::fragment<wmma::matrix_b, Tile, Tile, Tile, __nv_bfloat16, wmma::col_major> hf, lf;
    wmma::fragment<wmma::accumulator, Tile, Tile, Tile, float> hi, lo;
    wmma::fill_fragment(hi, 0.0f);
    wmma::fill_fragment(lo, 0.0f);
    for (int start = 0; start < K; start += Tile) {
        wmma::load_matrix_sync(af, a + row * K + start, K);
        wmma::load_matrix_sync(hf, bh + col * K + start, K);
        wmma::load_matrix_sync(lf, bl + col * K + start, K);
        wmma::mma_sync(hi, af, hf, hi);
        wmma::mma_sync(lo, af, lf, lo);
    }
#pragma unroll
    for (int i = 0; i < hi.num_elements; ++i) hi.x[i] = fmaf(lo.x[i], ResidualScale, hi.x[i]);
    wmma::store_matrix_sync(c + row * N + col, hi, N, wmma::mem_row_major);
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
    auto av = bench::input(M * K, 46), w = bench::input(N * K, 78);
    std::vector<__nv_bfloat16> a(av.size()), bh(w.size()), bl(w.size());
    for (size_t i = 0; i < av.size(); ++i) a[i] = __float2bfloat16(av[i]);
    for (size_t i = 0; i < w.size(); ++i) {
        // Add non-BF16 mantissa bits so dropping the residual fails the verifier.
        w[i] = w[i] * 0.731f + float(int(i % 19) - 9) * 0.000013f;
        bh[i] = __float2bfloat16(w[i]);
        bl[i] = __float2bfloat16((w[i] - __bfloat162float(bh[i])) / ResidualScale);
    }
    std::vector<float> expected(M * N);
    double max_high_only_error = 0, max_decomposition_error = 0;
    int high_only_failures = 0;
    for (int r = 0; r < M; ++r)
        for (int col = 0; col < N; ++col) {
            double sum = 0, high_only = 0, split_reference = 0;
            for (int k = 0; k < K; ++k) {
                float x = av[r * K + k];
                int index = col * K + k;
                float hi = __bfloat162float(bh[index]), lo = __bfloat162float(bl[index]);
                sum += double(x) * w[index];
                high_only += double(x) * hi;
                split_reference += double(x) * (double(hi) + double(lo) * ResidualScale);
            }
            expected[r * N + col] = sum;
            double high_error = std::abs(high_only - sum);
            max_high_only_error = std::max(max_high_only_error, high_error);
            max_decomposition_error = std::max(max_decomposition_error, std::abs(split_reference - sum));
            if (high_error > 8e-4 + 1e-5 * std::abs(sum)) ++high_only_failures;
        }
    if (high_only_failures == 0) throw std::runtime_error("input does not distinguish single and compensated BF16");
    std::printf("CPU weight approximation max absolute errors: single BF16 %.9g, double BF16 %.9g; single BF16 fails %d outputs\n",
                max_high_only_error,
                max_decomposition_error,
                high_only_failures);
    bench::DeviceBuffer<__nv_bfloat16> da(a), dh(bh), dl(bl);
    bench::DeviceBuffer<float> dw(w), out(M * N);
    bench::compare(
        "compensated-bf16-gemm",
        bench::options(argc, argv),
        [&] { simt<<<dim3(N / Tile, M / Tile), dim3(Tile, Tile)>>>(da.data(), dw.data(), out.data()); },
        [&] { compensated<<<dim3(N / (4 * Tile), M / Tile), 128>>>(da.data(), dh.data(), dl.data(), out.data()); },
        out,
        expected,
        8e-4,
        1e-5);
}
