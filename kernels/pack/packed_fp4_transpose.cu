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

// Baseline: unpack to bytes, then transpose and pack. Optimized: transpose packed FP4 directly.

constexpr int Rows = 4096, Cols = 4096, Tile = 32, Threads = 256;

__global__ void unpack(const uint8_t* packed, uint8_t* expanded) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    uint8_t v = packed[i];
    expanded[i * 2] = v & 15;
    expanded[i * 2 + 1] = v >> 4;
}

__global__ void transpose_pack_baseline(const uint8_t* input, const uint8_t* expanded, uint8_t* output) {
    __shared__ uint16_t smem[Tile][Tile + 1];
    int rows = blockIdx.y * Tile, cols = blockIdx.x * Tile;
    for (int i = threadIdx.x; i < Tile * Tile; i += Threads) {
        int r = rows + i / Tile, c = cols + i % Tile;
        unsigned a, b;
        {
            const uint8_t* x = expanded + (2 * r) * Cols + 2 * c;
            const uint8_t* y = x + Cols;
            a = unsigned(x[0]) | (unsigned(x[1]) << 4);
            b = unsigned(y[0]) | (unsigned(y[1]) << 4);
        }
        // Low/high nibble of each source byte belongs to two adjacent output rows.
        unsigned even = (a & 15) | ((b & 15) << 4);
        unsigned odd = (a >> 4) | (b & 240);
        smem[i / Tile][i % Tile] = uint16_t(even | (odd << 8));
    }
    __syncthreads();
    for (int i = threadIdx.x; i < Tile * Tile; i += Threads) {
        int c = cols + i / Tile, r = rows + i % Tile;
        uint16_t v = smem[i % Tile][i / Tile];
        output[(2 * c) * (Rows / 2) + r] = uint8_t(v);
        output[(2 * c + 1) * (Rows / 2) + r] = uint8_t(v >> 8);
    }
}

__global__ void transpose_pack_optimized(const uint8_t* input, const uint8_t* expanded, uint8_t* output) {
    __shared__ uint16_t smem[Tile][Tile + 1];
    int rows = blockIdx.y * Tile, cols = blockIdx.x * Tile;
    for (int i = threadIdx.x; i < Tile * Tile; i += Threads) {
        int r = rows + i / Tile, c = cols + i % Tile;
        unsigned a, b;
        {
            a = input[(2 * r) * (Cols / 2) + c];
            b = input[(2 * r + 1) * (Cols / 2) + c];
        }
        // Low/high nibble of each source byte belongs to two adjacent output rows.
        unsigned even = (a & 15) | ((b & 15) << 4);
        unsigned odd = (a >> 4) | (b & 240);
        smem[i / Tile][i % Tile] = uint16_t(even | (odd << 8));
    }
    __syncthreads();
    for (int i = threadIdx.x; i < Tile * Tile; i += Threads) {
        int c = cols + i / Tile, r = rows + i % Tile;
        uint16_t v = smem[i % Tile][i / Tile];
        output[(2 * c) * (Rows / 2) + r] = uint8_t(v);
        output[(2 * c + 1) * (Rows / 2) + r] = uint8_t(v >> 8);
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
    std::vector<uint8_t> packed(Rows * Cols / 2), expected(packed.size());
    unsigned rng = 29;
    for (auto& v : packed) {
        rng = rng * 1664525u + 1013904223u;
        v = uint8_t(rng >> 16);
    }
    for (int r = 0; r < Rows; ++r)
        for (int c = 0; c < Cols; ++c) {
            unsigned nibble = (packed[r * (Cols / 2) + c / 2] >> (4 * (c & 1))) & 15;
            expected[c * (Rows / 2) + r / 2] |= nibble << (4 * (r & 1));
        }
    bench::DeviceBuffer<uint8_t> data(packed), expanded(Rows * Cols), out(expected.size());
    dim3 grid(Cols / 2 / Tile, Rows / 2 / Tile);
    bench::compare(
        "packed-fp4-transpose",
        bench::options(argc, argv),
        [&] {
            unpack<<<packed.size() / Threads, Threads>>>(data.data(), expanded.data());
            transpose_pack_baseline<<<grid, Threads>>>(data.data(), expanded.data(), out.data());
        },
        [&] { transpose_pack_optimized<<<grid, Threads>>>(data.data(), expanded.data(), out.data()); },
        out,
        expected);
}
