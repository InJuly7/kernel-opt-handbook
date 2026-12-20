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
#include <climits>

// Baseline: separate KV traversal for each query. Optimized: build the shared union, then evaluate both queries.

constexpr int Pairs = 2048, Rows = 1 << 16, Selected = 16, Width = 512, Threads = 128, Heads = 4;
struct Task {
    int row, q0, q1;
};

__global__ void build_union(const int* lists, Task* tasks, int* counts) {
    int pair = blockIdx.x * blockDim.x + threadIdx.x;
    if (pair >= Pairs) return;
    auto a = lists + pair * Selected * 2, b = a + Selected;
    auto dst = tasks + pair * Selected * 2;
    int i = 0, j = 0, n = 0;
    while (i < Selected || j < Selected) {
        int x = i < Selected ? a[i] : INT_MAX, y = j < Selected ? b[j] : INT_MAX;
        int row = min(x, y), q0 = -1, q1 = -1;
        if (x == row) q0 = i++;
        if (y == row) q1 = j++;
        dst[n++] = {row, q0, q1};
    }
    counts[pair] = n;
}

constexpr int Chunks = Width / 128;
__device__ float dot4(float4 a, float4 b) { return a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w; }
__device__ float reduce(float sum) {
#pragma unroll
    for (int d = 16; d; d /= 2) sum += __shfl_down_sync(0xffffffff, sum, d);
    return sum;
}

__global__ void logits_baseline(const float4* kv, const float4* q, const int* lists, const Task* tasks, const int* counts, float* output) {
    int pair = blockIdx.x / Heads, head = blockIdx.x % Heads, lane = threadIdx.x & 31, warp = threadIdx.x / 32;
    float4 q0[Chunks], q1[Chunks];
#pragma unroll
    for (int d = 0; d < Chunks; ++d) {
        q0[d] = q[((pair * 2) * Heads + head) * Width / 4 + d * 32 + lane];
        q1[d] = q[((pair * 2 + 1) * Heads + head) * Width / 4 + d * 32 + lane];
    }
    output += (pair * Heads + head) * 2 * Selected;
    {
        for (int i = warp; i < 2 * Selected; i += Threads / 32) {
            int row = lists[pair * Selected * 2 + i];
            float sum = 0;
#pragma unroll
            for (int d = 0; d < Chunks; ++d) {
                float4 data = kv[row * Width / 4 + d * 32 + lane];
                sum += dot4(data, i < Selected ? q0[d] : q1[d]);
            }
            sum = reduce(sum);
            if (lane == 0) output[i] = sum;
        }
    }
}

__global__ void logits_optimized(const float4* kv, const float4* q, const int* lists, const Task* tasks, const int* counts, float* output) {
    int pair = blockIdx.x / Heads, head = blockIdx.x % Heads, lane = threadIdx.x & 31, warp = threadIdx.x / 32;
    float4 q0[Chunks], q1[Chunks];
#pragma unroll
    for (int d = 0; d < Chunks; ++d) {
        q0[d] = q[((pair * 2) * Heads + head) * Width / 4 + d * 32 + lane];
        q1[d] = q[((pair * 2 + 1) * Heads + head) * Width / 4 + d * 32 + lane];
    }
    output += (pair * Heads + head) * 2 * Selected;
    {
        int count = counts[pair];
        for (int i = warp; i < count; i += Threads / 32) {
            Task task = tasks[pair * 2 * Selected + i];
            float a = 0, b = 0;
#pragma unroll
            for (int d = 0; d < Chunks; ++d) {
                float4 data = kv[task.row * Width / 4 + d * 32 + lane];
                if (task.q0 >= 0) a += dot4(data, q0[d]);
                if (task.q1 >= 0) b += dot4(data, q1[d]);
            }
            if (task.q0 >= 0) {
                a = reduce(a);
                if (lane == 0) output[task.q0] = a;
            }
            if (task.q1 >= 0) {
                b = reduce(b);
                if (lane == 0) output[Selected + task.q1] = b;
            }
        }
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
    auto kv = bench::input(size_t(Rows) * Width, 19), q = bench::input(Pairs * 2 * Heads * Width, 27);
    std::vector<int> lists(Pairs * 2 * Selected);
    std::vector<float> expected(lists.size() * Heads);
    for (int p = 0; p < Pairs; ++p) {
        int base = (p * 2053) % (Rows - 4096);
        // Include fully shared, partially shared, and disjoint lists.
        int shift = p % 17 == 0 ? Selected : (p % 5 == 0 ? 4 : 0);
        for (int i = 0; i < Selected; ++i) {
            lists[(p * 2) * Selected + i] = base + i * 97;
            lists[(p * 2 + 1) * Selected + i] = base + (i + shift) * 97;
        }
        for (int h = 0; h < Heads; ++h)
            for (int n = 0; n < 2 * Selected; ++n) {
                int row = lists[p * 2 * Selected + n], query = p * 2 + n / Selected;
                float value = 0;
                for (int d = 0; d < Width; ++d) value += kv[row * Width + d] * q[(query * Heads + h) * Width + d];
                expected[(p * Heads + h) * 2 * Selected + n] = value;
            }
    }
    bench::DeviceBuffer<float> dk(kv), dq(q), out(expected.size());
    bench::DeviceBuffer<int> dl(lists), counts(Pairs);
    bench::DeviceBuffer<Task> tasks(Pairs * 2 * Selected);
    auto k = reinterpret_cast<const float4*>(dk.data());
    auto queries = reinterpret_cast<const float4*>(dq.data());
    bench::compare(
        "paired-query-kv-union",
        bench::options(argc, argv),
        [&] { logits_baseline<<<Pairs * Heads, Threads>>>(k, queries, dl.data(), tasks.data(), counts.data(), out.data()); },
        [&] {
            build_union<<<bench::blocks(Pairs, 128), 128>>>(dl.data(), tasks.data(), counts.data());
            logits_optimized<<<Pairs * Heads, Threads>>>(k, queries, dl.data(), tasks.data(), counts.data(), out.data());
        },
        out,
        expected,
        1e-5,
        1e-6);
}
