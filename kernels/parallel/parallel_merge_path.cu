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

constexpr int Threads = 128, Lists = 512, Length = 512, Total = Length * 2;
constexpr int EntriesPerThread = Total / Threads;
struct Entry {
    int key, slot;
};
struct Merged {
    int key, a_slot, b_slot;
};

__device__ void write(Merged* dst, int key, int a, int b) { *dst = {key, a, b}; }

// Baseline kernel.
__global__ void serial_union(const int* a, const int* b, Merged* output, int* sizes) {
    if (threadIdx.x != 0) return;
    a += blockIdx.x * Length;
    b += blockIdx.x * Length;
    output += blockIdx.x * Total;
    int i = 0, j = 0, next = 0;
    while (i < Length || j < Length) {
        int av = i < Length ? a[i] : INT_MAX, bv = j < Length ? b[j] : INT_MAX;
        int key = min(av, bv), sa = -1, sb = -1;
        if (av == key) sa = i++;
        if (bv == key) sb = j++;
        write(output + next++, key, sa, sb);
    }
    sizes[blockIdx.x] = next;
    while (next < Total) write(output + next++, -1, -1, -1);
}

// Optimized kernel.
__global__ void parallel_union(const int* a, const int* b, Merged* output, int* sizes) {
    __shared__ int keys_a[Length], keys_b[Length];
    __shared__ Entry merged[Total];
    __shared__ int warp_counts[Threads / 32];
    int t = threadIdx.x, lane = t & 31, warp = t / 32;
    a += blockIdx.x * Length;
    b += blockIdx.x * Length;
    output += blockIdx.x * Total;
    for (int i = t; i < Length; i += Threads) {
        keys_a[i] = a[i];
        keys_b[i] = b[i];
    }
    __syncthreads();
    int diag = t * EntriesPerThread, lo = max(0, diag - Length), hi = min(diag, Length);
    // A wins ties. Find the stable co-rank of the first output of this lane.
    while (lo < hi) {
        int mid = (lo + hi) / 2, j = diag - mid;
        if (j > 0 && mid < Length && keys_b[j - 1] >= keys_a[mid])
            lo = mid + 1;
        else
            hi = mid;
    }
    int i = lo, j = diag - lo;
#pragma unroll
    for (int n = 0; n < EntriesPerThread; ++n) {
        int av = i < Length ? keys_a[i] : INT_MAX, bv = j < Length ? keys_b[j] : INT_MAX;
        if (av <= bv) {
            merged[diag + n] = {av, i};
            ++i;
        } else {
            merged[diag + n] = {bv, Length + j};
            ++j;
        }
    }
    __syncthreads();
    int flags[EntriesPerThread], count = 0;
#pragma unroll
    for (int n = 0; n < EntriesPerThread; ++n) {
        int p = diag + n;
        flags[n] = p == 0 || merged[p - 1].key != merged[p].key;
        count += flags[n];
    }
    int prefix = count;
#pragma unroll
    for (int d = 1; d < 32; d *= 2) {
        int other = __shfl_up_sync(0xffffffff, prefix, d);
        if (lane >= d) prefix += other;
    }
    if (lane == 31) warp_counts[warp] = prefix;
    __syncthreads();
    int base = prefix - count, total = 0;
#pragma unroll
    for (int w = 0; w < Threads / 32; ++w) {
        int c = warp_counts[w];
        if (w < warp) base += c;
        total += c;
    }
#pragma unroll
    for (int n = 0; n < EntriesPerThread; ++n)
        if (flags[n]) {
            int p = diag + n;
            Entry first = merged[p];
            int sa = first.slot < Length ? first.slot : -1;
            int sb = first.slot >= Length ? first.slot - Length : -1;
            if (p + 1 < Total && merged[p + 1].key == first.key) {
                // A precedes B at a tie, including ties crossing a thread boundary.
                sb = merged[p + 1].slot - Length;
            }
            write(output + base++, first.key, sa, sb);
        }
    if (t == 0) sizes[blockIdx.x] = total;
    for (int p = total + t; p < Total; p += Threads) write(output + p, -1, -1, -1);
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
    std::vector<int> a(Lists * Length), b(a.size()), sizes(Lists);
    std::vector<Merged> expected(Lists * Total, {-1, -1, -1});
    for (int x = 0; x < Lists; ++x) {
        for (int i = 0; i < Length; ++i) {
            a[x * Length + i] = i * (2 + x % 3);
            b[x * Length + i] = i * (2 + (x / 3) % 3) + x % 7;
        }
        // Independent host map: each unique key has one slot from each input.
        std::vector<int> keys(a.begin() + x * Length, a.begin() + (x + 1) * Length);
        keys.insert(keys.end(), b.begin() + x * Length, b.begin() + (x + 1) * Length);
        std::sort(keys.begin(), keys.end());
        keys.erase(std::unique(keys.begin(), keys.end()), keys.end());
        sizes[x] = keys.size();
        for (size_t i = 0; i < keys.size(); ++i) {
            int key = keys[i];
            auto xa = std::lower_bound(a.begin() + x * Length, a.begin() + (x + 1) * Length, key);
            auto xb = std::lower_bound(b.begin() + x * Length, b.begin() + (x + 1) * Length, key);
            expected[x * Total + i] = {key,
                                       xa != a.begin() + (x + 1) * Length && *xa == key ? int(xa - a.begin()) - x * Length : -1,
                                       xb != b.begin() + (x + 1) * Length && *xb == key ? int(xb - b.begin()) - x * Length : -1};
        }
    }
    bench::DeviceBuffer<int> da(a), db(b), ds(Lists);
    bench::DeviceBuffer<Merged> out(expected.size());
    auto opt = bench::options(argc, argv);
    int calls[2] = {};
    auto launch = [&](bool parallel) {
        if (calls[parallel]++ == 0 && opt.profile.empty()) {
            CUDA_CHECK(cudaMemset(out.data(), 0x99, expected.size() * sizeof(Merged)));
            ds.poison();
        }
        if (parallel)
            parallel_union<<<Lists, Threads>>>(da.data(), db.data(), out.data(), ds.data());
        else
            serial_union<<<Lists, Threads>>>(da.data(), db.data(), out.data(), ds.data());
    };
    bench::compare(
        "parallel-merge-path",
        opt,
        [&] { launch(false); },
        [&] { launch(true); },
        [&](const char* variant) {
            bench::verify(ds.download(), sizes, variant);
            auto got = out.download();
            for (size_t i = 0; i < got.size(); ++i) {
                auto x = got[i], y = expected[i];
                if (x.key != y.key || x.a_slot != y.a_slot || x.b_slot != y.b_slot)
                    throw std::runtime_error(std::string(variant) + " merged slot mismatch at " + std::to_string(i));
            }
        });
}
