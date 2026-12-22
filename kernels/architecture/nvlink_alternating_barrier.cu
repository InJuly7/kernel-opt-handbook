#include <cuda_runtime.h>
#include <cuda_profiler_api.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>
#include <array>
#include <memory>

// Baseline: separate publish and consume kernels. Optimized: persistent communication with alternating barrier slots.

// Inline PTX instruction macros.
#define RED_RELEASE_SYS_GLOBAL_ADD_S32(s0, s1) asm volatile("red.release.sys.global.add.s32 [%0],%1;" ::"l"(s0), "r"(s1) : "memory")
#define LD_ACQUIRE_SYS_GLOBAL_S32(d, s0) asm volatile("ld.acquire.sys.global.s32 %0,[%1];" : "=r"(d) : "l"(s0) : "memory")
#define LD_GLOBAL_CG_U32(d, s0) asm volatile("ld.global.cg.u32 %0,[%1];" : "=r"(d) : "l"(s0) : "memory")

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
        // Both ranks must make progress together. NCU application-range replay
        // profiles the complete phase sequence without serializing the kernels.
        CUDA_CHECK(cudaSetDevice(0));
        CUDA_CHECK(cudaProfilerStart());
        if (opt.profile == "baseline")
            baseline();
        else
            optimized();
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaProfilerStop());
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
namespace multi {
inline void select(int device) { CUDA_CHECK(cudaSetDevice(device)); }
inline void enable_peers(int ranks) {
    int count;
    CUDA_CHECK(cudaGetDeviceCount(&count));
    if (count < ranks) throw std::runtime_error("not enough visible GPUs");
    for (int source = 0; source < ranks; ++source) {
        select(source);
        for (int peer = 0; peer < ranks; ++peer) {
            if (source == peer) continue;
            int allowed;
            CUDA_CHECK(cudaDeviceCanAccessPeer(&allowed, source, peer));
            if (!allowed) throw std::runtime_error("peer access unavailable on this topology");
            auto status = cudaDeviceEnablePeerAccess(peer, 0);
            if (status == cudaErrorPeerAccessAlreadyEnabled)
                cudaGetLastError();
            else
                CUDA_CHECK(status);
        }
    }
    select(0);
}
inline void synchronize(int ranks) {
    for (int rank = 0; rank < ranks; ++rank) {
        select(rank);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaDeviceSynchronize());
    }
    select(0);
}
template <typename T, int Ranks>
class Buffers {
   public:
    explicit Buffers(size_t size) : size_(size) {
        for (int rank = 0; rank < Ranks; ++rank) {
            select(rank);
            CUDA_CHECK(cudaMalloc(&pointers_[rank], size * sizeof(T)));
        }
        select(0);
    }
    ~Buffers() {
        for (int rank = 0; rank < Ranks; ++rank) {
            select(rank);
            cudaFree(pointers_[rank]);
        }
        select(0);
    }
    Buffers(const Buffers&) = delete;
    Buffers& operator=(const Buffers&) = delete;
    T* pointer(int rank) const { return pointers_[rank]; }
    void upload(int rank, const std::vector<T>& data) {
        if (data.size() != size_) throw std::runtime_error("invalid input size");
        select(rank);
        CUDA_CHECK(cudaMemcpy(pointers_[rank], data.data(), size_ * sizeof(T), cudaMemcpyHostToDevice));
        select(0);
    }
    std::vector<T> download(int rank) const {
        std::vector<T> data(size_);
        select(rank);
        CUDA_CHECK(cudaMemcpy(data.data(), pointers_[rank], size_ * sizeof(T), cudaMemcpyDeviceToHost));
        select(0);
        return data;
    }

   private:
    size_t size_;
    std::array<T*, Ranks> pointers_{};
};
}  // namespace multi

constexpr int Ranks = 2, Threads = 128, Phases = 16;

__host__ __device__ unsigned value(int rank, int phase, int lane) { return unsigned(rank * 104729 + phase * 257 + lane) * 313u + 17u; }

__global__ void publish(int rank, int phase, unsigned* payload) { payload[phase * Threads + threadIdx.x] = value(rank, phase, threadIdx.x); }
__global__ void consume(int phase, const unsigned* local, const unsigned* peer, unsigned* output) {
    int i = phase * Threads + threadIdx.x;
    output[i] = local[i] + peer[i] * 3u;
}

__global__ void persistent(int rank, unsigned* local, const unsigned* peer, unsigned* output, int* own_signal, int* peer_signal) {
    for (int phase = 0; phase < Phases; ++phase) {
        int i = phase * Threads + threadIdx.x;
        local[i] = value(rank, phase, threadIdx.x);
        __syncthreads();
        if (threadIdx.x == 0) {
            int slot = phase & 1, delta = (phase & 2) ? -1 : 1, target = delta == 1 ? Ranks : 0;
            // Distinct slots prevent a fast rank from resetting the previous phase
            // before the slower rank observes it. The +1/-1 cycle needs no clearing.
            RED_RELEASE_SYS_GLOBAL_ADD_S32(own_signal + slot, delta);
            RED_RELEASE_SYS_GLOBAL_ADD_S32(peer_signal + slot, delta);
            int seen;
            do {
                LD_ACQUIRE_SYS_GLOBAL_S32(seen, own_signal + slot);
            } while (seen != target);
        }
        __syncthreads();
        unsigned other;
        LD_GLOBAL_CG_U32(other, peer + i);
        output[i] = local[i] + other * 3u;
        __syncthreads();
    }
}

int main(int argc, char** argv) {
    multi::enable_peers(Ranks);
    for (int rank = 0; rank < Ranks; ++rank) {
        int supported;
        CUDA_CHECK(cudaDeviceGetP2PAttribute(&supported, cudaDevP2PAttrNativeAtomicSupported, rank, rank ^ 1));
        if (!supported) throw std::runtime_error("native peer atomics unavailable");
    }
    constexpr int Count = Phases * Threads;
    multi::Buffers<unsigned, Ranks> payload(Count), result(Count);
    multi::Buffers<int, Ranks> signal(2);
    std::vector<unsigned> expect[Ranks];
    for (int rank = 0; rank < Ranks; ++rank) {
        signal.upload(rank, std::vector<int>(2, 0));
        expect[rank].resize(Count);
        for (int p = 0; p < Phases; ++p)
            for (int t = 0; t < Threads; ++t) expect[rank][p * Threads + t] = value(rank, p, t) + 3u * value(rank ^ 1, p, t);
    }
    auto baseline = [&] {
        for (int p = 0; p < Phases; ++p) {
            for (int rank = 0; rank < Ranks; ++rank) {
                multi::select(rank);
                publish<<<1, Threads>>>(rank, p, payload.pointer(rank));
            }
            multi::synchronize(Ranks);
            for (int rank = 0; rank < Ranks; ++rank) {
                multi::select(rank);
                consume<<<1, Threads>>>(p, payload.pointer(rank), payload.pointer(rank ^ 1), result.pointer(rank));
            }
            multi::synchronize(Ranks);
        }
    };
    auto optimized = [&] {
        for (int rank = 0; rank < Ranks; ++rank) {
            multi::select(rank);
            persistent<<<1, Threads>>>(rank,
                                       payload.pointer(rank),
                                       payload.pointer(rank ^ 1),
                                       result.pointer(rank),
                                       signal.pointer(rank),
                                       signal.pointer(rank ^ 1));
        }
        multi::synchronize(Ranks);
    };
    auto opt = bench::options(argc, argv);
    int calls[2] = {};
    auto checked = [&](bool overlap) {
        if (calls[overlap]++ == 0 && opt.profile.empty())
            for (int rank = 0; rank < Ranks; ++rank) result.upload(rank, std::vector<unsigned>(Count, 0xffffffffu));
        if (overlap)
            optimized();
        else
            baseline();
    };
    bench::compare(
        "nvlink-alternating-barrier",
        opt,
        [&] { checked(false); },
        [&] { checked(true); },
        [&](const char* variant) {
            for (int rank = 0; rank < Ranks; ++rank) {
                bench::verify(result.download(rank), expect[rank], variant);
                bench::verify(signal.download(rank), std::vector<int>(2, 0), variant);
            }
        });
}
