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
#include <array>
#include <memory>
#include <cuda/atomic>

// Baseline: remote payload store + separate release flag. Optimized: remote
// release of the payload itself, with a reserved negative-zero bit pattern.
// The receiver resets its slot after consumption; both paths recycle safely.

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
    // Verify the final output and both readiness buffers after hundreds of
    // timed slot reuses. This check is outside the CUDA Event measurements.
    verify_output("post-timing");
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
template <typename T>
class DeviceBuffer {
   public:
    DeviceBuffer(int device, size_t count) : device_(device) {
        int previous;
        CUDA_CHECK(cudaGetDevice(&previous));
        select(device_);
        buffer_ = std::make_unique<bench::DeviceBuffer<T>>(count);
        select(previous);
    }
    DeviceBuffer(int device, const std::vector<T>& values) : DeviceBuffer(device, values.size()) {
        int previous;
        CUDA_CHECK(cudaGetDevice(&previous));
        select(device_);
        CUDA_CHECK(cudaMemcpy(buffer_->data(), values.data(), values.size() * sizeof(T), cudaMemcpyHostToDevice));
        select(previous);
    }
    ~DeviceBuffer() {
        int previous;
        CUDA_CHECK(cudaGetDevice(&previous));
        select(device_);
        buffer_.reset();
        select(previous);
    }
    T* data() const { return buffer_->data(); }
    std::vector<T> download() const {
        int previous;
        CUDA_CHECK(cudaGetDevice(&previous));
        select(device_);
        auto result = buffer_->download();
        select(previous);
        return result;
    }

   private:
    int device_;
    std::unique_ptr<bench::DeviceBuffer<T>> buffer_;
};
}  // namespace multi

constexpr int Ranks = 2, Count = 1 << 19, Threads = 256;
constexpr unsigned Empty = 0x80000000u, Ready = 1u;
using Word = cuda::atomic_ref<unsigned, cuda::thread_scope_system>;

// Reserve the FP32 negative-zero bit pattern, as in the Lamport scatter path.
// Canonicalizing negative zero to positive zero preserves numeric semantics.
__host__ __device__ unsigned payload_value(unsigned input, unsigned epoch) {
    unsigned bits = input + epoch;
    return bits == Empty ? 0u : bits;
}

__global__ void publish_flags(const unsigned* input, unsigned* values, unsigned* flags, unsigned epoch) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    values[i] = payload_value(input[i], epoch);
    Word(flags[i]).store(Ready, cuda::memory_order_release);
}

__global__ void receive_flags(const unsigned* values, unsigned* flags, unsigned* output) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    while (Word(flags[i]).load(cuda::memory_order_acquire) != Ready) {
    }
    output[i] = values[i];
    Word(flags[i]).store(Empty, cuda::memory_order_relaxed);
}

// The payload is the readiness word, so each element crosses NVLink once.
__global__ void publish_data(const unsigned* input, unsigned* records, unsigned epoch) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    Word(records[i]).store(payload_value(input[i], epoch), cuda::memory_order_release);
}

__global__ void receive_data(unsigned* records, unsigned* output) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned value;
    do {
        value = Word(records[i]).load(cuda::memory_order_acquire);
    } while (value == Empty);
    output[i] = value;
    Word(records[i]).store(Empty, cuda::memory_order_relaxed);
}

int main(int argc, char** argv) {
    multi::enable_peers(Ranks);
    int atomic_supported;
    CUDA_CHECK(cudaDeviceGetP2PAttribute(&atomic_supported, cudaDevP2PAttrNativeAtomicSupported, 0, 1));
    if (!atomic_supported) throw std::runtime_error("peer native atomics are required");
    std::vector<unsigned> host(Count);
    for (int i = 0; i < Count; ++i) host[i] = unsigned(i) * 17u + 42u;
    host[0] = Empty - 1;
    host[1] = Empty - 2;
    multi::select(0);
    bench::DeviceBuffer<unsigned> input(host);
    std::vector<unsigned> empty(Count, Empty);
    // Scatter into the receiver's memory as in the real two-shot path.
    multi::DeviceBuffer<unsigned> values(1, Count), flags(1, empty), records(1, empty), output(1, empty);
    unsigned epoch = 0;
    auto opts = bench::options(argc, argv);
    auto verify = [&](const char* variant) {
        auto expected = host;
        for (auto& v : expected) v = payload_value(v, epoch);
        bench::verify(output.download(), expected, variant);
        bench::verify(flags.download(), empty, "flag reset");
        bench::verify(records.download(), empty, "payload reset");
    };
    bench::compare(
        "lamport-data-readiness",
        opts,
        [&] {
            ++epoch;
            multi::select(0);
            publish_flags<<<Count / Threads, Threads>>>(input.data(), values.data(), flags.data(), epoch);
            // In profiling mode, let publication finish before replaying the
            // consuming kernel so replay cannot wait for an unscheduled producer.
            if (!opts.profile.empty()) CUDA_CHECK(cudaDeviceSynchronize());
            multi::select(1);
            receive_flags<<<Count / Threads, Threads>>>(values.data(), flags.data(), output.data());
            multi::synchronize(Ranks);
        },
        [&] {
            ++epoch;
            multi::select(0);
            publish_data<<<Count / Threads, Threads>>>(input.data(), records.data(), epoch);
            if (!opts.profile.empty()) CUDA_CHECK(cudaDeviceSynchronize());
            multi::select(1);
            receive_data<<<Count / Threads, Threads>>>(records.data(), output.data());
            multi::synchronize(Ranks);
        },
        verify);
}
