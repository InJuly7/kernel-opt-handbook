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
#include <cuda.h>
#include <cuda_bf16.h>
#include <cstdint>

// Inline PTX instruction macros.
#define MULTIMEM_LD_REDUCE_RELAXED_SYS_GLOBAL_ADD_ACC_F32_V4_BF16X2(d0, d1, d2, d3, s0)                 \
    asm volatile("multimem.ld_reduce.relaxed.sys.global.add.acc::f32.v4.bf16x2 {%0, %1, %2, %3}, [%4];" \
                 : "=r"(d0), "=r"(d1), "=r"(d2), "=r"(d3)                                               \
                 : "l"(s0)                                                                              \
                 : "memory")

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

// The high-throughput TP all-reduce case uses multiple NVSwitch peers.
// Isolate the load-reduce part on rank 0; both paths produce one BF16 result.
constexpr int Ranks = 8, Threads = 256, Words = 1 << 22;
constexpr size_t Bytes = size_t(Words) * sizeof(uint4);

void driver(CUresult status) {
    if (status != CUDA_SUCCESS) {
        const char* message = nullptr;
        cuGetErrorString(status, &message);
        throw std::runtime_error(message ? message : "CUDA driver call failed");
    }
}

class Multicast {
   public:
    Multicast() {
        driver(cuInit(0));
        CUmulticastObjectProp prop{};
        prop.numDevices = Ranks;
        prop.size = Bytes;
        size_t granularity;
        driver(cuMulticastGetGranularity(&granularity, &prop, CU_MULTICAST_GRANULARITY_RECOMMENDED));
        size_ = (Bytes + granularity - 1) / granularity * granularity;
        prop.size = size_;
        driver(cuMulticastCreate(&object_, &prop));
        for (int r = 0; r < Ranks; ++r) driver(cuMulticastAddDevice(object_, r));
        CUmemAccessDesc access[Ranks]{};
        for (int r = 0; r < Ranks; ++r) {
            access[r].location.type = CU_MEM_LOCATION_TYPE_DEVICE;
            access[r].location.id = r;
            access[r].flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
        }
        for (int r = 0; r < Ranks; ++r) {
            CUmemAllocationProp allocation{};
            allocation.type = CU_MEM_ALLOCATION_TYPE_PINNED;
            allocation.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
            allocation.location.id = r;
            driver(cuMemCreate(&memory_[r], size_, &allocation, 0));
            driver(cuMulticastBindMem(object_, 0, memory_[r], 0, size_, 0));
            driver(cuMemAddressReserve(&unicast_[r], size_, granularity, 0, 0));
            driver(cuMemMap(unicast_[r], size_, 0, memory_[r], 0));
            driver(cuMemSetAccess(unicast_[r], size_, access, Ranks));
        }
        driver(cuMemAddressReserve(&multicast_, size_, granularity, 0, 0));
        driver(cuMemMap(multicast_, size_, 0, object_, 0));
        driver(cuMemSetAccess(multicast_, size_, access, Ranks));
    }
    ~Multicast() {
        multi::select(0);
        cuMemUnmap(multicast_, size_);
        cuMemAddressFree(multicast_, size_);
        for (int r = 0; r < Ranks; ++r) {
            cuMemUnmap(unicast_[r], size_);
            cuMemAddressFree(unicast_[r], size_);
            cuMulticastUnbind(object_, r, 0, size_);
            cuMemRelease(memory_[r]);
        }
        cuMemRelease(object_);
    }
    void upload(int rank, const std::vector<uint32_t>& data) {
        multi::select(rank);
        CUDA_CHECK(cudaMemcpy(reinterpret_cast<void*>(unicast_[rank]), data.data(), Bytes, cudaMemcpyHostToDevice));
        multi::select(0);
    }
    const uint4* local(int r) const { return reinterpret_cast<const uint4*>(unicast_[r]); }
    const uint4* joined() const { return reinterpret_cast<const uint4*>(multicast_); }

   private:
    size_t size_ = 0;
    CUmemGenericAllocationHandle object_{}, memory_[Ranks]{};
    CUdeviceptr unicast_[Ranks]{}, multicast_{};
};

struct Inputs {
    const uint4* ranks[Ranks];
};

__host__ __device__ uint32_t pack(float lo, float hi) {
    return uint32_t(__bfloat16_as_ushort(__float2bfloat16(lo))) | (uint32_t(__bfloat16_as_ushort(__float2bfloat16(hi))) << 16);
}

__device__ float2 unpack(uint32_t bits) {
    return make_float2(__bfloat162float(__ushort_as_bfloat16(static_cast<unsigned short>(bits))),
                       __bfloat162float(__ushort_as_bfloat16(static_cast<unsigned short>(bits >> 16))));
}

// Baseline kernel.
__global__ void unicast_reduce(Inputs inputs, uint4* out) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    uint4 first = inputs.ranks[0][i];
    float2 sum[4] = {unpack(first.x), unpack(first.y), unpack(first.z), unpack(first.w)};
#pragma unroll
    for (int rank = 1; rank < Ranks; ++rank) {
        uint4 v = inputs.ranks[rank][i];
        uint32_t words[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 value = unpack(words[j]);
            sum[j].x += value.x;
            sum[j].y += value.y;
        }
    }
    // Match multimem's FP32 accumulator and single final BF16 rounding.
    out[i] = make_uint4(pack(sum[0].x, sum[0].y), pack(sum[1].x, sum[1].y), pack(sum[2].x, sum[2].y), pack(sum[3].x, sum[3].y));
}

// Optimized kernel.
__global__ void multicast_reduce(const uint4* joined, uint4* out) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    uint4 result;
    MULTIMEM_LD_REDUCE_RELAXED_SYS_GLOBAL_ADD_ACC_F32_V4_BF16X2(result.x, result.y, result.z, result.w, joined + i);
    out[i] = result;
}

// Dyadic BF16 inputs make the FP32 sum order-independent, including
// cancellation and values requiring final BF16 rounding.
float2 input_value(size_t i, int rank) {
    float scale = rank == 0 ? 4.0f : 0.125f;
    return make_float2((int((i + 3 * rank) % 19) - 9) * scale, (int((i + 5 * rank) % 13) - 6) * scale);
}

int main(int argc, char** argv) {
    multi::enable_peers(Ranks);
    Multicast buffers;
    Inputs inputs{};
    std::vector<uint32_t> host(Words * 4), expected(host.size());
    std::vector<float2> reference(host.size(), make_float2(0.0f, 0.0f));
    for (int rank = 0; rank < Ranks; ++rank) {
        for (size_t i = 0; i < host.size(); ++i) {
            float2 v = input_value(i, rank);
            host[i] = pack(v.x, v.y);
            reference[i].x += v.x;
            reference[i].y += v.y;
        }
        buffers.upload(rank, host);
        inputs.ranks[rank] = buffers.local(rank);
    }
    for (size_t i = 0; i < expected.size(); ++i) expected[i] = pack(reference[i].x, reference[i].y);
    multi::synchronize(Ranks);
    bench::DeviceBuffer<uint32_t> output(expected.size());
    auto out = reinterpret_cast<uint4*>(output.data());
    bench::compare(
        "nvlink-multimem-reduce",
        bench::options(argc, argv),
        [&] { unicast_reduce<<<Words / Threads, Threads>>>(inputs, out); },
        [&] { multicast_reduce<<<Words / Threads, Threads>>>(buffers.joined(), out); },
        output,
        expected);
}
