#include "multigpu.cuh"
#include <cuda/atomic>

constexpr int Ranks = 2, Count = 1 << 19, Threads = 256;
using Flag = cuda::atomic_ref<unsigned, cuda::thread_scope_system>;
using Record = cuda::atomic_ref<unsigned long long, cuda::thread_scope_system>;

__global__ void publish_flags(const unsigned* input, unsigned* values, unsigned* flags, unsigned epoch) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  values[i] = input[i] + epoch;
  Flag(flags[i]).store(epoch, cuda::memory_order_release);
}

__global__ void receive_flags(const unsigned* values, unsigned* flags, unsigned* output, unsigned epoch) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  while (Flag(flags[i]).load(cuda::memory_order_acquire) != epoch) {}
  output[i] = values[i];
}

// Publish payload and readiness together as one 64-bit system-scope record.
// The epoch makes reuse safe and avoids reserving a numeric FP value as a
// sentinel; it is a general Lamport-style data-as-signal implementation.
__global__ void publish_records(const unsigned* input, unsigned long long* records, unsigned epoch) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  unsigned long long record = (static_cast<unsigned long long>(epoch) << 32) | (input[i] + epoch);
  Record(records[i]).store(record, cuda::memory_order_release);
}

__global__ void receive_records(unsigned long long* records, unsigned* output, unsigned epoch) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  unsigned long long value;
  do { value = Record(records[i]).load(cuda::memory_order_acquire); } while ((value >> 32) != epoch);
  output[i] = static_cast<unsigned>(value);
}

int main(int argc, char** argv) {
  multi::enable_peers(Ranks);
  int atomic_supported;
  CUDA_CHECK(cudaDeviceGetP2PAttribute(&atomic_supported, cudaDevP2PAttrNativeAtomicSupported, 1, 0));
  if (!atomic_supported) throw std::runtime_error("peer native atomics are required");
  std::vector<unsigned> host(Count);
  for (int i = 0; i < Count; ++i) host[i] = unsigned(i) * 17u + 42u;
  multi::select(0);
  bench::DeviceBuffer<unsigned> input(host), values(Count), flags(Count);
  bench::DeviceBuffer<unsigned long long> records(Count);
  flags.clear(); records.clear();
  multi::DeviceBuffer<unsigned> output(1, Count);
  unsigned epoch = 0;
  auto opts = bench::options(argc, argv);
  auto verify = [&](const char* variant) {
    auto expected = host;
    for (auto& v : expected) v += epoch;
    bench::verify(output.download(), expected, variant);
  };
  bench::compare("lamport-data-readiness", opts,
      [&] {
        ++epoch;
        multi::select(0);
        publish_flags<<<Count / Threads, Threads>>>(input.data(), values.data(), flags.data(), epoch);
        // In profiling mode, let publication finish before replaying the
        // consuming kernel so replay cannot wait for an unscheduled producer.
        if (!opts.profile.empty()) CUDA_CHECK(cudaDeviceSynchronize());
        multi::select(1);
        receive_flags<<<Count / Threads, Threads>>>(values.data(), flags.data(), output.data(), epoch);
        multi::synchronize(Ranks);
      },
      [&] {
        ++epoch;
        multi::select(0);
        publish_records<<<Count / Threads, Threads>>>(input.data(), records.data(), epoch);
        if (!opts.profile.empty()) CUDA_CHECK(cudaDeviceSynchronize());
        multi::select(1);
        receive_records<<<Count / Threads, Threads>>>(records.data(), output.data(), epoch);
        multi::synchronize(Ranks);
      }, verify);
}
