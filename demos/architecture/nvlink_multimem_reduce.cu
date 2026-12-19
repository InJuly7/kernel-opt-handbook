#include "multigpu.cuh"
#include <cuda.h>
#include <cuda_bf16.h>
#include <cstdint>

constexpr int Ranks = 2, Threads = 256, Words = 1 << 22;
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

__device__ unsigned add_bf16x2(unsigned a, unsigned b) {
  unsigned r;
  asm("add.rn.bf16x2 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b));
  return r;
}

__global__ void unicast_reduce(const uint4* a, const uint4* b, uint4* out) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  uint4 x = a[i], y = b[i];
  out[i] = make_uint4(add_bf16x2(x.x, y.x), add_bf16x2(x.y, y.y),
                      add_bf16x2(x.z, y.z), add_bf16x2(x.w, y.w));
}

__global__ void multicast_reduce(const uint4* joined, uint4* out) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  uint4 result;
  asm volatile("multimem.ld_reduce.relaxed.sys.global.add.acc::f32.v4.bf16x2 {%0, %1, %2, %3}, [%4];"
      : "=r"(result.x), "=r"(result.y), "=r"(result.z), "=r"(result.w) : "l"(joined + i) : "memory");
  out[i] = result;
}

uint32_t pack(float lo, float hi) {
  return uint32_t(__bfloat16_as_ushort(__float2bfloat16(lo)))
      | (uint32_t(__bfloat16_as_ushort(__float2bfloat16(hi))) << 16);
}

int main(int argc, char** argv) {
  multi::enable_peers(Ranks);
  std::vector<uint32_t> a(Words * 4), b(a.size()), expected(a.size());
  for (size_t i = 0; i < a.size(); ++i) {
    float x = int(i % 19) - 9, y = int(i % 13) - 6;
    float p = int(i % 11) - 5, q = int(i % 7) - 3;
    a[i] = pack(x, y); b[i] = pack(p, q); expected[i] = pack(x + p, y + q);
  }
  Multicast buffers;
  buffers.upload(0, a);
  buffers.upload(1, b);
  multi::synchronize(Ranks);
  bench::DeviceBuffer<uint32_t> output(expected.size());
  auto out = reinterpret_cast<uint4*>(output.data());
  bench::compare("nvlink-multimem-reduce", bench::options(argc, argv),
      [&] { unicast_reduce<<<Words / Threads, Threads>>>(buffers.local(0), buffers.local(1), out); },
      [&] { multicast_reduce<<<Words / Threads, Threads>>>(buffers.joined(), out); },
      output, expected);
}
