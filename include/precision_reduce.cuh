#pragma once
#include "benchmark.cuh"
#include <cuda_fp16.h>
#include <cstdint>
#include <type_traits>

namespace precision_reduce {
constexpr int Threads = 256, Items = 8, N = 1 << 25, Blocks = N/(Threads*Items);

template <typename T>
__device__ float read_value(T input) {
  if constexpr (std::is_same_v<T,int8_t>) return float(input) / 128;
  else return float(input);
}

template <typename T>
__global__ void sum_rows(const T* input, float* output) {
  __shared__ float partial[Threads/32];
  int thread = threadIdx.x, lane = thread&31;
  int base = blockIdx.x*Threads*Items+thread;
  float sum=0;
#pragma unroll
  for (int j=0;j<Items;++j) sum += read_value(input[base+j*Threads]);
#pragma unroll
  for (int delta=16;delta;delta/=2) sum+=__shfl_down_sync(0xffffffff,sum,delta);
  if (!lane) partial[thread/32]=sum;
  __syncthreads();
  if (thread<32) {
    sum=lane<Threads/32?partial[lane]:0;
#pragma unroll
    for (int delta=16;delta;delta/=2) sum+=__shfl_down_sync(0xffffffff,sum,delta);
    if (!lane) output[blockIdx.x]=sum;
  }
}

template <typename T>
int run(const char* id,int argc,char** argv) {
  auto host=bench::input(N);
  std::vector<T> narrow(N);
  std::vector<float> expected(Blocks,0);
  for (int i=0;i<N;++i) {
    if constexpr (std::is_same_v<T,int8_t>) narrow[i]=int8_t(host[i]*128);
    else narrow[i]=T(host[i]);
    expected[i/(Threads*Items)]+=host[i];
  }
  bench::DeviceBuffer<float> wide(host), output(Blocks);
  bench::DeviceBuffer<T> compact(narrow);
  bench::compare(id,bench::options(argc,argv),
      [&]{sum_rows<float><<<Blocks,Threads>>>(wide.data(),output.data());},
      [&]{sum_rows<T><<<Blocks,Threads>>>(compact.data(),output.data());},output,expected);
  return 0;
}
}
