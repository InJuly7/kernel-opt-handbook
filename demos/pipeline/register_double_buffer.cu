#include "benchmark.cuh"
constexpr int Threads=32, Blocks=128, Tiles=256;

__device__ __forceinline__ float read_shared(float* address) {
  float value;
  unsigned ptr=static_cast<unsigned>(__cvta_generic_to_shared(address));
  asm volatile("ld.shared.f32 %0,[%1];":"=f"(value):"r"(ptr):"memory");
  return value;
}
__device__ __forceinline__ float compute(float acc,float a,float b) {
#pragma unroll
  for(int i=0;i<8;++i) acc=__fmaf_rn(a,b,acc);
  return acc;
}

template<bool Double>
__global__ void fragments(const float* input,float* output) {
  __shared__ float s[Tiles][Threads];
  int t=threadIdx.x;
  for(int k=0;k<Tiles;++k) s[k][t]=input[(blockIdx.x*Tiles+k)*Threads+t];
  __syncthreads();
  float acc=0;
  if constexpr(Double) {
    float a=read_shared(&s[0][t]),b=read_shared(&s[0][(t+1)%Threads]);
    for(int k=0;k<Tiles-1;++k) {
      float next_a=read_shared(&s[k+1][t]),next_b=read_shared(&s[k+1][(t+1)%Threads]);
      acc=compute(acc,a,b);a=next_a;b=next_b;
    }
    acc=compute(acc,a,b);
  } else {
    for(int k=0;k<Tiles;++k) {
      float a=read_shared(&s[k][t]),b=read_shared(&s[k][(t+1)%Threads]);
      acc=compute(acc,a,b);
    }
  }
  output[blockIdx.x*Threads+t]=acc;
}

int main(int argc,char** argv) {
  auto host=bench::input(Blocks*Threads*Tiles);
  std::vector<float> expected(Blocks*Threads,0);
  for(int block=0;block<Blocks;++block)for(int t=0;t<Threads;++t)
    for(int k=0;k<Tiles;++k)for(int j=0;j<8;++j)
      expected[block*Threads+t]=std::fma(host[(block*Tiles+k)*Threads+t],host[(block*Tiles+k)*Threads+(t+1)%Threads],expected[block*Threads+t]);
  bench::DeviceBuffer<float> input(host),output(expected.size());
  bench::compare("register-double-buffer",bench::options(argc,argv),
      [&]{fragments<false><<<Blocks,Threads>>>(input.data(),output.data());},
      [&]{fragments<true><<<Blocks,Threads>>>(input.data(),output.data());},output,expected);
}
