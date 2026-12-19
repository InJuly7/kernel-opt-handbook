#include "copy.cuh"
constexpr int Threads=128, Blocks=256, Tiles=128;

__device__ __forceinline__ float compute(float sum,float x) {
#pragma unroll
  for(int i=0;i<16;++i) sum=__fmaf_rn(sum,0.96875f,x);
  return sum;
}

template<bool Prefetch>
__global__ void stream(const float* input,float* output) {
  int i=blockIdx.x*blockDim.x+threadIdx.x;
  const int stride=Blocks*Threads;
  float sum=0;
  if constexpr(Prefetch) {
    float current=copy_demo::scalar_load(input+i);
    for(int tile=0;tile<Tiles-1;++tile) {
      float next=copy_demo::scalar_load(input+(tile+1)*stride+i);
      sum=compute(sum,current);
      current=next;
    }
    sum=compute(sum,current);
  } else {
    for(int tile=0;tile<Tiles;++tile) {
      float current=copy_demo::scalar_load(input+tile*stride+i);
      sum=compute(sum,current);
    }
  }
  output[i]=sum;
}

int main(int argc,char** argv) {
  auto host=bench::input(Blocks*Threads*Tiles);
  std::vector<float> expected(Blocks*Threads,0);
  for(int i=0;i<Blocks*Threads;++i)
    for(int tile=0;tile<Tiles;++tile)
      for(int j=0;j<16;++j) expected[i]=std::fma(expected[i],0.96875f,host[tile*Blocks*Threads+i]);
  bench::DeviceBuffer<float> input(host),output(expected.size());
  bench::compare("software-prefetch",bench::options(argc,argv),
      [&]{stream<false><<<Blocks,Threads>>>(input.data(),output.data());},
      [&]{stream<true><<<Blocks,Threads>>>(input.data(),output.data());},output,expected);
}
