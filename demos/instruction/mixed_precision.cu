#include "benchmark.cuh"
#include <cuda_fp16.h>
constexpr int Threads=256, Items=8, N=1<<26, Blocks=N/(Threads*Items);

// The same FP32 reduction with contiguous eight-element input packs. FP32
// uses two 128-bit loads, FP16 one 128-bit load, with conversion cost included.
template<bool Narrow>
__global__ void sum_rows(const void* input,float* output) {
  __shared__ float partial[Threads/32];
  int t=threadIdx.x,lane=t&31,i=blockIdx.x*Threads+t;
  float sum=0;
  if constexpr(Narrow) {
    uint4 bits=reinterpret_cast<const uint4*>(input)[i];
    unsigned words[]={bits.x,bits.y,bits.z,bits.w};
#pragma unroll
    for(int j=0;j<4;++j) {
      __half2 h=reinterpret_cast<const __half2&>(words[j]);float2 f=__half22float2(h);sum+=f.x+f.y;
    }
  }else {
    float4 a=reinterpret_cast<const float4*>(input)[2*i],b=reinterpret_cast<const float4*>(input)[2*i+1];
    sum=a.x+a.y+a.z+a.w+b.x+b.y+b.z+b.w;
  }
#pragma unroll
  for(int d=16;d;d/=2)sum+=__shfl_down_sync(0xffffffff,sum,d);
  if(!lane)partial[t/32]=sum;__syncthreads();
  if(t<32){sum=lane<Threads/32?partial[lane]:0;
#pragma unroll
    for(int d=16;d;d/=2)sum+=__shfl_down_sync(0xffffffff,sum,d);
    if(!lane)output[blockIdx.x]=sum;}
}
int main(int argc,char** argv) {
  auto host=bench::input(N);std::vector<__half> narrow(N);std::vector<float> expected(Blocks,0);
  for(int i=0;i<N;++i){narrow[i]=__half(host[i]);expected[i/(Threads*Items)]+=host[i];}
  bench::DeviceBuffer<float> wide(host),output(Blocks);bench::DeviceBuffer<__half> compact(narrow);
  bench::compare("mixed-precision",bench::options(argc,argv),
      [&]{sum_rows<false><<<Blocks,Threads>>>(wide.data(),output.data());},
      [&]{sum_rows<true><<<Blocks,Threads>>>(compact.data(),output.data());},output,expected);
}
