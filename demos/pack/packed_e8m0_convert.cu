#include "benchmark.cuh"
#include <cuda_fp8.h>
#include <cuda_bf16.h>
#include <cstdint>
#ifndef DECODE_SCALE
#define DECODE_SCALE 0
#endif
constexpr int N=1<<22,Threads=256;
__global__ void encode_baseline(const float* input,uint8_t* output){
  int i=blockIdx.x*blockDim.x+threadIdx.x;output[i]=__nv_cvt_float_to_e8m0(input[i],__NV_SATFINITE,cudaRoundPosInf);
}
__global__ void encode_optimized(const float2* input,uint16_t* output){
  int i=blockIdx.x*blockDim.x+threadIdx.x;float2 x=input[i];uint16_t p;
  asm volatile("cvt.rp.satfinite.ue8m0x2.f32 %0,%1,%2;":"=h"(p):"f"(x.y),"f"(x.x));output[i]=p;
}
__global__ void decode_baseline(const uint8_t* input,uint16_t* output){
  int i=blockIdx.x*blockDim.x+threadIdx.x;output[i]=__nv_cvt_e8m0_to_bf16raw(input[i]).x;
}
__global__ void decode_optimized(const uint16_t* input,uint32_t* output){
  int i=blockIdx.x*blockDim.x+threadIdx.x;uint32_t p;
  asm volatile("cvt.rn.bf16x2.ue8m0x2 %0,%1;":"=r"(p):"h"(input[i]));output[i]=p;
}
int main(int argc,char** argv){
  std::vector<float> host(N);std::vector<uint8_t> encoded(N);
  for(int i=0;i<N;++i){host[i]=std::ldexp(1.125f,i%31-15);encoded[i]=__nv_cvt_float_to_e8m0(host[i],__NV_SATFINITE,cudaRoundPosInf);}
  if constexpr(DECODE_SCALE){std::vector<uint16_t> expected(N);for(int i=0;i<N;++i)expected[i]=__nv_cvt_e8m0_to_bf16raw(encoded[i]).x;
    bench::DeviceBuffer<uint8_t> input(encoded);bench::DeviceBuffer<uint16_t> output(N);
    bench::compare("packed-e8m0-decode",bench::options(argc,argv),
      [&]{decode_baseline<<<N/Threads,Threads>>>(input.data(),output.data());},
      [&]{decode_optimized<<<N/2/Threads,Threads>>>(reinterpret_cast<uint16_t*>(input.data()),reinterpret_cast<uint32_t*>(output.data()));},output,expected);
  }else{bench::DeviceBuffer<float> input(host);bench::DeviceBuffer<uint8_t> output(N);
    bench::compare("packed-e8m0-encode",bench::options(argc,argv),
      [&]{encode_baseline<<<N/Threads,Threads>>>(input.data(),output.data());},
      [&]{encode_optimized<<<N/2/Threads,Threads>>>(reinterpret_cast<float2*>(input.data()),reinterpret_cast<uint16_t*>(output.data()));},output,encoded);}
}
