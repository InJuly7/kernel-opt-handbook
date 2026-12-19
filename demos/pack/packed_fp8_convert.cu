#include "benchmark.cuh"
#include <cuda_fp8.h>
#include <cstdint>
#ifndef FORMAT_E5M2
#define FORMAT_E5M2 0
#endif
#ifndef DECODE_FP8
#define DECODE_FP8 0
#endif
constexpr int N=1<<22,Threads=256;
#if FORMAT_E5M2
constexpr auto Format=__NV_E5M2;
#define FP8_SUFFIX "e5m2x2"
#else
constexpr auto Format=__NV_E4M3;
#define FP8_SUFFIX "e4m3x2"
#endif

__global__ void encode_baseline(const float* input,uint8_t* output){
  int i=blockIdx.x*blockDim.x+threadIdx.x;
  output[i]=__nv_cvt_float_to_fp8(input[i],__NV_SATFINITE,Format);
}
__global__ void encode_optimized(const float2* input,uint16_t* output){
  int i=blockIdx.x*blockDim.x+threadIdx.x;float2 x=input[i];uint16_t p;
  asm volatile("cvt.rn.satfinite." FP8_SUFFIX ".f32 %0,%1,%2;":"=h"(p):"f"(x.y),"f"(x.x));output[i]=p;
}
__global__ void decode_baseline(const uint8_t* input,uint16_t* output){
  int i=blockIdx.x*blockDim.x+threadIdx.x;
  output[i]=__nv_cvt_fp8_to_halfraw(input[i],Format).x;
}
__global__ void decode_optimized(const uint16_t* input,uint32_t* output){
  int i=blockIdx.x*blockDim.x+threadIdx.x;uint32_t p;
  asm volatile("cvt.rn.f16x2." FP8_SUFFIX " %0,%1;":"=r"(p):"h"(input[i]));output[i]=p;
}
int main(int argc,char** argv){
  auto host=bench::input(N);std::vector<uint8_t> encoded(N);
  for(int i=0;i<N;++i){host[i]*=17;encoded[i]=__nv_cvt_float_to_fp8(host[i],__NV_SATFINITE,Format);}
  const std::string id=std::string("packed-fp8-")+(DECODE_FP8?"decode-":"encode-")+(FORMAT_E5M2?"e5m2":"e4m3");
  if constexpr(DECODE_FP8){
    std::vector<uint16_t> expected(N);for(int i=0;i<N;++i)expected[i]=__nv_cvt_fp8_to_halfraw(encoded[i],Format).x;
    bench::DeviceBuffer<uint8_t> input(encoded);bench::DeviceBuffer<uint16_t> output(N);
    bench::compare(id.c_str(),bench::options(argc,argv),
      [&]{decode_baseline<<<N/Threads,Threads>>>(input.data(),output.data());},
      [&]{decode_optimized<<<N/2/Threads,Threads>>>(reinterpret_cast<uint16_t*>(input.data()),reinterpret_cast<uint32_t*>(output.data()));},output,expected);
  }else{
    bench::DeviceBuffer<float> input(host);bench::DeviceBuffer<uint8_t> output(N);
    bench::compare(id.c_str(),bench::options(argc,argv),
      [&]{encode_baseline<<<N/Threads,Threads>>>(input.data(),output.data());},
      [&]{encode_optimized<<<N/2/Threads,Threads>>>(reinterpret_cast<const float2*>(input.data()),reinterpret_cast<uint16_t*>(output.data()));},output,encoded);
  }
}
