#include "benchmark.cuh"
#include <cuda_fp4.h>
#include <cuda_fp6.h>
#include <cuda_fp8.h>
#include <cstdint>
#include <type_traits>
#ifndef PACK_FORMAT
#define PACK_FORMAT 0
#endif
#if PACK_FORMAT==0
#define PAIR_SUFFIX "e2m1x2"
#define FOUR_SUFFIX "e2m1x4"
#elif PACK_FORMAT==1
#define PAIR_SUFFIX "e2m3x2"
#define FOUR_SUFFIX "e2m3x4"
#elif PACK_FORMAT==2
#define PAIR_SUFFIX "e3m2x2"
#define FOUR_SUFFIX "e3m2x4"
#elif PACK_FORMAT==3
#define PAIR_SUFFIX "e4m3x2"
#define FOUR_SUFFIX "e4m3x4"
#else
#define PAIR_SUFFIX "e5m2x2"
#define FOUR_SUFFIX "e5m2x4"
#endif
using Output=std::conditional_t<PACK_FORMAT==0,uint16_t,uint32_t>;
constexpr int N=1<<22,Threads=256,Bits=PACK_FORMAT==0?4:8;

// Precisely representable values are deliberately used here: both nearest and
// stochastic rounding must return the same code. This experiment isolates the
// four-value conversion instruction; it does not test rounding distributions.
__host__ __device__ uint8_t encode(float x){
  if constexpr(PACK_FORMAT==0)return __nv_cvt_float_to_fp4(x,__NV_E2M1,cudaRoundNearest);
  if constexpr(PACK_FORMAT==1)return __nv_cvt_float_to_fp6(x,__NV_E2M3,cudaRoundNearest);
  if constexpr(PACK_FORMAT==2)return __nv_cvt_float_to_fp6(x,__NV_E3M2,cudaRoundNearest);
  if constexpr(PACK_FORMAT==3)return __nv_cvt_float_to_fp8(x,__NV_SATFINITE,__NV_E4M3);
  return __nv_cvt_float_to_fp8(x,__NV_SATFINITE,__NV_E5M2);
}
__global__ void baseline(const float4* input,Output* output){
  int i=blockIdx.x*blockDim.x+threadIdx.x;float4 x=input[i];
  if constexpr(PACK_FORMAT==0){uint32_t d;
    asm volatile("{.reg .b8 lo,hi; cvt.rn.satfinite." PAIR_SUFFIX ".f32 lo,%1,%2; cvt.rn.satfinite." PAIR_SUFFIX ".f32 hi,%3,%4;mov.b32 %0,{lo,hi,0,0};}":"=r"(d):"f"(x.y),"f"(x.x),"f"(x.w),"f"(x.z));output[i]=Output(d);
  }else{uint16_t lo,hi;
    asm volatile("cvt.rn.satfinite." PAIR_SUFFIX ".f32 %0,%1,%2;":"=h"(lo):"f"(x.y),"f"(x.x));
    asm volatile("cvt.rn.satfinite." PAIR_SUFFIX ".f32 %0,%1,%2;":"=h"(hi):"f"(x.w),"f"(x.z));output[i]=Output(uint32_t(lo)|(uint32_t(hi)<<16));}
}
__global__ void optimized(const float4* input,Output* output){
  int i=blockIdx.x*blockDim.x+threadIdx.x;float4 x=input[i];uint32_t random=uint32_t(i)*1664525u+1013904223u;
  if constexpr(PACK_FORMAT==0){uint16_t d;
    asm volatile("cvt.rs.satfinite." FOUR_SUFFIX ".f32 %0,{%1,%2,%3,%4},%5;":"=h"(d):"f"(x.w),"f"(x.z),"f"(x.y),"f"(x.x),"r"(random));output[i]=d;
  }else{uint32_t d;
    asm volatile("cvt.rs.satfinite." FOUR_SUFFIX ".f32 %0,{%1,%2,%3,%4},%5;":"=r"(d):"f"(x.w),"f"(x.z),"f"(x.y),"f"(x.x),"r"(random));output[i]=Output(d);}
}
int main(int argc,char** argv){
  const float exact[]={0,0.5f,1,1.5f,2,3,4,6,-0.5f,-1,-1.5f,-2,-3,-4,-6};
  std::vector<float> host(N);std::vector<Output> expected(N/4,0);
  for(int i=0;i<N;++i){host[i]=exact[(i*7)%15];expected[i/4]|=Output(uint32_t(encode(host[i]))<<((i%4)*Bits));}
  const char* ids[]={"packed-rs-fp4-x4","packed-rs-fp6-e2m3-x4","packed-rs-fp6-e3m2-x4","packed-rs-fp8-e4m3-x4","packed-rs-fp8-e5m2-x4"};
  bench::DeviceBuffer<float> input(host);bench::DeviceBuffer<Output> output(expected.size());
  bench::compare(ids[PACK_FORMAT],bench::options(argc,argv),
      [&]{baseline<<<N/4/Threads,Threads>>>(reinterpret_cast<float4*>(input.data()),output.data());},
      [&]{optimized<<<N/4/Threads,Threads>>>(reinterpret_cast<float4*>(input.data()),output.data());},output,expected);
}
