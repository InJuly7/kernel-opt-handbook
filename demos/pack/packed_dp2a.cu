#include "benchmark.cuh"
#include <cstdint>
#ifndef HIGH_BYTES
#define HIGH_BYTES 0
#endif
constexpr int N=1<<17,Terms=128,Threads=128;

// Dot-product accumulation reuses packed operands, exposing the two integer
// multiply-accumulates versus a single IDP.2A without DRAM dominating timing.
template<bool Packed>
__global__ void dot(const int* a,const int* b,int* output){
  int i=blockIdx.x*blockDim.x+threadIdx.x,sum=0,x=a[i],y=b[i];
  constexpr int Shift=HIGH_BYTES?16:0;
  int a0=int16_t(x),a1=int16_t(uint32_t(x)>>16),b0=int8_t(uint32_t(y)>>Shift),b1=int8_t(uint32_t(y)>>(Shift+8));
#pragma unroll 4
  for(int j=0;j<Terms;++j){
    if constexpr(Packed){
      if constexpr(HIGH_BYTES)asm volatile("dp2a.hi.s32.s32 %0,%1,%2,%0;":"+r"(sum):"r"(x),"r"(y));
      else asm volatile("dp2a.lo.s32.s32 %0,%1,%2,%0;":"+r"(sum):"r"(x),"r"(y));
    }else{
      asm volatile("mad.lo.s32 %0,%1,%2,%0;":"+r"(sum):"r"(a0),"r"(b0));
      asm volatile("mad.lo.s32 %0,%1,%2,%0;":"+r"(sum):"r"(a1),"r"(b1));
    }
  }
  output[i]=sum;
}
int main(int argc,char** argv){
  std::vector<int> a(N),b(N),expected(N);unsigned seed=33;
  constexpr int Shift=HIGH_BYTES?16:0;
  for(int i=0;i<N;++i){
    seed=seed*1664525u+1013904223u;uint32_t x=seed;
    seed=seed*1664525u+1013904223u;uint32_t y=seed;
    a[i]=int(x);b[i]=int(y);
    expected[i]=Terms*(int16_t(x)*int8_t(y>>Shift)+int16_t(x>>16)*int8_t(y>>(Shift+8)));
  }
  const char* id=HIGH_BYTES?"packed-dp2a-hi":"packed-dp2a-lo";
  bench::DeviceBuffer<int> da(a),db(b),output(N);
  bench::compare(id,bench::options(argc,argv),
      [&]{dot<false><<<N/Threads,Threads>>>(da.data(),db.data(),output.data());},
      [&]{dot<true><<<N/Threads,Threads>>>(da.data(),db.data(),output.data());},output,expected);
}
