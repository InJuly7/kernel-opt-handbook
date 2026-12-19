#include "benchmark.cuh"
#include <cstdint>
#ifndef PACK_OP
#define PACK_OP 0
#endif
constexpr int Pairs=1<<17, Threads=128, Steps=64;
__device__ float scalar(float a,float b,float c) {
  if constexpr(PACK_OP==0)return __fadd_rn(a,b);
  if constexpr(PACK_OP==1)return __fsub_rn(a,b);
  if constexpr(PACK_OP==2)return __fmul_rn(a,b);
  return __fmaf_rn(a,b,c);
}
__device__ uint64_t pair(uint64_t a,uint64_t b,uint64_t c) {
  uint64_t d;
  if constexpr(PACK_OP==0)asm volatile("add.rn.f32x2 %0,%1,%2;":"=l"(d):"l"(a),"l"(b));
  else if constexpr(PACK_OP==1)asm volatile("sub.rn.f32x2 %0,%1,%2;":"=l"(d):"l"(a),"l"(b));
  else if constexpr(PACK_OP==2)asm volatile("mul.rn.f32x2 %0,%1,%2;":"=l"(d):"l"(a),"l"(b));
  else asm volatile("fma.rn.f32x2 %0,%1,%2,%3;":"=l"(d):"l"(a),"l"(b),"l"(c));
  return d;
}
__global__ void baseline(const float* a,const float* b,const float* c,float* output) {
  int i=blockIdx.x*blockDim.x+threadIdx.x;float x=a[i],y=b[i],z=c[i];
#pragma unroll 4
  for(int step=0;step<Steps;++step)x=scalar(x,y,z);
  output[i]=x;
}
__global__ void optimized(const uint64_t* a,const uint64_t* b,const uint64_t* c,uint64_t* output) {
  int i=blockIdx.x*blockDim.x+threadIdx.x;uint64_t x=a[i],y=b[i],z=c[i];
#pragma unroll 4
  for(int step=0;step<Steps;++step)x=pair(x,y,z);
  output[i]=x;
}
int main(int argc,char** argv) {
  auto a=bench::input(Pairs*2),b=bench::input(Pairs*2,2),c=bench::input(Pairs*2,3),expected=a;
  for(int i=0;i<Pairs*2;++i) {
    b[i]=(PACK_OP<=1?0.015625f:0.984375f)+b[i]/512;c[i]/=64;
    float x=a[i];
    for(int j=0;j<Steps;++j) {
      if constexpr(PACK_OP==0)x+=b[i];else if constexpr(PACK_OP==1)x-=b[i];else if constexpr(PACK_OP==2)x*=b[i];else x=std::fma(x,b[i],c[i]);
    }
    expected[i]=x;
  }
  const char* ids[]={"packed-fp32-arithmetic","packed-fp32-sub","packed-fp32-mul","packed-fp32-fma"};
  bench::DeviceBuffer<float> da(a),db(b),dc(c),output(a.size());
  bench::compare(ids[PACK_OP],bench::options(argc,argv),
      [&]{baseline<<<Pairs*2/Threads,Threads>>>(da.data(),db.data(),dc.data(),output.data());},
      [&]{optimized<<<Pairs/Threads,Threads>>>(reinterpret_cast<uint64_t*>(da.data()),reinterpret_cast<uint64_t*>(db.data()),reinterpret_cast<uint64_t*>(dc.data()),reinterpret_cast<uint64_t*>(output.data()));},output,expected);
}
