#pragma once
#include "benchmark.cuh"
#include <cuda_fp16.h>
#include <cstdint>

namespace wgmma_demo {
constexpr int Threads=128, Blocks=512;
__device__ __forceinline__ unsigned long long descriptor(const void* p) {
  unsigned long long address=__cvta_generic_to_shared(p);
  return (address>>4)|(8ull<<16)|(16ull<<32);
}
__device__ __forceinline__ void fence(float& c0,float& c1,float& c2,float& c3) {
  asm volatile("":"+f"(c0),"+f"(c1),"+f"(c2),"+f"(c3));
  asm volatile("wgmma.fence.sync.aligned;":::"memory");
}
__device__ __forceinline__ void ss(float& d0,float& d1,float& d2,float& d3,unsigned long long a,unsigned long long b) {
  asm volatile("{.reg .pred p; setp.ne.u32 p,1,0; wgmma.mma_async.sync.aligned.m64n8k16.f32.f16.f16 {%0,%1,%2,%3},%4,%5,p,1,1,0,0;}"
      :"+f"(d0),"+f"(d1),"+f"(d2),"+f"(d3):"l"(a),"l"(b):"memory");
}
__device__ __forceinline__ void rs(float& d0,float& d1,float& d2,float& d3,uint32_t a,unsigned long long b) {
  asm volatile("{.reg .pred p; setp.ne.u32 p,1,0; wgmma.mma_async.sync.aligned.m64n8k16.f32.f16.f16 {%0,%1,%2,%3},{%4,%4,%4,%4},%5,p,1,1,0;}"
      :"+f"(d0),"+f"(d1),"+f"(d2),"+f"(d3):"r"(a),"l"(b):"memory");
}
__device__ __forceinline__ void commit() {asm volatile("wgmma.commit_group.sync.aligned;":::"memory");}
__device__ __forceinline__ void wait() {asm volatile("wgmma.wait_group.sync.aligned 0;":::"memory");}
__device__ __forceinline__ float independent(float x,float b) {
#pragma unroll
  for(int j=0;j<8;++j) {
    float y;asm volatile("fma.rn.f32 %0,%1,%2,%3;":"=f"(y):"f"(x),"f"(0.875f),"f"(b));x=y;
  }
  return x;
}

template<bool RegisterA,bool Overlap,bool AsyncExperiment>
__global__ void matmul(const float* values,float* output) {
  __shared__ __align__(128) __half sa[64*16],sb[8*16];
  int t=threadIdx.x;
  float a=values[2*blockIdx.x],b=values[2*blockIdx.x+1];
  if constexpr(!RegisterA)for(int i=t;i<64*16;i+=Threads)sa[i]=__float2half(a);
  for(int i=t;i<8*16;i+=Threads)sb[i]=__float2half(b);
  asm volatile("fence.proxy.async.shared::cta;":::"memory");__syncthreads();
  unsigned long long da=descriptor(sa),db=descriptor(sb);
  uint32_t ar;__half2 h=__float2half2_rn(a);ar=reinterpret_cast<const uint32_t&>(h);
  float c0=0,c1=0,c2=0,c3=0,scalar=0;
  fence(c0,c1,c2,c3);
  constexpr int Iterations=AsyncExperiment?128:4;
  for(int i=0;i<Iterations;++i) {
    if constexpr(RegisterA)rs(c0,c1,c2,c3,ar,db);else ss(c0,c1,c2,c3,da,db);
    if constexpr(Overlap) {
      scalar=independent(scalar,b);
      if((i&3)==3){commit();wait();}
    }else {
      commit();wait();
      if constexpr(AsyncExperiment)scalar=independent(scalar,b);
    }
  }
  asm volatile("":"+f"(c0),"+f"(c1),"+f"(c2),"+f"(c3));
  int index=(blockIdx.x*Threads+t)*5;
  output[index]=c0;output[index+1]=c1;output[index+2]=c2;output[index+3]=c3;output[index+4]=scalar;
}

template<bool Async> int run(const char* id,int argc,char** argv) {
  int blocks=Blocks;
  if constexpr(Async) CUDA_CHECK(cudaDeviceGetAttribute(&blocks,cudaDevAttrMultiProcessorCount,0));
  auto values=bench::input(2*blocks);
  std::vector<float> expected(blocks*Threads*5);
  for(int block=0;block<blocks;++block) {
    float a=values[2*block],b=values[2*block+1],scalar=0;
    if constexpr(Async)for(int i=0;i<128*8;++i)scalar=std::fma(scalar,0.875f,b);
    float c=16*a*b*(Async?128:4);
    for(int t=0;t<Threads;++t) {
      for(int j=0;j<4;++j)expected[(block*Threads+t)*5+j]=c;
      expected[(block*Threads+t)*5+4]=scalar;
    }
  }
  bench::DeviceBuffer<float> input(values),output(expected.size());
  bench::compare(id,bench::options(argc,argv),
      [&]{matmul<false,false,Async><<<blocks,Threads>>>(input.data(),output.data());},
      [&]{if constexpr(Async)matmul<false,true,true><<<blocks,Threads>>>(input.data(),output.data());
          else matmul<true,false,false><<<blocks,Threads>>>(input.data(),output.data());},output,expected,1e-5,1e-5);
  return 0;
}
}
