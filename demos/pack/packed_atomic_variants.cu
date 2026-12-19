#include "benchmark.cuh"
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#ifndef ATOMIC_KIND
#define ATOMIC_KIND 0
#endif
constexpr int Bins=1<<17,Updates=8,Threads=128;
#if ATOMIC_KIND==0
using Scalar=__nv_bfloat16;using Pair=__nv_bfloat162;
constexpr int Elements=2;
#elif ATOMIC_KIND==1
using Scalar=float;using Pair=float2;
constexpr int Elements=2;
#else
using Scalar=float;using Pair=float4;
constexpr int Elements=4;
#endif
__global__ void baseline(Scalar* output){int i=blockIdx.x*blockDim.x+threadIdx.x;atomicAdd(output+(i%(Elements*Bins)),Scalar(1));}
__global__ void optimized(Pair* output){int i=blockIdx.x*blockDim.x+threadIdx.x;
#if ATOMIC_KIND==0
  atomicAdd(output+i%Bins,Pair{Scalar(1),Scalar(1)});
#elif ATOMIC_KIND==1
  atomicAdd(output+i%Bins,make_float2(1,1));
#else
  atomicAdd(output+i%Bins,make_float4(1,1,1,1));
#endif
}
int main(int argc,char** argv){
  bench::DeviceBuffer<Scalar> output(Elements*Bins);std::vector<float> expected(Elements*Bins,Updates);
  const char* ids[]={"packed-atomic-bf16","packed-atomic-float2","packed-atomic-float4"};
  bench::compare(ids[ATOMIC_KIND],bench::options(argc,argv),
      [&]{output.clear();baseline<<<Elements*Bins*Updates/Threads,Threads>>>(output.data());},
      [&]{output.clear();optimized<<<Bins*Updates/Threads,Threads>>>(reinterpret_cast<Pair*>(output.data()));},
      [&](const char* variant){auto actual=output.download();std::vector<float> values(actual.size());for(size_t i=0;i<actual.size();++i)values[i]=float(actual[i]);bench::verify(values,expected,variant);});
}
