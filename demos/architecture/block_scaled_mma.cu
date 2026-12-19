#include "benchmark.cuh"
#include <cuda_fp16.h>
#include <cstdint>
constexpr int Blocks=1024, Threads=128, Steps=64;

__device__ void mma16(float& c0,float& c1,float& c2,float& c3,uint32_t a,uint32_t b) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%4,%4,%4},{%5,%5},{%0,%1,%2,%3};"
      :"+f"(c0),"+f"(c1),"+f"(c2),"+f"(c3):"r"(a),"r"(b));
}
__device__ void mma64(float& c0,float& c1,float& c2,float& c3,uint32_t a,uint32_t b) {
  uint32_t scale=0x38383838u;uint16_t id=0;
  asm volatile("mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 {%0,%1,%2,%3},{%4,%4,%4,%4},{%5,%5},{%0,%1,%2,%3},{%6},{%7,%7},{%6},{%7,%7};"
      :"+f"(c0),"+f"(c1),"+f"(c2),"+f"(c3):"r"(a),"r"(b),"r"(scale),"h"(id));
}
template<bool BlockScaled>
__global__ void matmul(const int* sign,float* output) {
  int tid=blockIdx.x*blockDim.x+threadIdx.x,warp=tid/32;
  bool negative=sign[warp]<0;
  uint32_t a=BlockScaled?(negative?0xaaaaaaaau:0x22222222u):(negative?0xbc00bc00u:0x3c003c00u);
  uint32_t b=BlockScaled?0x22222222u:0x3c003c00u;
  float c0=0,c1=0,c2=0,c3=0;
  for(int i=0;i<Steps;++i) {
    if constexpr(BlockScaled)mma64(c0,c1,c2,c3,a,b);
    else {mma16(c0,c1,c2,c3,a,b);mma16(c0,c1,c2,c3,a,b);mma16(c0,c1,c2,c3,a,b);mma16(c0,c1,c2,c3,a,b);}
  }
  output[tid*4]=c0;output[tid*4+1]=c1;output[tid*4+2]=c2;output[tid*4+3]=c3;
}
int main(int argc,char** argv) {
  std::vector<int> signs(Blocks*Threads/32);std::vector<float> expected(Blocks*Threads*4);
  for(size_t i=0;i<signs.size();++i)signs[i]=i%2?1:-1;
  for(size_t i=0;i<expected.size();++i)expected[i]=signs[i/128]*64*Steps;
  bench::DeviceBuffer<int> input(signs);bench::DeviceBuffer<float> output(expected.size());
  bench::compare("block-scaled-mma",bench::options(argc,argv),
      [&]{matmul<false><<<Blocks,Threads>>>(input.data(),output.data());},
      [&]{matmul<true><<<Blocks,Threads>>>(input.data(),output.data());},output,expected);
}
