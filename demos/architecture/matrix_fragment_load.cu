#include "benchmark.cuh"
#include <cstdint>
constexpr int Threads=128, Warps=4, Tiles=8, Steps=64, Blocks=512;
__device__ __forceinline__ unsigned addr(const void* p){return static_cast<unsigned>(__cvta_generic_to_shared(p));}
__device__ __forceinline__ uint16_t load16(const uint16_t* p) {
  uint16_t x;unsigned address=addr(p);
  asm volatile("ld.shared.u16 %0,[%1];":"=h"(x):"r"(address):"memory");return x;
}

// Register fragment preparation for transposed matrix operands. Manual gather
// requires two non-contiguous half-word loads and a pack for each register;
// LDMATRIX.X4.TRANS performs that collective permutation directly.
template<bool Wide>
__global__ void fragments(const uint16_t* input,uint32_t* output) {
  __shared__ __align__(16) uint16_t matrix[Warps][Tiles][4][8][8];
  int lane=threadIdx.x&31,warp=threadIdx.x/32,base=(blockIdx.x*Warps+warp)*Tiles*256;
  for(int i=lane;i<Tiles*256;i+=32)reinterpret_cast<uint16_t*>(matrix[warp])[i]=input[base+i];
  __syncwarp();
  uint32_t sum[4]={};
#pragma unroll 1
  for(int step=0;step<Steps;++step) {
    int tile=step&(Tiles-1);uint32_t v[4];
    if constexpr(Wide){
      unsigned p=addr(&matrix[warp][tile][lane/8][lane%8][0]);
      asm volatile("ldmatrix.sync.aligned.x4.trans.m8n8.shared.b16 {%0,%1,%2,%3},[%4];":"=r"(v[0]),"=r"(v[1]),"=r"(v[2]),"=r"(v[3]):"r"(p):"memory");
    }else{
      int row=(lane%4)*2,col=lane/4;
#pragma unroll
      for(int j=0;j<4;++j){
        uint16_t lo=load16(&matrix[warp][tile][j][row][col]);
        uint16_t hi=load16(&matrix[warp][tile][j][row+1][col]);
        v[j]=uint32_t(lo)|(uint32_t(hi)<<16);
      }
    }
#pragma unroll
    for(int j=0;j<4;++j)sum[j]+=v[j];
  }
  int i=(blockIdx.x*Threads+threadIdx.x)*4;
#pragma unroll
  for(int j=0;j<4;++j)output[i+j]=sum[j];
}
int main(int argc,char** argv) {
  std::vector<uint16_t> host(Blocks*Warps*Tiles*256);
  unsigned seed=17;for(auto& x:host){seed=seed*1664525u+1013904223u;x=seed>>16;}
  std::vector<uint32_t> expected(Blocks*Threads*4,0);
  for(int block=0;block<Blocks;++block)for(int warp=0;warp<Warps;++warp)for(int lane=0;lane<32;++lane)for(int j=0;j<4;++j)for(int step=0;step<Steps;++step){
    int i=((block*Warps+warp)*Tiles+(step&(Tiles-1)))*256+j*64+(lane%4)*16+lane/4;
    expected[((block*Warps+warp)*32+lane)*4+j]+=uint32_t(host[i])|(uint32_t(host[i+8])<<16);
  }
  bench::DeviceBuffer<uint16_t> input(host);bench::DeviceBuffer<uint32_t> output(expected.size());
  bench::compare("matrix-fragment-load",bench::options(argc,argv),
      [&]{fragments<false><<<Blocks,Threads>>>(input.data(),output.data());},
      [&]{fragments<true><<<Blocks,Threads>>>(input.data(),output.data());},output,expected);
}
