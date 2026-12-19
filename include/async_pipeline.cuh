#pragma once
#include "benchmark.cuh"

namespace pipeline_demo {
constexpr int Threads=128, Blocks=512, Tiles=32, Tile=Threads*4;
constexpr size_t N=size_t(Blocks)*Tiles*Tile;

__device__ __forceinline__ void copy_async(float4* dst,const float4* src) {
  unsigned address=static_cast<unsigned>(__cvta_generic_to_shared(dst));
  asm volatile("cp.async.cg.shared.global [%0],[%1],16;"::"r"(address),"l"(src):"memory");
}
__device__ __forceinline__ void commit() { asm volatile("cp.async.commit_group;":::"memory"); }
template<int Pending> __device__ __forceinline__ void wait() {
  asm volatile("cp.async.wait_group %0;"::"n"(Pending):"memory");
}
__device__ __forceinline__ float consume(float4 x,float sum) {
  // Four independent contributions, simple dot-like tile accumulation.
  return sum + (x.x+x.y+x.z+x.w);
}

__global__ void sync_baseline(const float4* input,float* output) {
  __shared__ float4 buffer[Threads];
  int t=threadIdx.x, base=blockIdx.x*Tiles*Threads;
  float sum=0;
  for (int tile=0;tile<Tiles;++tile) {
    buffer[t]=input[base+tile*Threads+t];
    __syncthreads();
    sum=consume(buffer[(t+1)%Threads],sum);
    __syncthreads();
  }
  output[blockIdx.x*Threads+t]=sum;
}

template<int Stages>
__global__ void pipelined(const float4* input,float* output) {
  __shared__ float4 buffer[Stages][Threads];
  int t=threadIdx.x, base=blockIdx.x*Tiles*Threads;
  float sum=0;
  // Fill the ring. A CTA barrier after consumption protects the reused slot.
#pragma unroll
  for(int s=0;s<Stages;++s) {
    copy_async(&buffer[s][t],input+base+s*Threads+t);commit();
  }
  for(int tile=0;tile<Tiles;++tile) {
    if(tile+Stages<=Tiles) wait<Stages-1>();
    else wait<0>();
    __syncthreads();
    sum=consume(buffer[tile%Stages][(t+1)%Threads],sum);
    __syncthreads();
    if(tile+Stages<Tiles) {
      copy_async(&buffer[tile%Stages][t],input+base+(tile+Stages)*Threads+t);commit();
    }
  }
  wait<0>();
  output[blockIdx.x*Threads+t]=sum;
}

// Same 4 x 16B copy per thread. Baseline serializes four copy groups;
// optimized commits all four at once.
template<bool Batch>
__global__ void groups(const float4* input,float* output) {
  __shared__ float4 stage[4][Threads];
  int t=threadIdx.x, base=blockIdx.x*Tiles*Threads;
  float sum=0;
  for(int tile=0;tile<Tiles;tile+=4) {
#pragma unroll
    for(int j=0;j<4;++j) {
      copy_async(&stage[j][t],input+base+(tile+j)*Threads+t);
      if constexpr(!Batch) {commit();wait<0>();}
    }
    if constexpr(Batch) {commit();wait<0>();}
    __syncthreads();
#pragma unroll
    for(int j=0;j<4;++j) sum=consume(stage[j][(t+1)%Threads],sum);
    __syncthreads();
  }
  output[blockIdx.x*Threads+t]=sum;
}

// Synchronous copies, two slots. Prefetch the following global fragment into
// registers before computing the current tile; then publish in the other slot.
__global__ void ping_pong(const float4* input,float* output) {
  __shared__ float4 buffer[2][Threads];
  int t=threadIdx.x,base=blockIdx.x*Tiles*Threads;
  buffer[0][t]=input[base+t];__syncthreads();
  float sum=0;
  for(int tile=0;tile<Tiles;++tile) {
    float4 next{};
    if(tile+1<Tiles) next=input[base+(tile+1)*Threads+t];
    sum=consume(buffer[tile&1][(t+1)%Threads],sum);
    if(tile+1<Tiles) buffer[(tile+1)&1][t]=next;
    __syncthreads();
  }
  output[blockIdx.x*Threads+t]=sum;
}

template<int Mode> int run(const char* id,int argc,char** argv) {
  auto host=bench::input(N);
  std::vector<float> expected(Blocks*Threads,0);
  for(int block=0;block<Blocks;++block) for(int t=0;t<Threads;++t) {
    float sum=0;
    for(int tile=0;tile<Tiles;++tile) {
      size_t i=(size_t(block)*Tiles*Threads+tile*Threads+(t+1)%Threads)*4;
      sum+=host[i]+host[i+1]+host[i+2]+host[i+3];
    }
    expected[block*Threads+t]=sum;
  }
  bench::DeviceBuffer<float> input(host),output(expected.size());
  const float4* source=reinterpret_cast<const float4*>(input.data());
  auto baseline=[&]{
    if constexpr(Mode==0||Mode==1) sync_baseline<<<Blocks,Threads>>>(source,output.data());
    else if constexpr(Mode==2) pipelined<2><<<Blocks,Threads>>>(source,output.data());
    else groups<false><<<Blocks,Threads>>>(source,output.data());
  };
  auto optimized=[&]{
    if constexpr(Mode==0) pipelined<1><<<Blocks,Threads>>>(source,output.data());
    else if constexpr(Mode==1) ping_pong<<<Blocks,Threads>>>(source,output.data());
    else if constexpr(Mode==2) pipelined<4><<<Blocks,Threads>>>(source,output.data());
    else groups<true><<<Blocks,Threads>>>(source,output.data());
  };
  bench::compare(id,bench::options(argc,argv),baseline,optimized,output,expected);
  return 0;
}
}
