#pragma once
#include "benchmark.cuh"
#include <cuda.h>
#include <cstdint>

namespace tma_demo {
constexpr int Width=4096, Height=4096, Tile=64, Threads=128;
inline void driver_check(CUresult status) {
  if(status!=CUDA_SUCCESS) {
    const char* name=nullptr;cuGetErrorName(status,&name);
    std::fprintf(stderr,"driver error %s\n",name?name:"unknown");std::exit(EXIT_FAILURE);
  }
}
inline CUtensorMap make_map(float* base) {
  alignas(64) CUtensorMap map{};
  uint64_t dims[]={Width,Height},strides[]={Width*sizeof(float)};
  uint32_t box[]={Tile,Tile},steps[]={1,1};
  driver_check(cuTensorMapEncodeTiled(&map,CU_TENSOR_MAP_DATA_TYPE_FLOAT32,2,base,dims,strides,box,steps,
      CU_TENSOR_MAP_INTERLEAVE_NONE,CU_TENSOR_MAP_SWIZZLE_NONE,CU_TENSOR_MAP_L2_PROMOTION_NONE,CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE));
  return map;
}
__device__ __forceinline__ unsigned shared_address(void* p) {return static_cast<unsigned>(__cvta_generic_to_shared(p));}
__device__ __forceinline__ void proxy_fence() {asm volatile("fence.proxy.async.shared::cta;":::"memory");}
__device__ __forceinline__ void read_tma(const CUtensorMap* map,float* shared,unsigned long long* barrier,int x,int y) {
  unsigned bar=shared_address(barrier),dst=shared_address(shared);
  asm volatile("mbarrier.init.shared.b64 [%0],1;"::"r"(bar):"memory");
  proxy_fence();
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _,[%0],%1;"::"r"(bar),"n"(Tile*Tile*sizeof(float)):"memory");
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0],[%1,{%2,%3}],[%4];"::"r"(dst),"l"(map),"r"(x),"r"(y),"r"(bar):"memory");
  unsigned done;
  do {asm volatile("{.reg .pred p; mbarrier.try_wait.parity.shared.b64 p,[%1],0; selp.u32 %0,1,0,p;}":"=r"(done):"r"(bar):"memory");}while(!done);
}
__device__ __forceinline__ void write_tma(const CUtensorMap* map,float* shared,int x,int y) {
  unsigned src=shared_address(shared);
  asm volatile("cp.async.bulk.tensor.2d.global.shared::cta.bulk_group [%0,{%1,%2}],[%3];"::"l"(map),"r"(x),"r"(y),"r"(src):"memory");
  asm volatile("cp.async.bulk.commit_group;":::"memory");
  asm volatile("cp.async.bulk.wait_group 0;":::"memory");
}

template<bool Load,bool Tma>
__global__ void copy_tile(const __grid_constant__ CUtensorMap map,const float* input,float* output) {
  __shared__ __align__(128) float stage[Tile*Tile];
  __shared__ __align__(8) unsigned long long barrier;
  int x=blockIdx.x*Tile,y=blockIdx.y*Tile,t=threadIdx.x;
  if constexpr(Load&&Tma) {
    if(t==0)read_tma(&map,stage,&barrier,x,y);
  }else {
    for(int i=t;i<Tile*Tile/4;i+=Threads) {
      int row=i/(Tile/4),col=i%(Tile/4)*4;
      reinterpret_cast<float4*>(stage)[i]=reinterpret_cast<const float4*>(input+(y+row)*Width+x+col)[0];
    }
  }
  __syncthreads();
  if constexpr(!Load&&Tma) {
    for(int i=t;i<Tile*Tile;i+=Threads)stage[i]+=1;
    proxy_fence();__syncthreads();
    if(t==0)write_tma(&map,stage,x,y);
  }else {
    for(int i=t;i<Tile*Tile/4;i+=Threads) {
      int row=i/(Tile/4),col=i%(Tile/4)*4;
      float4 value=reinterpret_cast<float4*>(stage)[i];
      value.x+=1;value.y+=1;value.z+=1;value.w+=1;
      reinterpret_cast<float4*>(output+(y+row)*Width+x+col)[0]=value;
    }
  }
}

template<bool Load> int run(const char* id,int argc,char** argv) {
  auto host=bench::input(Width*Height),expected=host;
  for(float& x:expected)x+=1;
  bench::DeviceBuffer<float> input(host),output(host.size());
  CUtensorMap map=make_map(Load?input.data():output.data());
  dim3 grid(Width/Tile,Height/Tile);
  bench::compare(id,bench::options(argc,argv),
      [&]{copy_tile<Load,false><<<grid,Threads>>>(map,input.data(),output.data());},
      [&]{copy_tile<Load,true><<<grid,Threads>>>(map,input.data(),output.data());},output,expected);
  return 0;
}
}
