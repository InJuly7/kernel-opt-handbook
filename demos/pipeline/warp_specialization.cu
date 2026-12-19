#include "benchmark.cuh"
#include <cuda.h>
constexpr int Blocks=512, Threads=128, Consumers=96, Tiles=64, Width=128, Height=3;
constexpr int Tile=Width*Height;

__device__ unsigned address(void* p){return static_cast<unsigned>(__cvta_generic_to_shared(p));}
__device__ void issue(const CUtensorMap* map,float* stage,unsigned long long* barrier,int y) {
  unsigned bar=address(barrier),dst=address(stage);
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _,[%0],%1;"::"r"(bar),"n"(Tile*sizeof(float)):"memory");
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0],[%1,{0,%2}],[%3];"::"r"(dst),"l"(map),"r"(y),"r"(bar):"memory");
}
__device__ void wait(unsigned long long* barrier,int parity) {
  unsigned bar=address(barrier),done;
  do{asm volatile("{.reg .pred p; mbarrier.try_wait.parity.shared.b64 p,[%1],%2;selp.u32 %0,1,0,p;}":"=r"(done):"r"(bar),"r"(parity):"memory");}while(!done);
}
__device__ float compute(float4 value,float sum) {
  float product=value.x*value.y+value.z*value.w;
#pragma unroll
  for(int j=0;j<32;++j)sum=__fmaf_rn(sum,0.984375f,product);
  return sum;
}

template<bool Specialized>
__global__ void pipeline(const __grid_constant__ CUtensorMap map,float* output) {
  __shared__ __align__(128) float stage[2][Tile];
  __shared__ __align__(8) unsigned long long barrier[2];
  int t=threadIdx.x,base=blockIdx.x*Tiles*Height;
  if(t==0){
    asm volatile("mbarrier.init.shared.b64 [%0],1;"::"r"(address(&barrier[0])):"memory");
    asm volatile("mbarrier.init.shared.b64 [%0],1;"::"r"(address(&barrier[1])):"memory");
    asm volatile("fence.proxy.async.shared::cta;":::"memory");
  }
  __syncthreads();
  float sum=0;
  if constexpr(!Specialized) {
    for(int tile=0;tile<Tiles;++tile) {
      if(t==0){issue(&map,stage[0],&barrier[0],base+tile*Height);wait(&barrier[0],tile&1);}
      __syncthreads();
      if(t>=32)sum=compute(reinterpret_cast<float4*>(stage[0])[t-32],sum);
      __syncthreads();
    }
  }else if(t<32){
    for(int tile=0;tile<Tiles;++tile) {
      unsigned slot=tile&1,id=1+slot;
      if(tile>=2)asm volatile("bar.sync %0,128;"::"r"(id):"memory");
      if(t==0)issue(&map,stage[slot],&barrier[slot],base+tile*Height);
    }
  }else {
    for(int tile=0;tile<Tiles;++tile){
      unsigned slot=tile&1,id=1+slot;
      wait(&barrier[slot],(tile/2)&1);
      sum=compute(reinterpret_cast<float4*>(stage[slot])[t-32],sum);
      if(tile+2<Tiles)asm volatile("bar.arrive %0,128;"::"r"(id):"memory");
    }
  }
  if(t>=32)output[blockIdx.x*Consumers+t-32]=sum;
}

int main(int argc,char** argv) {
  auto host=bench::input(Blocks*Tiles*Tile);std::vector<float> expected(Blocks*Consumers,0);
  for(int b=0;b<Blocks;++b)for(int t=0;t<Consumers;++t)for(int tile=0;tile<Tiles;++tile){
    int i=(b*Tiles+tile)*Tile+t*4;float product=host[i]*host[i+1]+host[i+2]*host[i+3];
    for(int j=0;j<32;++j)expected[b*Consumers+t]=std::fma(expected[b*Consumers+t],0.984375f,product);
  }
  bench::DeviceBuffer<float> input(host),output(expected.size());
  alignas(64) CUtensorMap map{};uint64_t dims[]={Width,Blocks*Tiles*Height},stride[]={Width*sizeof(float)};uint32_t box[]={Width,Height},steps[]={1,1};
  CUresult status=cuTensorMapEncodeTiled(&map,CU_TENSOR_MAP_DATA_TYPE_FLOAT32,2,input.data(),dims,stride,box,steps,CU_TENSOR_MAP_INTERLEAVE_NONE,CU_TENSOR_MAP_SWIZZLE_NONE,CU_TENSOR_MAP_L2_PROMOTION_NONE,CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  if(status!=CUDA_SUCCESS){std::fprintf(stderr,"tensor map error %d\n",int(status));return 2;}
  bench::compare("warp-specialization",bench::options(argc,argv),
      [&]{pipeline<false><<<Blocks,Threads>>>(map,output.data());},
      [&]{pipeline<true><<<Blocks,Threads>>>(map,output.data());},output,expected,1e-5,1e-5);
}
