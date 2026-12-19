#include "packed_math.cuh"
#include <cuda.h>
#ifndef OOB_RELU
#define OOB_RELU 0
#endif
#if OOB_RELU
#define OP "fma.rn.oob.relu"
#else
#define OP "fma.rn.oob"
#endif
constexpr int N=1<<21,Threads=256;

// Obtain the hardware-defined OOB NaN from a real TMA out-of-bounds tile.
// Do not assume the special payload is a generic IEEE quiet NaN.
__global__ void sample_oob(const __grid_constant__ CUtensorMap map,uint16_t* output){
  __shared__ __align__(128) uint16_t tile[32];__shared__ __align__(8) unsigned long long barrier;
  unsigned dst=static_cast<unsigned>(__cvta_generic_to_shared(tile)),bar=static_cast<unsigned>(__cvta_generic_to_shared(&barrier));
  if(threadIdx.x==0){
    asm volatile("mbarrier.init.shared.b64 [%0],1;"::"r"(bar):"memory");
    asm volatile("fence.proxy.async.shared::cta;":::"memory");
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _,[%0],64;"::"r"(bar):"memory");
    asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0],[%1,{0,0}],[%2];"::"r"(dst),"l"(&map),"r"(bar):"memory");
    unsigned done;do{asm volatile("{.reg .pred p;mbarrier.try_wait.parity.shared.b64 p,[%1],0;selp.u32 %0,1,0,p;}":"=r"(done):"r"(bar):"memory");}while(!done);
    *output=tile[16];
  }
}
__global__ void baseline(const uint16_t* a,const uint16_t* b,const uint16_t* c,uint16_t* output){
  int i=blockIdx.x*blockDim.x+threadIdx.x;uint16_t d;
  asm volatile(OP "." PACK_SUFFIX " %0,%1,%2,%3;":"=h"(d):"h"(a[i]),"h"(b[i]),"h"(c[i]));output[i]=d;
}
__global__ void optimized(const uint32_t* a,const uint32_t* b,const uint32_t* c,uint32_t* output){
  int i=blockIdx.x*blockDim.x+threadIdx.x;uint32_t d;
  asm volatile(OP "." PACK_PAIR_SUFFIX " %0,%1,%2,%3;":"=r"(d):"r"(a[i]),"r"(b[i]),"r"(c[i]));output[i]=d;
}
int main(int argc,char** argv){
  std::vector<uint16_t> tiny(16,packed_math::encode(1));bench::DeviceBuffer<uint16_t> seed(tiny),payload(1);
  alignas(64) CUtensorMap map{};uint64_t dims[]={16,1},stride[]={32};uint32_t box[]={32,1},steps[]={1,1};
  auto type=PACK_BF16?CU_TENSOR_MAP_DATA_TYPE_BFLOAT16:CU_TENSOR_MAP_DATA_TYPE_FLOAT16;
  CUresult err=cuTensorMapEncodeTiled(&map,type,2,seed.data(),dims,stride,box,steps,CU_TENSOR_MAP_INTERLEAVE_NONE,CU_TENSOR_MAP_SWIZZLE_NONE,CU_TENSOR_MAP_L2_PROMOTION_NONE,CU_TENSOR_MAP_FLOAT_OOB_FILL_NAN_REQUEST_ZERO_FMA);
  if(err!=CUDA_SUCCESS){std::fprintf(stderr,"tensor map error %d\n",int(err));return 2;}
  sample_oob<<<1,32>>>(map,payload.data());CUDA_CHECK(cudaDeviceSynchronize());uint16_t oob=payload.download()[0];
  if(!std::isnan(packed_math::decode(oob))){std::fprintf(stderr,"expected TMA OOB NaN, got %04x\n",oob);return 2;}
  auto a=bench::input(N),b=bench::input(N,3),c=bench::input(N,9);std::vector<uint16_t> aa(N),bb(N),cc(N),expected(N);
  for(int i=0;i<N;++i){aa[i]=i%7==0?oob:packed_math::encode(a[i]);bb[i]=i%11==0?oob:packed_math::encode(b[i]);cc[i]=packed_math::encode(c[i]);
    float result=aa[i]==oob||bb[i]==oob?0:std::fma(packed_math::decode(aa[i]),packed_math::decode(bb[i]),packed_math::decode(cc[i]));
    if constexpr(OOB_RELU)result=std::max(result,0.0f);expected[i]=packed_math::encode(result);}
  const std::string id=std::string("packed-fma-oob")+(OOB_RELU?"-relu":"")+(PACK_BF16?"-bf16":"-f16");
  bench::DeviceBuffer<uint16_t> da(aa),db(bb),dc(cc),output(N);
  bench::compare(id.c_str(),bench::options(argc,argv),
      [&]{baseline<<<N/Threads,Threads>>>(da.data(),db.data(),dc.data(),output.data());},
      [&]{optimized<<<N/2/Threads,Threads>>>(reinterpret_cast<uint32_t*>(da.data()),reinterpret_cast<uint32_t*>(db.data()),reinterpret_cast<uint32_t*>(dc.data()),reinterpret_cast<uint32_t*>(output.data()));},output,expected);
}
