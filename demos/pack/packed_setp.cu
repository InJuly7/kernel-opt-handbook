#include "packed_math.cuh"
constexpr int N=1<<22,Threads=256;
__global__ void baseline(const uint16_t* a,const uint16_t* b,uint16_t* output){
  int i=blockIdx.x*blockDim.x+threadIdx.x;uint16_t d;
  asm volatile("{.reg .pred p;setp.lt." PACK_SUFFIX " p,%1,%2;selp.u16 %0,1,0,p;}":"=h"(d):"h"(a[i]),"h"(b[i]));output[i]=d;
}
__global__ void optimized(const uint32_t* a,const uint32_t* b,uint32_t* output){
  int i=blockIdx.x*blockDim.x+threadIdx.x;uint32_t d;
  asm volatile("{.reg .pred p,q;.reg .b16 lo,hi;setp.lt." PACK_PAIR_SUFFIX " p|q,%1,%2;selp.u16 lo,1,0,p;selp.u16 hi,1,0,q;mov.b32 %0,{lo,hi};}":"=r"(d):"r"(a[i]),"r"(b[i]));output[i]=d;
}
int main(int argc,char** argv){
  auto a=bench::input(N),b=bench::input(N,88);std::vector<uint16_t> aa(N),bb(N),expected(N);
  for(int i=0;i<N;++i){aa[i]=packed_math::encode(a[i]);bb[i]=packed_math::encode(b[i]);expected[i]=a[i]<b[i]?1:0;}
  bench::DeviceBuffer<uint16_t> da(aa),db(bb),output(N);
  bench::compare(PACK_BF16?"packed-setp-bf16":"packed-setp-f16",bench::options(argc,argv),
      [&]{baseline<<<N/Threads,Threads>>>(da.data(),db.data(),output.data());},
      [&]{optimized<<<N/2/Threads,Threads>>>(reinterpret_cast<uint32_t*>(da.data()),reinterpret_cast<uint32_t*>(db.data()),reinterpret_cast<uint32_t*>(output.data()));},output,expected);
}
