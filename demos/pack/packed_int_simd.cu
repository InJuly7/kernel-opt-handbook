#include "benchmark.cuh"
#include <cstdint>
#include <type_traits>
#ifndef PACK_LANES
#define PACK_LANES 4
#endif
#ifndef PACK_VIDEO_OP
#define PACK_VIDEO_OP 0
#endif
using Lane=std::conditional_t<PACK_LANES==4,uint8_t,uint16_t>;
constexpr int N=1<<22, Threads=256;

__host__ __device__ Lane scalar(Lane a,Lane b) {
  if constexpr(PACK_VIDEO_OP==0)return Lane(unsigned(a)+unsigned(b));
  if constexpr(PACK_VIDEO_OP==1)return Lane(unsigned(a)-unsigned(b));
  if constexpr(PACK_VIDEO_OP==2)return Lane((unsigned(a)+unsigned(b)+1)/2);
  if constexpr(PACK_VIDEO_OP==3)return Lane(a>b?a-b:b-a);
  if constexpr(PACK_VIDEO_OP==4)return a<b?a:b;
  if constexpr(PACK_VIDEO_OP==5)return a>b?a:b;
  return a<b?Lane(~Lane(0)):Lane(0);
}
__device__ uint32_t packed(uint32_t a,uint32_t b) {
  if constexpr(PACK_LANES==4) {
    if constexpr(PACK_VIDEO_OP==0)return __vadd4(a,b);
    if constexpr(PACK_VIDEO_OP==1)return __vsub4(a,b);
    if constexpr(PACK_VIDEO_OP==2)return __vavgu4(a,b);
    if constexpr(PACK_VIDEO_OP==3)return __vabsdiffu4(a,b);
    if constexpr(PACK_VIDEO_OP==4)return __vminu4(a,b);
    if constexpr(PACK_VIDEO_OP==5)return __vmaxu4(a,b);
    return __vcmpltu4(a,b);
  }else {
    if constexpr(PACK_VIDEO_OP==0)return __vadd2(a,b);
    if constexpr(PACK_VIDEO_OP==1)return __vsub2(a,b);
    if constexpr(PACK_VIDEO_OP==2)return __vavgu2(a,b);
    if constexpr(PACK_VIDEO_OP==3)return __vabsdiffu2(a,b);
    if constexpr(PACK_VIDEO_OP==4)return __vminu2(a,b);
    if constexpr(PACK_VIDEO_OP==5)return __vmaxu2(a,b);
    return __vcmpltu2(a,b);
  }
}
__global__ void baseline(const Lane* a,const Lane* b,Lane* output) {
  int i=blockIdx.x*blockDim.x+threadIdx.x;output[i]=scalar(a[i],b[i]);
}
__global__ void optimized(const uint32_t* a,const uint32_t* b,uint32_t* output) {
  int i=blockIdx.x*blockDim.x+threadIdx.x;output[i]=packed(a[i],b[i]);
}
int main(int argc,char** argv) {
  std::vector<Lane> a(N),b(N),expected(N);
  unsigned seed=33;
  for(int i=0;i<N;++i) {
    seed=seed*1664525u+1013904223u;a[i]=Lane(seed>>8);
    seed=seed*1664525u+1013904223u;b[i]=Lane(seed>>8);
    expected[i]=scalar(a[i],b[i]);
  }
  const char* names[]={"add","sub","average","absdiff","min","max","compare"};
  std::string id=PACK_LANES==4&&PACK_VIDEO_OP==0?"packed-int-simd":std::string("packed-int-simd-")+names[PACK_VIDEO_OP]+"-x"+std::to_string(PACK_LANES);
  bench::DeviceBuffer<Lane> da(a),db(b),output(N);
  bench::compare(id.c_str(),bench::options(argc,argv),
      [&]{baseline<<<N/Threads,Threads>>>(da.data(),db.data(),output.data());},
      [&]{optimized<<<N/PACK_LANES/Threads,Threads>>>(reinterpret_cast<uint32_t*>(da.data()),reinterpret_cast<uint32_t*>(db.data()),reinterpret_cast<uint32_t*>(output.data()));},output,expected);
}
