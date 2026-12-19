#include "benchmark.cuh"
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <type_traits>
#ifndef PACK_BF16
#define PACK_BF16 0
#endif
#ifndef PACK_MATH_OP
#define PACK_MATH_OP 0
#endif
using Scalar=std::conditional_t<PACK_BF16,__nv_bfloat16,__half>;
using Pair=std::conditional_t<PACK_BF16,__nv_bfloat162,__half2>;
constexpr int N=1<<21,Threads=256;

__device__ Scalar scalar(Scalar x){
  if constexpr(PACK_MATH_OP==0)return hsqrt(x);
  if constexpr(PACK_MATH_OP==1)return hrsqrt(x);
  if constexpr(PACK_MATH_OP==2)return hrcp(x);
  if constexpr(PACK_MATH_OP==3)return hceil(x);
  if constexpr(PACK_MATH_OP==4)return hfloor(x);
  if constexpr(PACK_MATH_OP==5)return htrunc(x);
  if constexpr(PACK_MATH_OP==6)return hrint(x);
  if constexpr(PACK_MATH_OP==7)return hexp(x);
  if constexpr(PACK_MATH_OP==8)return hexp2(x);
  if constexpr(PACK_MATH_OP==9)return hexp10(x);
  if constexpr(PACK_MATH_OP==10)return hlog(x);
  if constexpr(PACK_MATH_OP==11)return hlog2(x);
  if constexpr(PACK_MATH_OP==12)return hlog10(x);
  if constexpr(PACK_MATH_OP==13)return hsin(x);
  if constexpr(PACK_MATH_OP==14)return hcos(x);
  return __hdiv(Scalar(1.125f),x);
}
__device__ Pair pair(Pair x){
  if constexpr(PACK_MATH_OP==0)return h2sqrt(x);
  if constexpr(PACK_MATH_OP==1)return h2rsqrt(x);
  if constexpr(PACK_MATH_OP==2)return h2rcp(x);
  if constexpr(PACK_MATH_OP==3)return h2ceil(x);
  if constexpr(PACK_MATH_OP==4)return h2floor(x);
  if constexpr(PACK_MATH_OP==5)return h2trunc(x);
  if constexpr(PACK_MATH_OP==6)return h2rint(x);
  if constexpr(PACK_MATH_OP==7)return h2exp(x);
  if constexpr(PACK_MATH_OP==8)return h2exp2(x);
  if constexpr(PACK_MATH_OP==9)return h2exp10(x);
  if constexpr(PACK_MATH_OP==10)return h2log(x);
  if constexpr(PACK_MATH_OP==11)return h2log2(x);
  if constexpr(PACK_MATH_OP==12)return h2log10(x);
  if constexpr(PACK_MATH_OP==13)return h2sin(x);
  if constexpr(PACK_MATH_OP==14)return h2cos(x);
  return __h2div(Pair{Scalar(1.125f),Scalar(1.125f)},x);
}
float reference(float x){
  if constexpr(PACK_MATH_OP==0)return std::sqrt(x);
  if constexpr(PACK_MATH_OP==1)return 1/std::sqrt(x);
  if constexpr(PACK_MATH_OP==2)return 1/x;
  if constexpr(PACK_MATH_OP==3)return std::ceil(x);
  if constexpr(PACK_MATH_OP==4)return std::floor(x);
  if constexpr(PACK_MATH_OP==5)return std::trunc(x);
  if constexpr(PACK_MATH_OP==6)return std::nearbyint(x);
  if constexpr(PACK_MATH_OP==7)return std::exp(x);
  if constexpr(PACK_MATH_OP==8)return std::exp2(x);
  if constexpr(PACK_MATH_OP==9)return std::pow(10.0f,x);
  if constexpr(PACK_MATH_OP==10)return std::log(x);
  if constexpr(PACK_MATH_OP==11)return std::log2(x);
  if constexpr(PACK_MATH_OP==12)return std::log10(x);
  if constexpr(PACK_MATH_OP==13)return std::sin(x);
  if constexpr(PACK_MATH_OP==14)return std::cos(x);
  return 1.125f/x;
}
__global__ void baseline(const Scalar* input,Scalar* output){int i=blockIdx.x*blockDim.x+threadIdx.x;output[i]=scalar(input[i]);}
__global__ void optimized(const Pair* input,Pair* output){int i=blockIdx.x*blockDim.x+threadIdx.x;output[i]=pair(input[i]);}
int main(int argc,char** argv){
  auto random=bench::input(N);std::vector<Scalar> host(N);std::vector<float> expected(N);
  for(int i=0;i<N;++i){host[i]=Scalar(1+random[i]*0.5f);expected[i]=float(Scalar(reference(float(host[i]))));}
  const char* names[]={"sqrt","rsqrt","rcp","ceil","floor","trunc","rint","exp","exp2","exp10","log","log2","log10","sin","cos","div"};
  std::string id=std::string("packed-math-")+names[PACK_MATH_OP]+(PACK_BF16?"-bf16":"-f16");
  bench::DeviceBuffer<Scalar> input(host),output(N);
  bench::compare(id.c_str(),bench::options(argc,argv),
      [&]{baseline<<<N/Threads,Threads>>>(input.data(),output.data());},
      [&]{optimized<<<N/2/Threads,Threads>>>(reinterpret_cast<Pair*>(input.data()),reinterpret_cast<Pair*>(output.data()));},
      [&](const char* variant){auto actual=output.download();std::vector<float> v(N);for(int i=0;i<N;++i)v[i]=float(actual[i]);double tol=PACK_BF16?0.015:0.002;bench::verify(v,expected,variant,tol,tol);});
}
