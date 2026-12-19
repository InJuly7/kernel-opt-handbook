#include "packed_math.cuh"
#ifndef PACK_MOD_OP
#define PACK_MOD_OP 0
#endif
constexpr int N=1<<21,Threads=256;
#if PACK_MOD_OP==0
#define OP "add.rn.sat"
#elif PACK_MOD_OP==1
#define OP "sub.rn.sat"
#elif PACK_MOD_OP==2
#define OP "mul.rn.sat"
#elif PACK_MOD_OP==3
#define OP "fma.rn.sat"
#elif PACK_MOD_OP==4
#define OP "fma.rn.relu"
#elif PACK_MOD_OP==5
#define OP "min.NaN"
#elif PACK_MOD_OP==6
#define OP "max.NaN"
#elif PACK_MOD_OP==7
#define OP "min.xorsign.abs"
#else
#define OP "max.xorsign.abs"
#endif

__global__ void baseline(const uint16_t* a,const uint16_t* b,const uint16_t* c,uint16_t* output){
  int i=blockIdx.x*blockDim.x+threadIdx.x;uint16_t d;
  if constexpr(PACK_MOD_OP==3||PACK_MOD_OP==4)
    asm volatile(OP "." PACK_SUFFIX " %0,%1,%2,%3;":"=h"(d):"h"(a[i]),"h"(b[i]),"h"(c[i]));
  else asm volatile(OP "." PACK_SUFFIX " %0,%1,%2;":"=h"(d):"h"(a[i]),"h"(b[i]));
  output[i]=d;
}
__global__ void optimized(const uint32_t* a,const uint32_t* b,const uint32_t* c,uint32_t* output){
  int i=blockIdx.x*blockDim.x+threadIdx.x;uint32_t d;
  if constexpr(PACK_MOD_OP==3||PACK_MOD_OP==4)
    asm volatile(OP "." PACK_PAIR_SUFFIX " %0,%1,%2,%3;":"=r"(d):"r"(a[i]),"r"(b[i]),"r"(c[i]));
  else asm volatile(OP "." PACK_PAIR_SUFFIX " %0,%1,%2;":"=r"(d):"r"(a[i]),"r"(b[i]));
  output[i]=d;
}
float reference(float a,float b,float c){
  if constexpr(PACK_MOD_OP==0)return std::clamp(a+b,0.0f,1.0f);
  if constexpr(PACK_MOD_OP==1)return std::clamp(a-b,0.0f,1.0f);
  if constexpr(PACK_MOD_OP==2)return std::clamp(a*b,0.0f,1.0f);
  if constexpr(PACK_MOD_OP==3)return std::clamp(std::fma(a,b,c),0.0f,1.0f);
  if constexpr(PACK_MOD_OP==4)return std::max(0.0f,std::fma(a,b,c));
  if constexpr(PACK_MOD_OP==5||PACK_MOD_OP==6){
    if(std::isnan(a)||std::isnan(b))return std::numeric_limits<float>::quiet_NaN();
    return PACK_MOD_OP==5?std::min(a,b):std::max(a,b);
  }
  float magnitude=PACK_MOD_OP==7?std::min(std::abs(a),std::abs(b)):std::max(std::abs(a),std::abs(b));
  return std::copysign(magnitude,std::signbit(a)!=std::signbit(b)?-1.0f:1.0f);
}
int main(int argc,char** argv){
  auto a=bench::input(N),b=bench::input(N,3),c=bench::input(N,9);
  std::vector<uint16_t> aa(N),bb(N),cc(N);std::vector<float> expected(N);
  for(int i=0;i<N;++i){
    a[i]*=2;b[i]*=2;
    if constexpr(PACK_MOD_OP==5||PACK_MOD_OP==6)if(i%17==0)a[i]=std::numeric_limits<float>::quiet_NaN();
    aa[i]=packed_math::encode(a[i]);bb[i]=packed_math::encode(b[i]);cc[i]=packed_math::encode(c[i]);
    expected[i]=packed_math::rounded(reference(packed_math::decode(aa[i]),packed_math::decode(bb[i]),packed_math::decode(cc[i])));
  }
  const char* names[]={"add-sat","sub-sat","mul-sat","fma-sat","fma-relu","min-nan","max-nan","min-xorsign","max-xorsign"};
  std::string id=std::string("packed-")+names[PACK_MOD_OP]+(PACK_BF16?"-bf16":"-f16");
  bench::DeviceBuffer<uint16_t> da(aa),db(bb),dc(cc),output(N);
  bench::compare(id.c_str(),bench::options(argc,argv),
      [&]{baseline<<<N/Threads,Threads>>>(da.data(),db.data(),dc.data(),output.data());},
      [&]{optimized<<<N/2/Threads,Threads>>>(reinterpret_cast<uint32_t*>(da.data()),reinterpret_cast<uint32_t*>(db.data()),reinterpret_cast<uint32_t*>(dc.data()),reinterpret_cast<uint32_t*>(output.data()));},
      [&](const char* variant){auto actual=output.download();std::vector<float> values(N),ref=expected;for(int i=0;i<N;++i){values[i]=packed_math::decode(actual[i]);if(std::isnan(values[i])&&std::isnan(ref[i]))values[i]=ref[i]=0;}bench::verify(values,ref,variant);});
}
