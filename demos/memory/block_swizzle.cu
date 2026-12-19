#include "benchmark.cuh"
constexpr int M=16,N=8192,K=8192,Threads=128,Group=8;

// Memory-dominated pairwise dot product: A fits in cache while B is far larger.
// Neighboring CTAs in the grouped mapping reuse a B row across multiple A rows.
template<bool Grouped>
__global__ void pairwise(const float* a,const float* b,float* output) {
  __shared__ float partial[Threads/32];
  int linear=blockIdx.x, row,col;
  if constexpr(Grouped){row=linear/(Group*N)*Group+linear%Group;col=(linear%(Group*N))/Group;}
  else{row=linear/N;col=linear%N;}
  int lane=threadIdx.x&31;float sum=0;
  for(int j=threadIdx.x;j<K;j+=Threads)sum=fmaf(a[row*K+j],b[col*K+j],sum);
#pragma unroll
  for(int d=16;d;d/=2)sum+=__shfl_down_sync(0xffffffff,sum,d);
  if(!lane)partial[threadIdx.x/32]=sum;__syncthreads();
  if(threadIdx.x<32){sum=lane<Threads/32?partial[lane]:0;
#pragma unroll
    for(int d=16;d;d/=2)sum+=__shfl_down_sync(0xffffffff,sum,d);
    if(!lane)output[row*N+col]=sum;}
}
int main(int argc,char** argv) {
  std::vector<float> a(M*K),expected(M*N);auto b=bench::input(size_t(N)*K);
  for(int r=0;r<M;++r)for(int j=0;j<K;++j)a[r*K+j]=float((r%7-3)*(j%5-2));
  for(int c=0;c<N;++c){float sum=0;for(int j=0;j<K;++j)sum+=(j%5-2)*b[c*K+j];for(int r=0;r<M;++r)expected[r*N+c]=(r%7-3)*sum;}
  bench::DeviceBuffer<float> da(a),db(b),output(expected.size());
  bench::compare("block-swizzle",bench::options(argc,argv),
      [&]{pairwise<false><<<M*N,Threads>>>(da.data(),db.data(),output.data());},
      [&]{pairwise<true><<<M*N,Threads>>>(da.data(),db.data(),output.data());},output,expected);
}
