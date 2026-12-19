#include "benchmark.cuh"
constexpr int Tasks=1<<18, Threads=32;

// Each row is one short reduction task. Persistent CTAs reuse their resident warp
// for a sequence of rows; independent writes eliminate atomic scheduling costs.
template<bool Persistent>
__global__ void tasks(const float* input,float* output) {
  for(int row=blockIdx.x;row<Tasks;row+=Persistent?gridDim.x:Tasks) {
    float sum=input[row*Threads+threadIdx.x];
#pragma unroll
    for(int delta=16;delta;delta/=2)sum+=__shfl_down_sync(0xffffffff,sum,delta);
    if(threadIdx.x==0)output[row]=sum;
  }
}

int main(int argc,char** argv) {
  auto host=bench::input(Tasks*Threads);
  std::vector<float> expected(Tasks,0);
  for(int r=0;r<Tasks;++r)for(int j=0;j<Threads;++j)expected[r]+=host[r*Threads+j];
  bench::DeviceBuffer<float> input(host),output(Tasks);
  int sms=0;CUDA_CHECK(cudaDeviceGetAttribute(&sms,cudaDevAttrMultiProcessorCount,0));
  bench::compare("persistent-scheduling",bench::options(argc,argv),
      [&]{tasks<false><<<Tasks,Threads>>>(input.data(),output.data());},
      [&]{tasks<true><<<sms*16,Threads>>>(input.data(),output.data());},output,expected);
}
