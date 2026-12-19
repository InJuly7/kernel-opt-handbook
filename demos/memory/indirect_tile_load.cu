#include "benchmark.cuh"
constexpr int Sources = 2048, Routes = 8192, Width = 1024, Threads = 128;

__global__ void gather_rows(const float* x, const int* routes, float* gathered) {
  int route = blockIdx.x;
  const float4* src = reinterpret_cast<const float4*>(x + routes[route] * Width);
  float4* dst = reinterpret_cast<float4*>(gathered + route * Width);
  for (int i = threadIdx.x; i < Width / 4; i += Threads) dst[i] = src[i];
}

template <bool Indexed>
__global__ void routed_dot(const float* x, const float* weights, const int* routes, float* out) {
  __shared__ float partial[Threads];
  int route = blockIdx.x, row = Indexed ? routes[route] : route;
  float sum = 0;
  for (int i = threadIdx.x; i < Width; i += Threads) sum = fmaf(x[row * Width + i], weights[i], sum);
  partial[threadIdx.x] = sum;
  __syncthreads();
  for (int delta = Threads / 2; delta; delta /= 2) {
    if (threadIdx.x < delta) partial[threadIdx.x] += partial[threadIdx.x + delta];
    __syncthreads();
  }
  if (threadIdx.x == 0) out[route] = partial[0];
}

int main(int argc, char** argv) {
  auto x = bench::input(size_t(Sources) * Width, 23), w = bench::input(Width, 29);
  std::vector<int> routes(Routes);
  std::vector<float> expected(Routes);
  for (int r = 0; r < Routes; ++r) {
    routes[r] = (r * 171 + r / 7) % Sources;
    for (int i = 0; i < Width; ++i) expected[r] += x[routes[r] * Width + i] * w[i];
  }
  bench::DeviceBuffer<float> dx(x), dw(w), gathered(size_t(Routes) * Width), out(Routes);
  bench::DeviceBuffer<int> dr(routes);
  bench::compare("indirect-tile-load", bench::options(argc, argv),
      [&] {
        gather_rows<<<Routes, Threads>>>(dx.data(), dr.data(), gathered.data());
        routed_dot<false><<<Routes, Threads>>>(gathered.data(), dw.data(), dr.data(), out.data());
      },
      [&] { routed_dot<true><<<Routes, Threads>>>(dx.data(), dw.data(), dr.data(), out.data()); },
      out, expected, 1e-5, 1e-6);
}
