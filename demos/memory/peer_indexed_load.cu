#include "multigpu.cuh"
constexpr int Ranks = 2, Sources = 8192, Routes = 8192, Width = 512, Threads = 128;

__global__ void stage_peer_rows(const float4* source, const int* routes, float4* gathered) {
  int route = blockIdx.x;
  int row = routes[route];
  int i = threadIdx.x;
  gathered[route * (Width / 4) + i] = source[row * (Width / 4) + i];
}

template <bool Indirect>
__global__ void dot_rows(const float4* source, const float4* weights, const int* routes, float* output) {
  int route = blockIdx.x, row = Indirect ? routes[route] : route;
  int i = threadIdx.x;
  float4 x = source[row * (Width / 4) + i], w = weights[i];
  float sum = x.x * w.x + x.y * w.y + x.z * w.z + x.w * w.w;
  __shared__ float partial[Threads];
  partial[i] = sum;
  __syncthreads();
  for (int delta = Threads / 2; delta; delta /= 2) {
    if (i < delta) partial[i] += partial[i + delta];
    __syncthreads();
  }
  if (i == 0) output[route] = partial[0];
}

int main(int argc, char** argv) {
  multi::enable_peers(Ranks);
  auto x = bench::input(Sources * Width, 2), w = bench::input(Width, 5);
  std::vector<int> routes(Routes);
  std::vector<float> expected(Routes);
  for (int r = 0; r < Routes; ++r) {
    routes[r] = (r * 59) % Sources;
    for (int j = 0; j < Width; ++j) expected[r] += x[routes[r] * Width + j] * w[j];
  }
  // Only peer GPU 1 owns the source rows. Both variants read precisely the
  // same peer addresses with 16-byte vector loads.
  multi::DeviceBuffer<float> remote(1, x);
  bench::DeviceBuffer<int> dr(routes);
  bench::DeviceBuffer<float> dw(w), staged(Routes * Width), out(Routes);
  auto input = reinterpret_cast<const float4*>(remote.data());
  auto weights = reinterpret_cast<const float4*>(dw.data());
  auto intermediate = reinterpret_cast<float4*>(staged.data());
  bench::compare("peer-indexed-load", bench::options(argc, argv),
      [&] {
        stage_peer_rows<<<Routes, Threads>>>(input, dr.data(), intermediate);
        dot_rows<false><<<Routes, Threads>>>(intermediate, weights, dr.data(), out.data());
      },
      [&] { dot_rows<true><<<Routes, Threads>>>(input, weights, dr.data(), out.data()); },
      out, expected, 1e-5, 1e-6);
}
