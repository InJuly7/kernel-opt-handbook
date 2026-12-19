#include "gemm.cuh"
using namespace nvcuda;
constexpr int M = 256, N = 256, K = 1024, Tile = 16, Warps = 4;

__global__ void tensor_tf32(const float* a, const float* b, float* c) {
  int row = blockIdx.y * Tile, col = (blockIdx.x * Warps + threadIdx.x / 32) * Tile;
  wmma::fragment<wmma::matrix_a, 16, 16, 8, wmma::precision::tf32, wmma::row_major> af;
  wmma::fragment<wmma::matrix_b, 16, 16, 8, wmma::precision::tf32, wmma::col_major> bf;
  wmma::fragment<wmma::accumulator, 16, 16, 8, float> acc;
  wmma::fill_fragment(acc, 0.0f);
  for (int k = 0; k < K; k += 8) {
    wmma::load_matrix_sync(af, a + row * K + k, K);
    wmma::load_matrix_sync(bf, b + col * K + k, K);
    wmma::mma_sync(acc, af, bf, acc);
  }
  wmma::store_matrix_sync(c + row * N + col, acc, N, wmma::mem_row_major);
}

int main(int argc, char** argv) {
  // Every integer input is exactly representable in TF32. The experiment
  // keeps the FP32 storage format and accumulation; arbitrary FP32 inputs
  // would need rounding and an accuracy budget.
  gemm_demo::Data<float> host(M, N, K);
  bench::DeviceBuffer<float> a(host.a), b(host.b), out(host.expected.size());
  bench::compare("tf32-tensor-core-dispatch", bench::options(argc, argv),
      [&] { gemm_demo::tiled<float, 2, 32><<<dim3(N / 32, M / 32), dim3(16, 16), 2 * 32 * 32 * sizeof(float)>>>(a.data(), b.data(), out.data(), M, N, K); },
      [&] { tensor_tf32<<<dim3(N / (Tile * Warps), M / Tile), Warps * 32>>>(a.data(), b.data(), out.data()); },
      out, host.expected);
}
