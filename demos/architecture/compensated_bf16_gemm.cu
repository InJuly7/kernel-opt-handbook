#include "benchmark.cuh"
#include <cuda_bf16.h>
#include <mma.h>
using namespace nvcuda;
constexpr int M = 256, N = 256, K = 2048, Tile = 16;
constexpr float ResidualScale = 1.f / 256.f;

// Shared-memory SIMT matmul with full FP32 weights and BF16 activations.
__global__ void simt(const __nv_bfloat16* a, const float* b, float* c) {
  __shared__ float sa[Tile][Tile], sb[Tile][Tile + 1];
  int x = threadIdx.x, y = threadIdx.y;
  int row = blockIdx.y * Tile + y, col = blockIdx.x * Tile + x;
  float acc = 0;
  for (int start = 0; start < K; start += Tile) {
    sa[y][x] = __bfloat162float(a[row * K + start + x]);
    sb[y][x] = b[(blockIdx.x * Tile + y) * K + start + x];
    __syncthreads();
#pragma unroll
    for (int t = 0; t < Tile; ++t) acc = fmaf(sa[y][t], sb[x][t], acc);
    __syncthreads();
  }
  c[row * N + col] = acc;
}

__global__ void compensated(const __nv_bfloat16* a, const __nv_bfloat16* bh,
                            const __nv_bfloat16* bl, float* c) {
  // Four warps compute four neighboring N tiles. Both products reuse A.
  int warp = threadIdx.x / 32;
  int row = blockIdx.y * Tile, col = (blockIdx.x * 4 + warp) * Tile;
  wmma::fragment<wmma::matrix_a, Tile, Tile, Tile, __nv_bfloat16, wmma::row_major> af;
  wmma::fragment<wmma::matrix_b, Tile, Tile, Tile, __nv_bfloat16, wmma::col_major> hf, lf;
  wmma::fragment<wmma::accumulator, Tile, Tile, Tile, float> hi, lo;
  wmma::fill_fragment(hi, 0.0f);
  wmma::fill_fragment(lo, 0.0f);
  for (int start = 0; start < K; start += Tile) {
    wmma::load_matrix_sync(af, a + row * K + start, K);
    wmma::load_matrix_sync(hf, bh + col * K + start, K);
    wmma::load_matrix_sync(lf, bl + col * K + start, K);
    wmma::mma_sync(hi, af, hf, hi);
    wmma::mma_sync(lo, af, lf, lo);
  }
#pragma unroll
  for (int i = 0; i < hi.num_elements; ++i) hi.x[i] = fmaf(lo.x[i], ResidualScale, hi.x[i]);
  wmma::store_matrix_sync(c + row * N + col, hi, N, wmma::mem_row_major);
}

int main(int argc, char** argv) {
  auto av = bench::input(M * K, 46), w = bench::input(N * K, 78);
  std::vector<__nv_bfloat16> a(av.size()), bh(w.size()), bl(w.size());
  for (size_t i = 0; i < av.size(); ++i) a[i] = __float2bfloat16(av[i]);
  for (size_t i = 0; i < w.size(); ++i) {
    // Add non-BF16 mantissa bits so dropping the residual fails the verifier.
    w[i] = w[i] * 0.731f + float(int(i % 19) - 9) * 0.000013f;
    bh[i] = __float2bfloat16(w[i]);
    bl[i] = __float2bfloat16((w[i] - __bfloat162float(bh[i])) / ResidualScale);
  }
  std::vector<float> expected(M * N);
  double max_high_only_error = 0, max_decomposition_error = 0;
  int high_only_failures = 0;
  for (int r = 0; r < M; ++r) for (int col = 0; col < N; ++col) {
    double sum = 0, high_only = 0, split_reference = 0;
    for (int k = 0; k < K; ++k) {
      float x = av[r * K + k];
      int index = col * K + k;
      float hi = __bfloat162float(bh[index]), lo = __bfloat162float(bl[index]);
      sum += double(x) * w[index];
      high_only += double(x) * hi;
      split_reference += double(x) * (double(hi) + double(lo) * ResidualScale);
    }
    expected[r * N + col] = sum;
    double high_error = std::abs(high_only - sum);
    max_high_only_error = std::max(max_high_only_error, high_error);
    max_decomposition_error = std::max(max_decomposition_error, std::abs(split_reference - sum));
    if (high_error > 8e-4 + 1e-5 * std::abs(sum)) ++high_only_failures;
  }
  if (high_only_failures == 0) throw std::runtime_error("input does not distinguish single and compensated BF16");
  std::printf("CPU weight approximation max absolute errors: single BF16 %.9g, double BF16 %.9g; single BF16 fails %d outputs\n",
              max_high_only_error, max_decomposition_error, high_only_failures);
  bench::DeviceBuffer<__nv_bfloat16> da(a), dh(bh), dl(bl);
  bench::DeviceBuffer<float> dw(w), out(M * N);
  bench::compare("compensated-bf16-gemm", bench::options(argc, argv),
      [&] { simt<<<dim3(N / Tile, M / Tile), dim3(Tile, Tile)>>>(da.data(), dw.data(), out.data()); },
      [&] { compensated<<<dim3(N / (4 * Tile), M / Tile), 128>>>(da.data(), dh.data(), dl.data(), out.data()); },
      out, expected, 8e-4, 1e-5);
}
