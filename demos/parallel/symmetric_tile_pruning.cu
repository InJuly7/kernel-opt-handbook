#include "benchmark.cuh"
#include <cuda_bf16.h>
#include <mma.h>
using namespace nvcuda;
constexpr int N = 1024, K = 512, Tile = 16, Tiles = N / Tile, Warps = 4;

template <bool Triangle>
__global__ void gram(const __nv_bfloat16* input, float* output, const int2* coordinates, int tile_count) {
  int work = blockIdx.x * Warps + threadIdx.x / 32;
  if (work >= tile_count) return;
  int r, c;
  if constexpr (Triangle) {
    int2 pair = coordinates[work];
    r = pair.x; c = pair.y;
  } else {
    r = work / Tiles; c = work % Tiles;
  }
  int row = r * Tile, col = c * Tile;
  wmma::fragment<wmma::matrix_a, Tile, Tile, Tile, __nv_bfloat16, wmma::row_major> a;
  wmma::fragment<wmma::matrix_b, Tile, Tile, Tile, __nv_bfloat16, wmma::col_major> b;
  wmma::fragment<wmma::accumulator, Tile, Tile, Tile, float> acc;
  wmma::fill_fragment(acc, 0.f);
  for (int k = 0; k < K; k += Tile) {
    wmma::load_matrix_sync(a, input + row * K + k, K);
    wmma::load_matrix_sync(b, input + col * K + k, K);
    wmma::mma_sync(acc, a, b, acc);
  }
  wmma::store_matrix_sync(output + row * N + col, acc, N, wmma::mem_row_major);
  if constexpr (Triangle) {
    // Same register fragment stored column-major at the transposed tile.
    if (r != c) wmma::store_matrix_sync(output + col * N + row, acc, N, wmma::mem_col_major);
  }
}

int main(int argc, char** argv) {
  std::vector<__nv_bfloat16> a(N * K);
  std::vector<float> expected(N * N);
  int pp = 0, pq = 0, qq = 0;
  for (int k = 0; k < K; ++k) {
    int p = k % 7 - 3, q = k % 5 - 2;
    pp += p * p; pq += p * q; qq += q * q;
    for (int r = 0; r < N; ++r)
      a[r * K + k] = __float2bfloat16(float((r % 7 - 3) * p + (r % 5 - 2) * q));
  }
  for (int r = 0; r < N; ++r) for (int c = 0; c < N; ++c)
    expected[r * N + c] = float((r % 7 - 3) * (c % 7 - 3) * pp
      + ((r % 7 - 3) * (c % 5 - 2) + (r % 5 - 2) * (c % 7 - 3)) * pq
      + (r % 5 - 2) * (c % 5 - 2) * qq);
  std::vector<int2> coordinates;
  for (int r = 0; r < Tiles; ++r) for (int c = 0; c <= r; ++c) coordinates.push_back(make_int2(r, c));
  bench::DeviceBuffer<__nv_bfloat16> input(a);
  bench::DeviceBuffer<int2> map(coordinates);
  bench::DeviceBuffer<float> out(expected.size());
  bench::compare("symmetric-tile-pruning", bench::options(argc, argv),
      [&] { gram<false><<<bench::blocks(Tiles * Tiles, Warps), Warps * 32>>>(input.data(), out.data(), map.data(), Tiles * Tiles); },
      [&] { gram<true><<<bench::blocks(coordinates.size(), Warps), Warps * 32>>>(input.data(), out.data(), map.data(), coordinates.size()); },
      out, expected);
}
