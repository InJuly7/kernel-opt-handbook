#pragma once
#include "benchmark.cuh"
#include <cuda_fp16.h>
#include <mma.h>

namespace gemm_demo {
using namespace nvcuda;

// Integer-valued low-rank inputs allow a full independent O(M*N) reference.
// B is column-major (N contiguous vectors of length K) for both SIMT and WMMA.
template <typename T> struct Data {
  std::vector<T> a, b;
  std::vector<float> expected;
  Data(int m, int n, int k) : a(size_t(m)*k), b(size_t(n)*k), expected(size_t(m)*n) {
    int pp = 0, pq = 0, qq = 0;
    for (int j = 0; j < k; ++j) {
      int p = j % 7 - 3, q = j % 5 - 2;
      pp += p*p; pq += p*q; qq += q*q;
    }
    for (int r = 0; r < m; ++r) for (int j = 0; j < k; ++j)
      a[r*k+j] = T(float((r%7-3)*(j%7-3) + (r%5-2)*(j%5-2)));
    for (int c = 0; c < n; ++c) for (int j = 0; j < k; ++j)
      b[c*k+j] = T(float((c%3-1)*(j%7-3) + (c%11-5)*(j%5-2)));
    for (int r = 0; r < m; ++r) for (int c = 0; c < n; ++c) {
      int ap = r%7-3, aq = r%5-2, bp = c%3-1, bq = c%11-5;
      expected[r*n+c] = float(ap*bp*pp + (ap*bq+aq*bp)*pq + aq*bq*qq);
    }
  }
};

template <typename T>
__global__ void naive_baseline(const T* a, const T* b, float* c, int m, int n, int k) {
  int row = blockIdx.y * blockDim.y + threadIdx.y;
  int col = blockIdx.x * blockDim.x + threadIdx.x;
  float sum = 0;
#pragma unroll 4
  for (int j = 0; j < k; ++j) sum = fmaf(float(a[row*k+j]), float(b[col*k+j]), sum);
  c[row*n+col] = sum;
}

template <typename T, int PerThread, int KTile>
__global__ void tiled(const T* a, const T* b, float* c, int m, int n, int k) {
  constexpr int Block = 16, Tile = Block * PerThread;
  extern __shared__ float smem[];
  float* sa = smem;
  float* sb = smem + Tile*KTile;
  int tx = threadIdx.x, ty = threadIdx.y, tid = ty*Block+tx;
  int row0 = blockIdx.y*Tile, col0 = blockIdx.x*Tile;
  float accum[PerThread][PerThread] = {};
  for (int start = 0; start < k; start += KTile) {
    for (int i = tid; i < Tile*KTile; i += Block*Block) {
      int r = i / KTile, j = i % KTile;
      sa[r*KTile+j] = float(a[(row0+r)*k+start+j]);
      sb[r*KTile+j] = float(b[(col0+r)*k+start+j]);
    }
    __syncthreads();
#pragma unroll 8
    for (int j = 0; j < KTile; ++j) {
      float ar[PerThread], br[PerThread];
#pragma unroll
      for (int v = 0; v < PerThread; ++v) {
        ar[v] = sa[(ty+v*Block)*KTile+j];
        br[v] = sb[(tx+v*Block)*KTile+j];
      }
#pragma unroll
      for (int r = 0; r < PerThread; ++r)
#pragma unroll
        for (int col = 0; col < PerThread; ++col)
          accum[r][col] = fmaf(ar[r], br[col], accum[r][col]);
    }
    __syncthreads();
  }
#pragma unroll
  for (int r = 0; r < PerThread; ++r)
#pragma unroll
    for (int col = 0; col < PerThread; ++col)
      c[(row0+ty+r*Block)*n+col0+tx+col*Block] = accum[r][col];
}

template <int RowTiles, int ColTiles, bool Grouped, bool Serpentine>
__global__ void tensor(const __half* a, const __half* b, float* c, int m, int n, int k) {
  constexpr int Tile = 16, Warps = 4;
  int warp = threadIdx.x / 32;
  int tiles_n = n / (Tile * ColTiles), tiles_m = m / (Tile * RowTiles);
  int block = blockIdx.x;
  int warp_tile = block * Warps + warp;
  if (warp_tile >= tiles_m * tiles_n) return;
  int tile_row, tile_col;
  if constexpr (Grouped) {
    constexpr int Group = 8;
    int group = warp_tile / (Group * tiles_n);
    int local = warp_tile % (Group * tiles_n);
    tile_row = group * Group + local % Group;
    tile_col = local / Group;
  } else {
    tile_row = warp_tile / tiles_n; tile_col = warp_tile % tiles_n;
  }
  int row = tile_row * Tile * RowTiles, col = tile_col * Tile * ColTiles;
  wmma::fragment<wmma::accumulator, Tile, Tile, Tile, float> acc[RowTiles][ColTiles];
#pragma unroll
  for (int r = 0; r < RowTiles; ++r)
#pragma unroll
    for (int j = 0; j < ColTiles; ++j) wmma::fill_fragment(acc[r][j], 0);
  for (int start = 0; start < k; start += Tile) {
    wmma::fragment<wmma::matrix_a, Tile, Tile, Tile, __half, wmma::row_major> af[RowTiles];
    wmma::fragment<wmma::matrix_b, Tile, Tile, Tile, __half, wmma::col_major> bf[ColTiles];
#pragma unroll
    for (int r = 0; r < RowTiles; ++r) wmma::load_matrix_sync(af[r], a+(row+r*Tile)*k+start, k);
#pragma unroll
    for (int j = 0; j < ColTiles; ++j) wmma::load_matrix_sync(bf[j], b+(col+j*Tile)*k+start, k);
#pragma unroll
    for (int r = 0; r < RowTiles; ++r)
#pragma unroll
      for (int j = 0; j < ColTiles; ++j) {
        int mapped = Serpentine && (r & 1) ? ColTiles-1-j : j;
        wmma::mma_sync(acc[r][mapped], af[r], bf[mapped], acc[r][mapped]);
      }
  }
#pragma unroll
  for (int r = 0; r < RowTiles; ++r)
#pragma unroll
    for (int j = 0; j < ColTiles; ++j)
      wmma::store_matrix_sync(c+(row+r*Tile)*n+col+j*Tile, acc[r][j], n, wmma::mem_row_major);
}

template <int Mode> int run(const char* id, int argc, char** argv) {
  const int m = Mode == 3 ? 256 : 1024, n = Mode == 3 ? 32768 : m;
  const int k = Mode == 3 ? 4096 : Mode == 5 || Mode == 6 ? 1024 : 512;
  using T = std::conditional_t<(Mode >= 2 && Mode != 5), __half, float>;
  Data<T> data(m, n, k);
  bench::DeviceBuffer<T> a(data.a), b(data.b);
  bench::DeviceBuffer<float> c(data.expected.size());
  auto baseline = [&] {
    if constexpr (Mode == 0) naive_baseline<<<dim3(n/16,m/16),dim3(16,16)>>>(a.data(),b.data(),c.data(),m,n,k);
    else if constexpr (Mode == 1 || Mode == 2) tiled<T,1,16><<<dim3(n/16,m/16),dim3(16,16),2*16*16*sizeof(float)>>>(a.data(),b.data(),c.data(),m,n,k);
    else if constexpr (Mode == 3) tensor<2,2,false,false><<<m*n/(32*32*4),128>>>(a.data(),b.data(),c.data(),m,n,k);
    else if constexpr (Mode == 4) tensor<1,1,false,false><<<m*n/(16*16*4),128>>>(a.data(),b.data(),c.data(),m,n,k);
    else if constexpr (Mode == 5) tiled<T,1,1024><<<dim3(n/16,m/16),dim3(16,16),2*16*1024*sizeof(float)>>>(a.data(),b.data(),c.data(),m,n,k);
    else tensor<4,4,false,false><<<m*n/(64*64*4),128>>>(a.data(),b.data(),c.data(),m,n,k);
  };
  auto optimized = [&] {
    if constexpr (Mode == 0) tiled<T,1,16><<<dim3(n/16,m/16),dim3(16,16),2*16*16*sizeof(float)>>>(a.data(),b.data(),c.data(),m,n,k);
    else if constexpr (Mode == 1) tiled<T,2,16><<<dim3(n/32,m/32),dim3(16,16),2*32*16*sizeof(float)>>>(a.data(),b.data(),c.data(),m,n,k);
    else if constexpr (Mode == 2) tensor<2,2,false,false><<<m*n/(32*32*4),128>>>(a.data(),b.data(),c.data(),m,n,k);
    else if constexpr (Mode == 3) tensor<2,2,true,false><<<m*n/(32*32*4),128>>>(a.data(),b.data(),c.data(),m,n,k);
    else if constexpr (Mode == 4) tensor<2,2,false,false><<<m*n/(32*32*4),128>>>(a.data(),b.data(),c.data(),m,n,k);
    else if constexpr (Mode == 5) tiled<T,1,64><<<dim3(n/16,m/16),dim3(16,16),2*16*64*sizeof(float)>>>(a.data(),b.data(),c.data(),m,n,k);
    else tensor<4,4,false,true><<<m*n/(64*64*4),128>>>(a.data(),b.data(),c.data(),m,n,k);
  };
  if constexpr (Mode == 5) CUDA_CHECK(cudaFuncSetAttribute(tiled<T,1,1024>,cudaFuncAttributeMaxDynamicSharedMemorySize,2*16*1024*sizeof(float)));
  bench::compare(id, bench::options(argc,argv),baseline,optimized,c,data.expected);
  return 0;
}
}
