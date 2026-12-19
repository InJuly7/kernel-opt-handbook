#include "benchmark.cuh"
#include <cstdint>
constexpr int Rows = 4096, Cols = 4096, Tile = 32, Threads = 256;

__global__ void unpack(const uint8_t* packed, uint8_t* expanded) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  uint8_t v = packed[i];
  expanded[i * 2] = v & 15;
  expanded[i * 2 + 1] = v >> 4;
}

template <bool Direct>
__global__ void transpose_pack(const uint8_t* input, const uint8_t* expanded, uint8_t* output) {
  __shared__ uint16_t smem[Tile][Tile + 1];
  int rows = blockIdx.y * Tile, cols = blockIdx.x * Tile;
  for (int i = threadIdx.x; i < Tile * Tile; i += Threads) {
    int r = rows + i / Tile, c = cols + i % Tile;
    unsigned a, b;
    if constexpr (Direct) {
      a = input[(2 * r) * (Cols / 2) + c];
      b = input[(2 * r + 1) * (Cols / 2) + c];
    } else {
      const uint8_t* x = expanded + (2 * r) * Cols + 2 * c;
      const uint8_t* y = x + Cols;
      a = unsigned(x[0]) | (unsigned(x[1]) << 4);
      b = unsigned(y[0]) | (unsigned(y[1]) << 4);
    }
    // Low/high nibble of each source byte belongs to two adjacent output rows.
    unsigned even = (a & 15) | ((b & 15) << 4);
    unsigned odd = (a >> 4) | (b & 240);
    smem[i / Tile][i % Tile] = uint16_t(even | (odd << 8));
  }
  __syncthreads();
  for (int i = threadIdx.x; i < Tile * Tile; i += Threads) {
    int c = cols + i / Tile, r = rows + i % Tile;
    uint16_t v = smem[i % Tile][i / Tile];
    output[(2 * c) * (Rows / 2) + r] = uint8_t(v);
    output[(2 * c + 1) * (Rows / 2) + r] = uint8_t(v >> 8);
  }
}

int main(int argc, char** argv) {
  std::vector<uint8_t> packed(Rows * Cols / 2), expected(packed.size());
  unsigned rng = 29;
  for (auto& v : packed) { rng = rng * 1664525u + 1013904223u; v = uint8_t(rng >> 16); }
  for (int r = 0; r < Rows; ++r) for (int c = 0; c < Cols; ++c) {
    unsigned nibble = (packed[r * (Cols / 2) + c / 2] >> (4 * (c & 1))) & 15;
    expected[c * (Rows / 2) + r / 2] |= nibble << (4 * (r & 1));
  }
  bench::DeviceBuffer<uint8_t> data(packed), expanded(Rows * Cols), out(expected.size());
  dim3 grid(Cols / 2 / Tile, Rows / 2 / Tile);
  bench::compare("packed-fp4-transpose", bench::options(argc, argv),
      [&] {
        unpack<<<packed.size() / Threads, Threads>>>(data.data(), expanded.data());
        transpose_pack<false><<<grid, Threads>>>(data.data(), expanded.data(), out.data());
      },
      [&] { transpose_pack<true><<<grid, Threads>>>(data.data(), expanded.data(), out.data()); },
      out, expected);
}
