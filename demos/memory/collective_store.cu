#include "copy.cuh"

constexpr int Threads = 128, N = 1 << 21;

// Four lanes hold a 4x4 register tile in row-major order. The epilogue writes
// column-major order. Two butterfly exchanges permit a 128-bit store per lane.
template <bool Collective>
__global__ void epilogue(const float4* input, float* output) {
  int tid = blockIdx.x * blockDim.x + threadIdx.x;
  int row = tid & 3, base = (tid & ~3) * 4;
  float4 v = input[tid];
  v.x += 1; v.y += 1; v.z += 1; v.w += 1;
  if constexpr (!Collective) {
    copy_demo::scalar_store(output + base + row, v.x);
    copy_demo::scalar_store(output + base + 4 + row, v.y);
    copy_demo::scalar_store(output + base + 8 + row, v.z);
    copy_demo::scalar_store(output + base + 12 + row, v.w);
  } else {
    bool bit0 = row & 1;
    float p = __shfl_xor_sync(0xffffffff, bit0 ? v.x : v.y, 1);
    float q = __shfl_xor_sync(0xffffffff, bit0 ? v.z : v.w, 1);
    if (bit0) { v.x = p; v.z = q; }
    else { v.y = p; v.w = q; }
    bool bit1 = row & 2;
    p = __shfl_xor_sync(0xffffffff, bit1 ? v.x : v.z, 2);
    q = __shfl_xor_sync(0xffffffff, bit1 ? v.y : v.w, 2);
    if (bit1) { v.x = p; v.y = q; }
    else { v.z = p; v.w = q; }
    reinterpret_cast<float4*>(output)[tid] = v;
  }
}

int main(int argc, char** argv) {
  auto host = bench::input(N);
  std::vector<float> expected(N);
  for (int i = 0; i < N; i += 16)
    for (int r = 0; r < 4; ++r) for (int c = 0; c < 4; ++c)
      expected[i + 4 * c + r] = host[i + 4 * r + c] + 1;
  bench::DeviceBuffer<float> input(host), output(N);
  bench::compare("collective-store", bench::options(argc, argv),
      [&] { epilogue<false><<<N / 4 / Threads, Threads>>>(reinterpret_cast<const float4*>(input.data()), output.data()); },
      [&] { epilogue<true><<<N / 4 / Threads, Threads>>>(reinterpret_cast<const float4*>(input.data()), output.data()); }, output, expected);
}
