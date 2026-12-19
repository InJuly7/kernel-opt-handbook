#include "benchmark.cuh"
constexpr int Queries = 512, KV = 16384, MaxSpan = 1024, Threads = 256;

template <bool Direct>
__global__ void score(const float* q, const float* k, const int2* spans, float* output) {
  int row = blockIdx.y, i = blockIdx.x * blockDim.x + threadIdx.x;
  int2 span = spans[row];
  if (i < span.y) {
    int key = span.x + i;
    float result = 0;
#pragma unroll
    for (int j = 0; j < 4; ++j) result = fmaf(q[row * 4 + j], k[key * 4 + j], result);
    if constexpr (Direct) output[row * MaxSpan + i] = result;
    else output[size_t(row) * KV + key] = result;
  } else if constexpr (Direct) {
    output[row * MaxSpan + i] = 0;
  }
}

__global__ void compact(const float* dense, const int2* spans, float* output) {
  int row = blockIdx.y, i = blockIdx.x * blockDim.x + threadIdx.x;
  int2 span = spans[row];
  output[row * MaxSpan + i] = i < span.y ? dense[size_t(row) * KV + span.x + i] : 0;
}

int main(int argc, char** argv) {
  auto q = bench::input(Queries * 4, 73), k = bench::input(KV * 4, 71);
  std::vector<int2> spans(Queries);
  std::vector<float> expected(Queries * MaxSpan);
  for (int r = 0; r < Queries; ++r) {
    int len = (r * 47) % (MaxSpan + 1), start = (r * 151) % (KV - len + 1);
    spans[r] = make_int2(start, len);
    for (int i = 0; i < len; ++i) for (int j = 0; j < 4; ++j)
      expected[r * MaxSpan + i] += q[r * 4 + j] * k[(start + i) * 4 + j];
  }
  bench::DeviceBuffer<float> dq(q), dk(k), dense(size_t(Queries) * KV), out(expected.size());
  bench::DeviceBuffer<int2> meta(spans);
  dim3 grid(MaxSpan / Threads, Queries);
  bench::compare("ragged-output-compaction", bench::options(argc, argv),
      [&] {
        score<false><<<grid, Threads>>>(dq.data(), dk.data(), meta.data(), dense.data());
        compact<<<grid, Threads>>>(dense.data(), meta.data(), out.data());
      },
      [&] { score<true><<<grid, Threads>>>(dq.data(), dk.data(), meta.data(), out.data()); },
      out, expected);
}
