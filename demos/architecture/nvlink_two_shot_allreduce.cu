#include "multigpu.cuh"

constexpr int Ranks = 4, Count = 1 << 24, Chunk = Count / Ranks, Threads = 256;
struct Inputs { const float* ranks[Ranks]; };

__global__ void sum_slice(Inputs inputs, float* output, int offset, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) {
    float sum = 0;
#pragma unroll
    for (int rank = 0; rank < Ranks; ++rank) sum += inputs.ranks[rank][offset + i];
    output[i] = sum;
  }
}

__global__ void gather_slices(Inputs chunks, float* output) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  output[i] = chunks.ranks[i / Chunk][i % Chunk];
}

int main(int argc, char** argv) {
  multi::enable_peers(Ranks);
  multi::Buffers<float, Ranks> inputs(Count), scratch(Chunk), output(Count);
  std::vector<float> expected(Count, 0);
  Inputs sources{}, chunks{};
  for (int rank = 0; rank < Ranks; ++rank) {
    auto host = bench::input(Count, rank + 3);
    for (int i = 0; i < Count; ++i) expected[i] += host[i];
    inputs.upload(rank, host);
    sources.ranks[rank] = inputs.pointer(rank);
    chunks.ranks[rank] = scratch.pointer(rank);
  }
  // GPU0 CUDA events bracket all peer launches and host synchronization of
  // each phase, measuring end-to-end completion of all four GPUs.
  auto verify = [&](const char* variant) {
    for (int rank = 0; rank < Ranks; ++rank)
      bench::verify(output.download(rank), expected, variant);
  };
  bench::compare("nvlink-two-shot-allreduce", bench::options(argc, argv),
      [&] {
        for (int rank = 0; rank < Ranks; ++rank) {
          multi::select(rank);
          sum_slice<<<Count / Threads, Threads>>>(sources, output.pointer(rank), 0, Count);
        }
        multi::synchronize(Ranks);
      },
      [&] {
        for (int rank = 0; rank < Ranks; ++rank) {
          multi::select(rank);
          sum_slice<<<Chunk / Threads, Threads>>>(sources, scratch.pointer(rank), rank * Chunk, Chunk);
        }
        multi::synchronize(Ranks);
        for (int rank = 0; rank < Ranks; ++rank) {
          multi::select(rank);
          gather_slices<<<Count / Threads, Threads>>>(chunks, output.pointer(rank));
        }
        multi::synchronize(Ranks);
      }, verify);
}
