#include "multigpu.cuh"
constexpr int Ranks = 2, Count = 1 << 20, TransferCount = 1 << 23;
constexpr int Threads = 256, Rounds = 256;

__global__ void down_work(const unsigned* input, unsigned* output) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  unsigned value = input[i];
#pragma unroll 1
  for (int round = 0; round < Rounds; ++round)
    value = (value ^ (value >> 13)) * 1664525u + 1013904223u;
  output[i] = value;
}

int main(int argc, char** argv) {
  multi::enable_peers(Ranks);
  std::vector<unsigned> input(Count), expected(Count), payload(TransferCount);
  for (int i = 0; i < Count; ++i) {
    unsigned value = input[i] = unsigned(i) * 13u + 17u;
    for (int round = 0; round < Rounds; ++round)
      value = (value ^ (value >> 13)) * 1664525u + 1013904223u;
    expected[i] = value;
  }
  for (int i = 0; i < TransferCount; ++i) payload[i] = unsigned(i) * 733u + 117u;
  bench::DeviceBuffer<unsigned> in(input), out(Count), send(payload);
  multi::DeviceBuffer<unsigned> receive(1, TransferCount);
  cudaStream_t compute, transfer;
  cudaEvent_t kickoff, compute_done, transfer_done;
  CUDA_CHECK(cudaStreamCreateWithFlags(&compute, cudaStreamNonBlocking));
  CUDA_CHECK(cudaStreamCreateWithFlags(&transfer, cudaStreamNonBlocking));
  CUDA_CHECK(cudaEventCreateWithFlags(&kickoff, cudaEventDisableTiming));
  CUDA_CHECK(cudaEventCreateWithFlags(&compute_done, cudaEventDisableTiming));
  CUDA_CHECK(cudaEventCreateWithFlags(&transfer_done, cudaEventDisableTiming));
  auto launch = [&](bool overlap) {
    // The default stream joins both branches before the next iteration and
    // the benchmark's timing event. Each branch uses independent input data.
    CUDA_CHECK(cudaEventRecord(kickoff));
    CUDA_CHECK(cudaStreamWaitEvent(compute, kickoff));
    CUDA_CHECK(cudaStreamWaitEvent(transfer, kickoff));
    down_work<<<Count / Threads, Threads, 0, compute>>>(in.data(), out.data());
    CUDA_CHECK(cudaEventRecord(compute_done, compute));
    if (!overlap) CUDA_CHECK(cudaStreamWaitEvent(transfer, compute_done));
    CUDA_CHECK(cudaMemcpyPeerAsync(receive.data(), 1, send.data(), 0,
                                  TransferCount * sizeof(unsigned), transfer));
    CUDA_CHECK(cudaEventRecord(transfer_done, transfer));
    CUDA_CHECK(cudaStreamWaitEvent(0, compute_done));
    CUDA_CHECK(cudaStreamWaitEvent(0, transfer_done));
  };
  auto opt = bench::options(argc, argv);
  int calls[2] = {};
  auto checked = [&](bool overlap) {
    if (calls[overlap]++ == 0 && opt.profile.empty()) {
      out.poison();
      multi::select(1);
      CUDA_CHECK(cudaMemset(receive.data(), 0xff, TransferCount * sizeof(unsigned)));
      CUDA_CHECK(cudaDeviceSynchronize());
      multi::select(0);
      CUDA_CHECK(cudaDeviceSynchronize());
    }
    launch(overlap);
  };
  bench::compare("peer-compute-overlap", opt, [&] { checked(false); }, [&] { checked(true); },
      [&](const char* variant) {
        bench::verify(out.download(), expected, variant);
        bench::verify(receive.download(), payload, variant);
      });
  CUDA_CHECK(cudaEventDestroy(kickoff));
  CUDA_CHECK(cudaEventDestroy(compute_done));
  CUDA_CHECK(cudaEventDestroy(transfer_done));
  CUDA_CHECK(cudaStreamDestroy(compute));
  CUDA_CHECK(cudaStreamDestroy(transfer));
}
