#pragma once
#include "benchmark.cuh"
#include <array>
#include <memory>

namespace multi {

inline void select(int device) { CUDA_CHECK(cudaSetDevice(device)); }

inline void enable_peers(int ranks) {
  int count;
  CUDA_CHECK(cudaGetDeviceCount(&count));
  if (count < ranks) throw std::runtime_error("not enough visible GPUs");
  for (int source = 0; source < ranks; ++source) {
    select(source);
    for (int peer = 0; peer < ranks; ++peer) {
      if (source == peer) continue;
      int allowed;
      CUDA_CHECK(cudaDeviceCanAccessPeer(&allowed, source, peer));
      if (!allowed) throw std::runtime_error("peer access unavailable on this topology");
      auto status = cudaDeviceEnablePeerAccess(peer, 0);
      if (status == cudaErrorPeerAccessAlreadyEnabled) cudaGetLastError();
      else CUDA_CHECK(status);
    }
  }
  select(0);
}

inline void synchronize(int ranks) {
  for (int rank = 0; rank < ranks; ++rank) {
    select(rank);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
  }
  select(0);
}

template <typename T>
class DeviceBuffer {
 public:
  DeviceBuffer(int device, size_t count) : device_(device) {
    int previous;
    CUDA_CHECK(cudaGetDevice(&previous));
    select(device_);
    buffer_ = std::make_unique<bench::DeviceBuffer<T>>(count);
    select(previous);
  }
  DeviceBuffer(int device, const std::vector<T>& values) : DeviceBuffer(device, values.size()) {
    int previous;
    CUDA_CHECK(cudaGetDevice(&previous));
    select(device_);
    CUDA_CHECK(cudaMemcpy(buffer_->data(), values.data(), values.size() * sizeof(T), cudaMemcpyHostToDevice));
    select(previous);
  }
  ~DeviceBuffer() {
    int previous;
    CUDA_CHECK(cudaGetDevice(&previous));
    select(device_);
    buffer_.reset();
    select(previous);
  }
  T* data() const { return buffer_->data(); }
  std::vector<T> download() const {
    int previous;
    CUDA_CHECK(cudaGetDevice(&previous));
    select(device_);
    auto result = buffer_->download();
    select(previous);
    return result;
  }
 private:
  int device_;
  std::unique_ptr<bench::DeviceBuffer<T>> buffer_;
};

template <typename T, int Ranks>
class Buffers {
 public:
  explicit Buffers(size_t size) : size_(size) {
    for (int rank = 0; rank < Ranks; ++rank) {
      select(rank);
      CUDA_CHECK(cudaMalloc(&pointers_[rank], size * sizeof(T)));
    }
    select(0);
  }
  ~Buffers() {
    for (int rank = 0; rank < Ranks; ++rank) {
      select(rank);
      cudaFree(pointers_[rank]);
    }
    select(0);
  }
  Buffers(const Buffers&) = delete;
  Buffers& operator=(const Buffers&) = delete;
  T* pointer(int rank) const { return pointers_[rank]; }
  void upload(int rank, const std::vector<T>& data) {
    if (data.size() != size_) throw std::runtime_error("invalid input size");
    select(rank);
    CUDA_CHECK(cudaMemcpy(pointers_[rank], data.data(), size_ * sizeof(T), cudaMemcpyHostToDevice));
    select(0);
  }
  std::vector<T> download(int rank) const {
    std::vector<T> data(size_);
    select(rank);
    CUDA_CHECK(cudaMemcpy(data.data(), pointers_[rank], size_ * sizeof(T), cudaMemcpyDeviceToHost));
    select(0);
    return data;
  }
 private:
  size_t size_;
  std::array<T*, Ranks> pointers_{};
};

} // namespace multi
