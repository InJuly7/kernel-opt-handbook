#pragma once
#include "benchmark.cuh"

namespace copy_demo {
__device__ __forceinline__ float scalar_load(const float* address) {
  float value;
  asm volatile("ld.global.f32 %0, [%1];" : "=f"(value) : "l"(address) : "memory");
  return value;
}
__device__ __forceinline__ void scalar_store(float* address, float value) {
  asm volatile("st.global.f32 [%0], %1;" :: "l"(address), "f"(value) : "memory");
}
}
