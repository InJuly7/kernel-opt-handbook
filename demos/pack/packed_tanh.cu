#include "packed_math.cuh"

// Compare two scalar tanh instructions with one pair operation, same data and recurrence.
int main(int argc, char** argv) {
#if PACK_BF16
  const char* id = "packed-tanh-bf16";
#else
  const char* id = "packed-tanh";
#endif
  return packed_math::run<packed_math::Tanh>(id, argc, argv, 0, 0, 0, 0.035);
}
