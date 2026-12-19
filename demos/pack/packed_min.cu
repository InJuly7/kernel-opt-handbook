#include "packed_math.cuh"

// Compare two scalar min instructions with one pair operation, same data and recurrence.
int main(int argc, char** argv) {
#if PACK_BF16
  const char* id = "packed-min-bf16";
#else
  const char* id = "packed-min";
#endif
  return packed_math::run<packed_math::Min>(id, argc, argv, 0, 0.5f);
}
