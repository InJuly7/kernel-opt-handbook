# 课程覆盖审计

原始策略 52 个，Pack 子项 22 个。独立 CUDA 源文件 84 个，共 185 个实验配置。

| 范围 | 总数 | 达到预测 | 等待架构 | 其余待验证 |
|---|---:|---:|---:|---:|
| 原始策略 | 52 | 51 | 1 | 0 |
| Pack 子项 | 22 | 20 | 2 | 0 |
| 所有独立实验 | 185 | 168 | 17 | 0 |
| Hopper 实验 | 168 | 168 | 0 | 0 |

Hopper 已具备双份源级 NCU 数据：168/168。

## 硬件与验证未决项

- [block-scaled-mma](../demos/architecture/block_scaled_mma.cu) — sm_120a，等待架构
- [packed-fp32-arithmetic](../demos/pack/packed_fp32_arithmetic.cu) — sm_100a，等待架构
- [packed-low-fp-extension](../demos/pack/packed_low_fp_extension.cu) — sm_100a，等待架构
- [packed-fp32-sub](../demos/pack/packed_fp32_arithmetic.cu) — sm_100a，等待架构
- [packed-fp32-mul](../demos/pack/packed_fp32_arithmetic.cu) — sm_100a，等待架构
- [packed-fp32-fma](../demos/pack/packed_fp32_arithmetic.cu) — sm_100a，等待架构
- [packed-fp6-encode-e2m3](../demos/pack/packed_fp6_convert.cu) — sm_100a，等待架构
- [packed-fp6-decode-e2m3](../demos/pack/packed_fp6_convert.cu) — sm_100a，等待架构
- [packed-fp6-encode-e3m2](../demos/pack/packed_fp6_convert.cu) — sm_100a，等待架构
- [packed-fp6-decode-e3m2](../demos/pack/packed_fp6_convert.cu) — sm_100a，等待架构
- [packed-e8m0-encode](../demos/pack/packed_e8m0_convert.cu) — sm_100a，等待架构
- [packed-e8m0-decode](../demos/pack/packed_e8m0_convert.cu) — sm_100a，等待架构
- [packed-rs-fp4-x4](../demos/pack/packed_stochastic_rounding.cu) — sm_100a，等待架构
- [packed-rs-fp6-e2m3-x4](../demos/pack/packed_stochastic_rounding.cu) — sm_100a，等待架构
- [packed-rs-fp6-e3m2-x4](../demos/pack/packed_stochastic_rounding.cu) — sm_100a，等待架构
- [packed-rs-fp8-e4m3-x4](../demos/pack/packed_stochastic_rounding.cu) — sm_100a，等待架构
- [packed-rs-fp8-e5m2-x4](../demos/pack/packed_stochastic_rounding.cu) — sm_100a，等待架构

## 初始策略逐项覆盖

| 策略 ID | 状态 |
|---|---|
| [coalesced-access](../demos/memory/coalesced_access.cu) | 达到预测 |
| [vectorized-load-store](../demos/memory/vectorized_load_store.cu) | 达到预测 |
| [shared-memory-staging](../demos/memory/shared_memory_staging.cu) | 达到预测 |
| [smem-padding](../demos/memory/smem_padding.cu) | 达到预测 |
| [smem-swizzle](../demos/memory/smem_swizzle.cu) | 达到预测 |
| [layout-transform](../demos/memory/layout_transform.cu) | 达到预测 |
| [block-swizzle](../demos/memory/block_swizzle.cu) | 达到预测 |
| [cache-policy](../demos/memory/cache_policy.cu) | 达到预测 |
| [smem-storage-reuse](../demos/memory/smem_storage_reuse.cu) | 达到预测 |
| [collective-store](../demos/memory/collective_store.cu) | 达到预测 |
| [vector-tail-predication](../demos/memory/vector_tail_predication.cu) | 达到预测 |
| [packed-arithmetic](../LEARNING_ORDER.md) | 达到预测 |
| [packed-convert](../LEARNING_ORDER.md) | 达到预测 |
| [packed-predicate](../demos/instruction/packed_predicate.cu) | 达到预测 |
| [fused-arithmetic](../demos/instruction/fused_arithmetic.cu) | 达到预测 |
| [loop-unroll](../demos/instruction/loop_unroll.cu) | 达到预测 |
| [instruction-level-parallelism](../demos/instruction/instruction_level_parallelism.cu) | 达到预测 |
| [register-reuse](../demos/instruction/register_reuse.cu) | 达到预测 |
| [index-simplification](../demos/instruction/index_simplification.cu) | 达到预测 |
| [special-function](../demos/instruction/special_function.cu) | 达到预测 |
| [mixed-precision](../demos/instruction/mixed_precision.cu) | 达到预测 |
| [quantized-representation](../demos/instruction/quantized_representation.cu) | 达到预测 |
| [thread-coarsening](../demos/parallel/thread_coarsening.cu) | 达到预测 |
| [cta-tiling](../demos/parallel/cta_tiling.cu) | 达到预测 |
| [thread-tiling](../demos/parallel/thread_tiling.cu) | 达到预测 |
| [warp-mma-tiling](../demos/parallel/warp_mma_tiling.cu) | 达到预测 |
| [warp-swizzle](../demos/parallel/warp_swizzle.cu) | 达到预测 |
| [warp-reduction](../demos/parallel/warp_reduction.cu) | 达到预测 |
| [hierarchical-reduction](../demos/parallel/hierarchical_reduction.cu) | 达到预测 |
| [subwarp-mapping](../demos/parallel/subwarp_mapping.cu) | 达到预测 |
| [work-partition](../demos/parallel/work_partition.cu) | 达到预测 |
| [fine-grained-tiling](../demos/parallel/fine_grained_tiling.cu) | 达到预测 |
| [online-reduction](../demos/parallel/online_reduction.cu) | 达到预测 |
| [kernel-fusion](../demos/parallel/kernel_fusion.cu) | 达到预测 |
| [atomic-contention](../demos/parallel/atomic_contention.cu) | 达到预测 |
| [software-prefetch](../demos/pipeline/software_prefetch.cu) | 达到预测 |
| [smem-double-buffer](../demos/pipeline/smem_double_buffer.cu) | 达到预测 |
| [register-double-buffer](../demos/pipeline/register_double_buffer.cu) | 达到预测 |
| [async-copy](../demos/pipeline/async_copy.cu) | 达到预测 |
| [multistage-pipeline](../demos/pipeline/multistage_pipeline.cu) | 达到预测 |
| [async-granularity](../demos/pipeline/async_granularity.cu) | 达到预测 |
| [warp-specialization](../demos/pipeline/warp_specialization.cu) | 达到预测 |
| [selective-synchronization](../demos/pipeline/selective_synchronization.cu) | 达到预测 |
| [register-budget](../demos/pipeline/register_budget.cu) | 达到预测 |
| [persistent-scheduling](../demos/pipeline/persistent_scheduling.cu) | 达到预测 |
| [tensor-core-dispatch](../demos/architecture/tensor_core_dispatch.cu) | 达到预测 |
| [matrix-fragment-load](../demos/architecture/matrix_fragment_load.cu) | 达到预测 |
| [tma-load](../demos/architecture/tma_load.cu) | 达到预测 |
| [tma-store](../demos/architecture/tma_store.cu) | 达到预测 |
| [wgmma-operand-placement](../demos/architecture/wgmma_operand_placement.cu) | 达到预测 |
| [wgmma-async-overlap](../demos/architecture/wgmma_async_overlap.cu) | 达到预测 |
| [block-scaled-mma](../demos/architecture/block_scaled_mma.cu) | 等待架构 |
| [packed-load-store](../demos/pack/packed_load_store.cu) | 达到预测 |
| [packed-add](../demos/pack/packed_add.cu) | 达到预测 |
| [packed-sub](../demos/pack/packed_sub.cu) | 达到预测 |
| [packed-mul](../demos/pack/packed_mul.cu) | 达到预测 |
| [packed-fma](../demos/pack/packed_fma.cu) | 达到预测 |
| [packed-neg](../demos/pack/packed_neg.cu) | 达到预测 |
| [packed-abs](../demos/pack/packed_abs.cu) | 达到预测 |
| [packed-min](../demos/pack/packed_min.cu) | 达到预测 |
| [packed-max](../demos/pack/packed_max.cu) | 达到预测 |
| [packed-tanh](../demos/pack/packed_tanh.cu) | 达到预测 |
| [packed-exp2](../demos/pack/packed_exp2.cu) | 达到预测 |
| [packed-comparison](../demos/pack/packed_comparison.cu) | 达到预测 |
| [packed-fp-convert](../demos/pack/packed_fp_convert.cu) | 达到预测 |
| [packed-int-convert](../demos/pack/packed_int_convert.cu) | 达到预测 |
| [packed-int16-native](../demos/pack/packed_int16_native.cu) | 达到预测 |
| [packed-int-simd](../demos/pack/packed_int_simd.cu) | 达到预测 |
| [packed-int-dot](../demos/pack/packed_int_dot.cu) | 达到预测 |
| [packed-data-movement](../demos/pack/packed_data_movement.cu) | 达到预测 |
| [packed-atomic](../demos/pack/packed_atomic.cu) | 达到预测 |
| [packed-math-api](../demos/pack/packed_math_api.cu) | 达到预测 |
| [packed-fp32-arithmetic](../demos/pack/packed_fp32_arithmetic.cu) | 等待架构 |
| [packed-low-fp-extension](../demos/pack/packed_low_fp_extension.cu) | 等待架构 |
