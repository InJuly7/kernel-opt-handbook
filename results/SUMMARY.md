# H20 实验结果

正确性通过并实测 236 个实验，其中 233 个达到预测。
耗时来自 CUDA Event 的独立 A/B 测量，NCU 指标来自单独的 profiling run。
指标、SASS 指令与全部迭代保存在 [结构化结果](experiments.json)，[交互报告](report.html) 可查看细节。

| 实验 | 预测 | Baseline (μs) | Optimized (μs) | 加速 | 状态 | NCU | 次数 |
|---|---:|---:|---:|---:|---|---|---:|
| [coalesced-access](../kernels/memory/coalesced_access.cu) | 1.30x | 162.409 | 58.751 | 2.764x | 达到预测 | ✓ | 7 |
| [vectorized-load-store](../kernels/memory/vectorized_load_store.cu) | 1.15x | 7.494 | 3.237 | 2.315x | 达到预测 | ✓ | 7 |
| [shared-memory-staging](../kernels/memory/shared_memory_staging.cu) | 1.40x | 262.611 | 46.044 | 5.704x | 达到预测 | ✓ | 7 |
| [smem-padding](../kernels/memory/smem_padding.cu) | 1.15x | 139.451 | 45.737 | 3.049x | 达到预测 | ✓ | 7 |
| [smem-swizzle](../kernels/memory/smem_swizzle.cu) | 1.15x | 139.458 | 45.731 | 3.050x | 达到预测 | ✓ | 8 |
| [layout-transform](../kernels/memory/layout_transform.cu) | 1.40x | 73.533 | 47.823 | 1.538x | 达到预测 | ✓ | 7 |
| [block-swizzle](../kernels/memory/block_swizzle.cu) | 1.05x | 991.114 | 715.356 | 1.385x | 达到预测 | ✓ | 7 |
| [cache-policy](../kernels/memory/cache_policy.cu) | 1.10x | 42.614 | 6.886 | 6.188x | 达到预测 | ✓ | 8 |
| [smem-storage-reuse](../kernels/memory/smem_storage_reuse.cu) | 1.10x | 34.864 | 21.658 | 1.610x | 达到预测 | ✓ | 7 |
| [collective-store](../kernels/memory/collective_store.cu) | 1.05x | 5.340 | 4.820 | 1.108x | 达到预测 | ✓ | 7 |
| [vector-tail-predication](../kernels/memory/vector_tail_predication.cu) | 1.10x | 7.246 | 3.233 | 2.241x | 达到预测 | ✓ | 7 |
| [packed-predicate](../kernels/instruction/packed_predicate.cu) | 2.00x | 83.202 | 27.277 | 3.050x | 达到预测 | ✓ | 5 |
| [fused-arithmetic](../kernels/instruction/fused_arithmetic.cu) | 1.20x | 6.597 | 4.802 | 1.374x | 达到预测 | ✓ | 5 |
| [loop-unroll](../kernels/instruction/loop_unroll.cu) | 1.10x | 7.919 | 6.281 | 1.261x | 达到预测 | ✓ | 5 |
| [instruction-level-parallelism](../kernels/instruction/instruction_level_parallelism.cu) | 1.40x | 4.268 | 2.866 | 1.489x | 达到预测 | ✓ | 6 |
| [register-reuse](../kernels/instruction/register_reuse.cu) | 1.10x | 13.847 | 10.018 | 1.382x | 达到预测 | ✓ | 6 |
| [index-simplification](../kernels/instruction/index_simplification.cu) | 1.10x | 9.122 | 7.328 | 1.245x | 达到预测 | ✓ | 5 |
| [special-function](../kernels/instruction/special_function.cu) | 1.10x | 13.401 | 11.525 | 1.163x | 达到预测 | ✓ | 5 |
| [mixed-precision](../kernels/instruction/mixed_precision.cu) | 1.15x | 71.026 | 51.323 | 1.384x | 达到预测 | ✓ | 7 |
| [quantized-representation](../kernels/instruction/quantized_representation.cu) | 1.20x | 34.516 | 25.573 | 1.350x | 达到预测 | ✓ | 6 |
| [thread-coarsening](../kernels/parallel/thread_coarsening.cu) | 1.10x | 12.859 | 9.468 | 1.358x | 达到预测 | ✓ | 5 |
| [cta-tiling](../kernels/parallel/cta_tiling.cu) | 1.40x | 1990.355 | 562.366 | 3.539x | 达到预测 | ✓ | 5 |
| [thread-tiling](../kernels/parallel/thread_tiling.cu) | 1.10x | 562.490 | 306.926 | 1.833x | 达到预测 | ✓ | 5 |
| [warp-mma-tiling](../kernels/parallel/warp_mma_tiling.cu) | 1.30x | 68.805 | 41.846 | 1.644x | 达到预测 | ✓ | 5 |
| [warp-swizzle](../kernels/parallel/warp_swizzle.cu) | 1.03x | 60.212 | 57.380 | 1.049x | 达到预测 | ✓ | 6 |
| [warp-reduction](../kernels/parallel/warp_reduction.cu) | 1.20x | 61.710 | 24.890 | 2.479x | 达到预测 | ✓ | 6 |
| [hierarchical-reduction](../kernels/parallel/hierarchical_reduction.cu) | 4.00x | 100.401 | 20.175 | 4.977x | 达到预测 | ✓ | 5 |
| [subwarp-mapping](../kernels/parallel/subwarp_mapping.cu) | 1.40x | 41.405 | 11.766 | 3.519x | 达到预测 | ✓ | 5 |
| [work-partition](../kernels/parallel/work_partition.cu) | 1.40x | 30.167 | 12.155 | 2.482x | 达到预测 | ✓ | 5 |
| [fine-grained-tiling](../kernels/parallel/fine_grained_tiling.cu) | 1.05x | 2286.842 | 1946.363 | 1.175x | 达到预测 | ✓ | 5 |
| [online-reduction](../kernels/parallel/online_reduction.cu) | 1.05x | 80.428 | 61.918 | 1.299x | 达到预测 | ✓ | 6 |
| [kernel-fusion](../kernels/parallel/kernel_fusion.cu) | 1.30x | 164.910 | 86.587 | 1.905x | 达到预测 | ✓ | 5 |
| [atomic-contention](../kernels/parallel/atomic_contention.cu) | 2.00x | 2848.476 | 42.078 | 67.695x | 达到预测 | ✓ | 5 |
| [software-prefetch](../kernels/pipeline/software_prefetch.cu) | 1.10x | 9.766 | 8.154 | 1.198x | 达到预测 | ✓ | 5 |
| [smem-double-buffer](../kernels/pipeline/smem_double_buffer.cu) | 1.05x | 10.645 | 10.010 | 1.064x | 达到预测 | ✓ | 5 |
| [register-double-buffer](../kernels/pipeline/register_double_buffer.cu) | 1.05x | 10.939 | 10.171 | 1.076x | 达到预测 | ✓ | 6 |
| [async-copy](../kernels/pipeline/async_copy.cu) | 1.05x | 49.907 | 34.010 | 1.467x | 达到预测 | ✓ | 6 |
| [multistage-pipeline](../kernels/pipeline/multistage_pipeline.cu) | 1.05x | 8.314 | 7.569 | 1.098x | 达到预测 | ✓ | 5 |
| [async-granularity](../kernels/pipeline/async_granularity.cu) | 1.10x | 9.760 | 6.645 | 1.469x | 达到预测 | ✓ | 5 |
| [warp-specialization](../kernels/pipeline/warp_specialization.cu) | 1.10x | 48.169 | 38.078 | 1.265x | 达到预测 | ✓ | 6 |
| [selective-synchronization](../kernels/pipeline/selective_synchronization.cu) | 1.20x | 10.205 | 6.079 | 1.679x | 达到预测 | ✓ | 5 |
| [register-budget](../kernels/pipeline/register_budget.cu) | 1.05x | 34.148 | 29.539 | 1.156x | 达到预测 | ✓ | 8 |
| [persistent-scheduling](../kernels/pipeline/persistent_scheduling.cu) | 1.20x | 189.933 | 55.084 | 3.448x | 达到预测 | ✓ | 7 |
| [tensor-core-dispatch](../kernels/architecture/tensor_core_dispatch.cu) | 2.00x | 562.690 | 42.096 | 13.367x | 达到预测 | ✓ | 6 |
| [matrix-fragment-load](../kernels/architecture/matrix_fragment_load.cu) | 1.15x | 13.270 | 9.840 | 1.349x | 达到预测 | ✓ | 8 |
| [tma-load](../kernels/architecture/tma_load.cu) | 1.05x | 41.281 | 35.839 | 1.152x | 达到预测 | ✓ | 6 |
| [tma-store](../kernels/architecture/tma_store.cu) | 1.05x | 41.435 | 39.155 | 1.058x | 达到预测 | ✓ | 6 |
| [wgmma-operand-placement](../kernels/architecture/wgmma_operand_placement.cu) | 1.05x | 3.298 | 3.081 | 1.071x | 达到预测 | ✓ | 5 |
| [wgmma-async-overlap](../kernels/architecture/wgmma_async_overlap.cu) | 1.15x | 17.009 | 12.749 | 1.334x | 达到预测 | ✓ | 8 |
| [block-scaled-mma](../kernels/architecture/block_scaled_mma.cu) | 1.50x | - | - | - | 等待匹配 GPU | - | 5 |
| [packed-load-store](../kernels/pack/packed_load_store.cu) | 1.20x | 22.931 | 4.368 | 5.250x | 达到预测 | ✓ | 5 |
| [packed-add](../kernels/pack/packed_add.cu) | 1.20x | 6.326 | 4.433 | 1.427x | 达到预测 | ✓ | 7 |
| [packed-sub](../kernels/pack/packed_sub.cu) | 1.20x | 6.251 | 4.325 | 1.445x | 达到预测 | ✓ | 6 |
| [packed-mul](../kernels/pack/packed_mul.cu) | 1.20x | 6.228 | 4.319 | 1.442x | 达到预测 | ✓ | 6 |
| [packed-fma](../kernels/pack/packed_fma.cu) | 1.20x | 6.976 | 4.369 | 1.597x | 达到预测 | ✓ | 6 |
| [packed-neg](../kernels/pack/packed_neg.cu) | 1.10x | 3.127 | 2.541 | 1.231x | 达到预测 | ✓ | 6 |
| [packed-abs](../kernels/pack/packed_abs.cu) | 1.10x | 3.033 | 2.429 | 1.249x | 达到预测 | ✓ | 6 |
| [packed-min](../kernels/pack/packed_min.cu) | 1.20x | 3.197 | 2.621 | 1.220x | 达到预测 | ✓ | 6 |
| [packed-max](../kernels/pack/packed_max.cu) | 1.20x | 3.196 | 2.619 | 1.220x | 达到预测 | ✓ | 6 |
| [packed-tanh](../kernels/pack/packed_tanh.cu) | 1.10x | 3.024 | 2.443 | 1.238x | 达到预测 | ✓ | 7 |
| [packed-exp2](../kernels/pack/packed_exp2.cu) | 1.10x | 3.042 | 2.454 | 1.239x | 达到预测 | ✓ | 8 |
| [packed-comparison](../kernels/pack/packed_comparison.cu) | 1.10x | 12.550 | 7.370 | 1.703x | 达到预测 | ✓ | 5 |
| [packed-fp-convert](../kernels/pack/packed_fp_convert.cu) | 1.10x | 11.939 | 7.117 | 1.678x | 达到预测 | ✓ | 5 |
| [packed-int-convert](../kernels/pack/packed_int_convert.cu) | 1.10x | 12.002 | 7.189 | 1.669x | 达到预测 | ✓ | 5 |
| [packed-int16-native](../kernels/pack/packed_int16_native.cu) | 1.10x | 12.333 | 7.205 | 1.712x | 达到预测 | ✓ | 5 |
| [packed-int-simd](../kernels/pack/packed_int_simd.cu) | 1.10x | 12.027 | 4.752 | 2.531x | 达到预测 | ✓ | 5 |
| [packed-int-dot](../kernels/pack/packed_int_dot.cu) | 1.20x | 5.826 | 4.539 | 1.284x | 达到预测 | ✓ | 5 |
| [packed-data-movement](../kernels/pack/packed_data_movement.cu) | 1.20x | 7.010 | 3.238 | 2.165x | 达到预测 | ✓ | 5 |
| [packed-atomic](../kernels/pack/packed_atomic.cu) | 1.10x | 17.450 | 8.883 | 1.964x | 达到预测 | ✓ | 5 |
| [packed-math-api](../kernels/pack/packed_math_api.cu) | 1.05x | 7.010 | 4.569 | 1.534x | 达到预测 | ✓ | 5 |
| [packed-fp32-arithmetic](../kernels/pack/packed_fp32_arithmetic.cu) | 1.20x | - | - | - | 等待匹配 GPU | - | 4 |
| [packed-low-fp-extension](../kernels/pack/packed_low_fp_extension.cu) | 1.20x | - | - | - | 等待匹配 GPU | - | 4 |
| [packed-add-bf16](../kernels/pack/packed_add_bf16.cu) | 1.20x | 6.212 | 4.273 | 1.454x | 达到预测 | ✓ | 6 |
| [packed-sub-bf16](../kernels/pack/packed_sub_bf16.cu) | 1.20x | 6.398 | 4.431 | 1.444x | 达到预测 | ✓ | 6 |
| [packed-mul-bf16](../kernels/pack/packed_mul_bf16.cu) | 1.20x | 6.374 | 4.444 | 1.434x | 达到预测 | ✓ | 6 |
| [packed-fma-bf16](../kernels/pack/packed_fma_bf16.cu) | 1.20x | 6.979 | 4.411 | 1.582x | 达到预测 | ✓ | 6 |
| [packed-neg-bf16](../kernels/pack/packed_neg_bf16.cu) | 1.10x | 3.020 | 2.439 | 1.238x | 达到预测 | ✓ | 6 |
| [packed-abs-bf16](../kernels/pack/packed_abs_bf16.cu) | 1.10x | 3.145 | 2.553 | 1.232x | 达到预测 | ✓ | 6 |
| [packed-min-bf16](../kernels/pack/packed_min_bf16.cu) | 1.20x | 3.090 | 2.473 | 1.250x | 达到预测 | ✓ | 6 |
| [packed-max-bf16](../kernels/pack/packed_max_bf16.cu) | 1.20x | 3.170 | 2.585 | 1.227x | 达到预测 | ✓ | 6 |
| [packed-tanh-bf16](../kernels/pack/packed_tanh_bf16.cu) | 1.10x | 3.134 | 2.531 | 1.238x | 达到预测 | ✓ | 7 |
| [packed-exp2-bf16](../kernels/pack/packed_exp2_bf16.cu) | 1.10x | 3.001 | 2.412 | 1.244x | 达到预测 | ✓ | 7 |
| [packed-comparison-bf16](../kernels/pack/packed_comparison_bf16.cu) | 1.10x | 12.513 | 7.354 | 1.702x | 达到预测 | ✓ | 5 |
| [packed-fp-convert-bf16](../kernels/pack/packed_fp_convert_bf16.cu) | 1.10x | 11.828 | 7.061 | 1.675x | 达到预测 | ✓ | 5 |
| [packed-int16-add-u16](../kernels/pack/packed_int16_add_u16.cu) | 1.10x | 12.427 | 7.354 | 1.690x | 达到预测 | ✓ | 5 |
| [packed-int16-min-s16](../kernels/pack/packed_int16_min_s16.cu) | 1.10x | 12.289 | 7.243 | 1.697x | 达到预测 | ✓ | 5 |
| [packed-int16-min-u16](../kernels/pack/packed_int16_min_u16.cu) | 1.10x | 12.301 | 7.203 | 1.708x | 达到预测 | ✓ | 5 |
| [packed-int16-max-s16](../kernels/pack/packed_int16_max_s16.cu) | 1.10x | 12.293 | 7.218 | 1.703x | 达到预测 | ✓ | 5 |
| [packed-int16-max-u16](../kernels/pack/packed_int16_max_u16.cu) | 1.10x | 12.416 | 7.366 | 1.685x | 达到预测 | ✓ | 5 |
| [packed-int-simd-add-x2](../kernels/pack/packed_int_simd_add_x2.cu) | 1.10x | 12.414 | 7.310 | 1.698x | 达到预测 | ✓ | 5 |
| [packed-int-simd-sub-x2](../kernels/pack/packed_int_simd_sub_x2.cu) | 1.10x | 12.439 | 7.350 | 1.692x | 达到预测 | ✓ | 5 |
| [packed-int-simd-sub-x4](../kernels/pack/packed_int_simd_sub_x4.cu) | 1.10x | 11.904 | 4.624 | 2.574x | 达到预测 | ✓ | 6 |
| [packed-int-simd-average-x2](../kernels/pack/packed_int_simd_average_x2.cu) | 1.10x | 12.447 | 7.387 | 1.685x | 达到预测 | ✓ | 5 |
| [packed-int-simd-average-x4](../kernels/pack/packed_int_simd_average_x4.cu) | 1.10x | 11.972 | 4.638 | 2.581x | 达到预测 | ✓ | 5 |
| [packed-int-simd-absdiff-x2](../kernels/pack/packed_int_simd_absdiff_x2.cu) | 1.10x | 12.615 | 7.634 | 1.653x | 达到预测 | ✓ | 5 |
| [packed-int-simd-absdiff-x4](../kernels/pack/packed_int_simd_absdiff_x4.cu) | 1.10x | 12.233 | 4.707 | 2.599x | 达到预测 | ✓ | 5 |
| [packed-int-simd-min-x2](../kernels/pack/packed_int_simd_min_x2.cu) | 1.10x | 12.345 | 7.210 | 1.712x | 达到预测 | ✓ | 5 |
| [packed-int-simd-min-x4](../kernels/pack/packed_int_simd_min_x4.cu) | 1.10x | 11.872 | 4.654 | 2.551x | 达到预测 | ✓ | 6 |
| [packed-int-simd-max-x2](../kernels/pack/packed_int_simd_max_x2.cu) | 1.10x | 12.288 | 7.235 | 1.698x | 达到预测 | ✓ | 6 |
| [packed-int-simd-max-x4](../kernels/pack/packed_int_simd_max_x4.cu) | 1.10x | 11.941 | 4.780 | 2.498x | 达到预测 | ✓ | 5 |
| [packed-int-simd-compare-x2](../kernels/pack/packed_int_simd_compare_x2.cu) | 1.10x | 12.416 | 7.422 | 1.673x | 达到预测 | ✓ | 6 |
| [packed-int-simd-compare-x4](../kernels/pack/packed_int_simd_compare_x4.cu) | 1.10x | 11.946 | 4.598 | 2.598x | 达到预测 | ✓ | 5 |
| [packed-fp32-sub](../kernels/pack/packed_fp32_sub.cu) | 1.20x | - | - | - | 等待匹配 GPU | - | 4 |
| [packed-fp32-mul](../kernels/pack/packed_fp32_mul.cu) | 1.20x | - | - | - | 等待匹配 GPU | - | 4 |
| [packed-fp32-fma](../kernels/pack/packed_fp32_fma.cu) | 1.20x | - | - | - | 等待匹配 GPU | - | 4 |
| [packed-fp8-encode-e4m3](../kernels/pack/packed_fp8_encode_e4m3.cu) | 1.10x | 11.953 | 7.101 | 1.683x | 达到预测 | ✓ | 4 |
| [packed-fp8-decode-e4m3](../kernels/pack/packed_fp8_decode_e4m3.cu) | 1.10x | 11.744 | 6.917 | 1.698x | 达到预测 | ✓ | 4 |
| [packed-fp8-encode-e5m2](../kernels/pack/packed_fp8_encode_e5m2.cu) | 1.10x | 11.938 | 7.036 | 1.697x | 达到预测 | ✓ | 4 |
| [packed-fp8-decode-e5m2](../kernels/pack/packed_fp8_decode_e5m2.cu) | 1.10x | 11.871 | 7.004 | 1.695x | 达到预测 | ✓ | 4 |
| [packed-int-convert-u16](../kernels/pack/packed_int_convert_u16.cu) | 1.10x | 11.924 | 7.242 | 1.647x | 达到预测 | ✓ | 5 |
| [packed-int-convert-s8](../kernels/pack/packed_int_convert_s8.cu) | 1.10x | 11.993 | 6.430 | 1.865x | 达到预测 | ✓ | 5 |
| [packed-int-convert-u8](../kernels/pack/packed_int_convert_u8.cu) | 1.10x | 11.794 | 6.307 | 1.870x | 达到预测 | ✓ | 5 |
| [packed-int-convert-s4](../kernels/pack/packed_int_convert_s4.cu) | 1.10x | 15.882 | 9.428 | 1.684x | 达到预测 | ✓ | 5 |
| [packed-int-convert-u4](../kernels/pack/packed_int_convert_u4.cu) | 1.10x | 15.878 | 9.465 | 1.678x | 达到预测 | ✓ | 5 |
| [packed-int-convert-s2](../kernels/pack/packed_int_convert_s2.cu) | 1.10x | 17.827 | 5.957 | 2.992x | 达到预测 | ✓ | 6 |
| [packed-int-convert-u2](../kernels/pack/packed_int_convert_u2.cu) | 1.10x | 17.695 | 5.938 | 2.980x | 达到预测 | ✓ | 6 |
| [packed-dp2a-lo](../kernels/pack/packed_dp2a_lo.cu) | 1.10x | 5.970 | 4.506 | 1.325x | 达到预测 | ✓ | 4 |
| [packed-dp2a-hi](../kernels/pack/packed_dp2a_hi.cu) | 1.10x | 5.846 | 4.373 | 1.337x | 达到预测 | ✓ | 4 |
| [packed-math-sqrt-bf16](../kernels/pack/packed_math_sqrt_bf16.cu) | 1.05x | 7.242 | 4.777 | 1.516x | 达到预测 | ✓ | 4 |
| [packed-math-rsqrt-f16](../kernels/pack/packed_math_rsqrt_f16.cu) | 1.05x | 7.131 | 4.654 | 1.532x | 达到预测 | ✓ | 4 |
| [packed-math-rsqrt-bf16](../kernels/pack/packed_math_rsqrt_bf16.cu) | 1.05x | 7.271 | 4.750 | 1.531x | 达到预测 | ✓ | 4 |
| [packed-math-rcp-f16](../kernels/pack/packed_math_rcp_f16.cu) | 1.05x | 6.987 | 4.569 | 1.529x | 达到预测 | ✓ | 4 |
| [packed-math-rcp-bf16](../kernels/pack/packed_math_rcp_bf16.cu) | 1.05x | 7.538 | 4.897 | 1.539x | 达到预测 | ✓ | 4 |
| [packed-math-ceil-f16](../kernels/pack/packed_math_ceil_f16.cu) | 1.05x | 7.075 | 4.631 | 1.528x | 达到预测 | ✓ | 4 |
| [packed-math-ceil-bf16](../kernels/pack/packed_math_ceil_bf16.cu) | 1.05x | 6.935 | 4.531 | 1.531x | 达到预测 | ✓ | 4 |
| [packed-math-floor-f16](../kernels/pack/packed_math_floor_f16.cu) | 1.05x | 6.965 | 4.529 | 1.538x | 达到预测 | ✓ | 4 |
| [packed-math-floor-bf16](../kernels/pack/packed_math_floor_bf16.cu) | 1.05x | 7.039 | 4.635 | 1.519x | 达到预测 | ✓ | 4 |
| [packed-math-trunc-f16](../kernels/pack/packed_math_trunc_f16.cu) | 1.05x | 7.111 | 4.662 | 1.525x | 达到预测 | ✓ | 4 |
| [packed-math-trunc-bf16](../kernels/pack/packed_math_trunc_bf16.cu) | 1.05x | 7.028 | 4.611 | 1.524x | 达到预测 | ✓ | 4 |
| [packed-math-rint-f16](../kernels/pack/packed_math_rint_f16.cu) | 1.05x | 6.926 | 4.530 | 1.529x | 达到预测 | ✓ | 4 |
| [packed-math-rint-bf16](../kernels/pack/packed_math_rint_bf16.cu) | 1.05x | 6.886 | 4.498 | 1.531x | 达到预测 | ✓ | 4 |
| [packed-math-exp-f16](../kernels/pack/packed_math_exp_f16.cu) | 1.05x | 7.220 | 4.825 | 1.497x | 达到预测 | ✓ | 4 |
| [packed-math-exp-bf16](../kernels/pack/packed_math_exp_bf16.cu) | 1.05x | 7.297 | 4.845 | 1.506x | 达到预测 | ✓ | 4 |
| [packed-math-exp2-f16](../kernels/pack/packed_math_exp2_f16.cu) | 1.05x | 7.008 | 4.587 | 1.528x | 达到预测 | ✓ | 4 |
| [packed-math-exp2-bf16](../kernels/pack/packed_math_exp2_bf16.cu) | 1.05x | 7.127 | 4.660 | 1.529x | 达到预测 | ✓ | 4 |
| [packed-math-exp10-f16](../kernels/pack/packed_math_exp10_f16.cu) | 1.05x | 7.371 | 4.971 | 1.483x | 达到预测 | ✓ | 4 |
| [packed-math-exp10-bf16](../kernels/pack/packed_math_exp10_bf16.cu) | 1.05x | 7.297 | 4.766 | 1.531x | 达到预测 | ✓ | 4 |
| [packed-math-log-f16](../kernels/pack/packed_math_log_f16.cu) | 1.05x | 7.232 | 4.739 | 1.526x | 达到预测 | ✓ | 4 |
| [packed-math-log-bf16](../kernels/pack/packed_math_log_bf16.cu) | 1.05x | 7.327 | 4.789 | 1.530x | 达到预测 | ✓ | 4 |
| [packed-math-log2-f16](../kernels/pack/packed_math_log2_f16.cu) | 1.05x | 7.142 | 4.643 | 1.538x | 达到预测 | ✓ | 4 |
| [packed-math-log2-bf16](../kernels/pack/packed_math_log2_bf16.cu) | 1.05x | 7.153 | 4.651 | 1.538x | 达到预测 | ✓ | 4 |
| [packed-math-log10-f16](../kernels/pack/packed_math_log10_f16.cu) | 1.05x | 7.238 | 4.735 | 1.529x | 达到预测 | ✓ | 4 |
| [packed-math-log10-bf16](../kernels/pack/packed_math_log10_bf16.cu) | 1.05x | 7.344 | 4.859 | 1.512x | 达到预测 | ✓ | 4 |
| [packed-math-sin-f16](../kernels/pack/packed_math_sin_f16.cu) | 1.05x | 8.314 | 6.077 | 1.368x | 达到预测 | ✓ | 4 |
| [packed-math-sin-bf16](../kernels/pack/packed_math_sin_bf16.cu) | 1.05x | 8.261 | 6.617 | 1.249x | 达到预测 | ✓ | 4 |
| [packed-math-cos-f16](../kernels/pack/packed_math_cos_f16.cu) | 1.05x | 7.814 | 5.871 | 1.331x | 达到预测 | ✓ | 4 |
| [packed-math-cos-bf16](../kernels/pack/packed_math_cos_bf16.cu) | 1.05x | 8.449 | 6.811 | 1.241x | 达到预测 | ✓ | 4 |
| [packed-math-div-f16](../kernels/pack/packed_math_div_f16.cu) | 1.05x | 7.202 | 4.815 | 1.496x | 达到预测 | ✓ | 4 |
| [packed-math-div-bf16](../kernels/pack/packed_math_div_bf16.cu) | 1.05x | 7.222 | 4.814 | 1.500x | 达到预测 | ✓ | 4 |
| [packed-add-sat-f16](../kernels/pack/packed_add_sat_f16.cu) | 1.10x | 7.280 | 4.713 | 1.545x | 达到预测 | ✓ | 4 |
| [packed-sub-sat-f16](../kernels/pack/packed_sub_sat_f16.cu) | 1.10x | 7.252 | 4.686 | 1.548x | 达到预测 | ✓ | 4 |
| [packed-mul-sat-f16](../kernels/pack/packed_mul_sat_f16.cu) | 1.10x | 7.287 | 4.687 | 1.555x | 达到预测 | ✓ | 4 |
| [packed-fma-sat-f16](../kernels/pack/packed_fma_sat_f16.cu) | 1.10x | 7.854 | 4.876 | 1.611x | 达到预测 | ✓ | 4 |
| [packed-fma-relu-f16](../kernels/pack/packed_fma_relu_f16.cu) | 1.10x | 7.861 | 4.887 | 1.608x | 达到预测 | ✓ | 4 |
| [packed-fma-relu-bf16](../kernels/pack/packed_fma_relu_bf16.cu) | 1.10x | 8.019 | 4.986 | 1.608x | 达到预测 | ✓ | 4 |
| [packed-min-nan-f16](../kernels/pack/packed_min_nan_f16.cu) | 1.10x | 7.087 | 4.539 | 1.561x | 达到预测 | ✓ | 6 |
| [packed-min-nan-bf16](../kernels/pack/packed_min_nan_bf16.cu) | 1.10x | 7.262 | 4.694 | 1.547x | 达到预测 | ✓ | 6 |
| [packed-max-nan-f16](../kernels/pack/packed_max_nan_f16.cu) | 1.10x | 7.137 | 4.591 | 1.555x | 达到预测 | ✓ | 6 |
| [packed-max-nan-bf16](../kernels/pack/packed_max_nan_bf16.cu) | 1.10x | 7.234 | 4.713 | 1.535x | 达到预测 | ✓ | 6 |
| [packed-min-xorsign-f16](../kernels/pack/packed_min_xorsign_f16.cu) | 1.10x | 7.141 | 4.583 | 1.558x | 达到预测 | ✓ | 6 |
| [packed-min-xorsign-bf16](../kernels/pack/packed_min_xorsign_bf16.cu) | 1.10x | 7.094 | 4.562 | 1.555x | 达到预测 | ✓ | 6 |
| [packed-max-xorsign-f16](../kernels/pack/packed_max_xorsign_f16.cu) | 1.10x | 7.308 | 4.690 | 1.558x | 达到预测 | ✓ | 6 |
| [packed-max-xorsign-bf16](../kernels/pack/packed_max_xorsign_bf16.cu) | 1.10x | 7.217 | 4.701 | 1.535x | 达到预测 | ✓ | 6 |
| [packed-setp-f16](../kernels/pack/packed_setp_f16.cu) | 1.05x | 12.495 | 7.422 | 1.684x | 达到预测 | ✓ | 4 |
| [packed-fma-oob-f16](../kernels/pack/packed_fma_oob_f16.cu) | 1.05x | 7.996 | 4.996 | 1.600x | 达到预测 | ✓ | 4 |
| [packed-fma-oob-relu-f16](../kernels/pack/packed_fma_oob_relu_f16.cu) | 1.05x | 7.882 | 4.877 | 1.616x | 达到预测 | ✓ | 4 |
| [packed-setp-bf16](../kernels/pack/packed_setp_bf16.cu) | 1.05x | 12.357 | 7.282 | 1.697x | 达到预测 | ✓ | 4 |
| [packed-fma-oob-bf16](../kernels/pack/packed_fma_oob_bf16.cu) | 1.05x | 7.945 | 4.973 | 1.598x | 达到预测 | ✓ | 4 |
| [packed-fma-oob-relu-bf16](../kernels/pack/packed_fma_oob_relu_bf16.cu) | 1.05x | 7.863 | 4.881 | 1.611x | 达到预测 | ✓ | 4 |
| [packed-atomic-bf16](../kernels/pack/packed_atomic_bf16.cu) | 1.05x | 17.179 | 8.615 | 1.994x | 达到预测 | ✓ | 4 |
| [packed-atomic-float2](../kernels/pack/packed_atomic_float2.cu) | 1.05x | 13.750 | 8.818 | 1.559x | 达到预测 | ✓ | 4 |
| [packed-atomic-float4](../kernels/pack/packed_atomic_float4.cu) | 1.05x | 23.635 | 8.979 | 2.632x | 达到预测 | ✓ | 4 |
| [packed-int16-min-relu](../kernels/pack/packed_int16_min_relu.cu) | 1.10x | 12.465 | 7.327 | 1.701x | 达到预测 | ✓ | 3 |
| [packed-int16-max-relu](../kernels/pack/packed_int16_max_relu.cu) | 1.10x | 12.316 | 7.220 | 1.706x | 达到预测 | ✓ | 3 |
| [packed-fp6-encode-e2m3](../kernels/pack/packed_fp6_encode_e2m3.cu) | 1.10x | - | - | - | 等待匹配 GPU | - | 3 |
| [packed-fp6-decode-e2m3](../kernels/pack/packed_fp6_decode_e2m3.cu) | 1.10x | - | - | - | 等待匹配 GPU | - | 3 |
| [packed-fp6-encode-e3m2](../kernels/pack/packed_fp6_encode_e3m2.cu) | 1.10x | - | - | - | 等待匹配 GPU | - | 3 |
| [packed-fp6-decode-e3m2](../kernels/pack/packed_fp6_decode_e3m2.cu) | 1.10x | - | - | - | 等待匹配 GPU | - | 3 |
| [packed-e8m0-encode](../kernels/pack/packed_e8m0_encode.cu) | 1.10x | - | - | - | 等待匹配 GPU | - | 3 |
| [packed-e8m0-decode](../kernels/pack/packed_e8m0_decode.cu) | 1.10x | - | - | - | 等待匹配 GPU | - | 3 |
| [packed-rs-fp4-x4](../kernels/pack/packed_rs_fp4_x4.cu) | 1.05x | - | - | - | 等待匹配 GPU | - | 5 |
| [packed-rs-fp6-e2m3-x4](../kernels/pack/packed_rs_fp6_e2m3_x4.cu) | 1.05x | - | - | - | 等待匹配 GPU | - | 5 |
| [packed-rs-fp6-e3m2-x4](../kernels/pack/packed_rs_fp6_e3m2_x4.cu) | 1.05x | - | - | - | 等待匹配 GPU | - | 5 |
| [packed-rs-fp8-e4m3-x4](../kernels/pack/packed_rs_fp8_e4m3_x4.cu) | 1.05x | - | - | - | 等待匹配 GPU | - | 5 |
| [packed-rs-fp8-e5m2-x4](../kernels/pack/packed_rs_fp8_e5m2_x4.cu) | 1.05x | - | - | - | 等待匹配 GPU | - | 5 |
| [runtime-task-balancing](../kernels/parallel/runtime_task_balancing.cu) | 1.50x | 180.012 | 14.194 | 12.682x | 达到预测 | ✓ | 3 |
| [sparse-tile-elision](../kernels/parallel/sparse_tile_elision.cu) | 2.00x | 27.274 | 12.195 | 2.236x | 达到预测 | ✓ | 3 |
| [indirect-tile-load](../kernels/memory/indirect_tile_load.cu) | 1.30x | 29.523 | 13.863 | 2.130x | 达到预测 | ✓ | 3 |
| [contiguous-range-reservation](../kernels/parallel/contiguous_range_reservation.cu) | 1.30x | 623.606 | 13.063 | 47.737x | 达到预测 | ✓ | 3 |
| [last-cta-finalization](../kernels/parallel/last_cta_finalization.cu) | 1.10x | 5.158 | 4.545 | 1.135x | 达到预测 | ✓ | 3 |
| [runtime-grid-trimming](../kernels/pipeline/runtime_grid_trimming.cu) | 1.50x | 4.276 | 2.228 | 1.919x | 达到预测 | ✓ | 3 |
| [programmatic-dependent-launch](../kernels/pipeline/programmatic_dependent_launch.cu) | 1.25x | 117.546 | 60.734 | 1.935x | 达到预测 | ✓ | 3 |
| [parallel-prefix-lookup](../kernels/parallel/parallel_prefix_lookup.cu) | 1.05x | 16.699 | 11.847 | 1.409x | 达到预测 | ✓ | 3 |
| [cluster-distributed-reduction](../kernels/architecture/cluster_distributed_reduction.cu) | 1.10x | 4.124 | 3.212 | 1.284x | 达到预测 | ✓ | 4 |
| [compensated-bf16-gemm](../kernels/architecture/compensated_bf16_gemm.cu) | 1.50x | 80.962 | 48.337 | 1.675x | 达到预测 | ✓ | 4 |
| [device-tma-descriptor](../kernels/architecture/device_tma_descriptor.cu) | 2.00x | 42.595 | 5.763 | 7.391x | 达到预测 | ✓ | 4 |
| [sample-verified-topk](../kernels/parallel/sample_verified_topk.cu) | 1.10x | 32.875 | 25.742 | 1.277x | 达到预测 | ✓ | 4 |
| [hierarchical-topk-merge](../kernels/parallel/hierarchical_topk_merge.cu) | 1.20x | 18.678 | 15.428 | 1.211x | 达到预测 | ✓ | 3 |
| [radix-histogram-select](../kernels/parallel/radix_histogram_select.cu) | 1.05x | 33.247 | 28.611 | 1.162x | 达到预测 | ✓ | 4 |
| [gumbel-max-sampling](../kernels/instruction/gumbel_max_sampling.cu) | 1.20x | 12.883 | 5.147 | 2.503x | 达到预测 | ✓ | 4 |
| [vectorized-philox-rng](../kernels/instruction/vectorized_philox_rng.cu) | 1.08x | 15.586 | 8.966 | 1.738x | 达到预测 | ✓ | 5 |
| [packed-fp4-software-decode](../kernels/pack/packed_fp4_software_decode.cu) | 1.20x | 13.988 | 5.273 | 2.653x | 达到预测 | ✓ | 3 |
| [grid-constant-parameters](../kernels/architecture/grid_constant_parameters.cu) | 1.15x | 233.775 | 9.633 | 24.268x | 达到预测 | ✓ | 3 |
| [parallel-prefix-scan](../kernels/parallel/parallel_prefix_scan.cu) | 1.30x | 113.494 | 3.781 | 30.014x | 达到预测 | ✓ | 3 |
| [warp-integer-reduction](../kernels/parallel/warp_integer_reduction.cu) | 1.20x | 23.514 | 10.308 | 2.281x | 达到预测 | ✓ | 3 |
| [warp-ballot-rank](../kernels/parallel/warp_ballot_rank.cu) | 1.05x | 4.533 | 2.624 | 1.728x | 达到预测 | ✓ | 4 |
| [scale-hoisting](../kernels/instruction/scale_hoisting.cu) | 1.05x | 9.323 | 8.361 | 1.115x | 达到预测 | ✓ | 4 |
| [nvlink-multimem-reduce](../kernels/architecture/nvlink_multimem_reduce.cu) | 1.10x | 1248.873 | 883.028 | 1.414x | 达到预测 | ✓ | 9 |
| [nvlink-two-shot-allreduce](../kernels/architecture/nvlink_two_shot_allreduce.cu) | 1.20x | 621.302 | 509.296 | 1.220x | 达到预测 | ✓ | 6 |
| [lamport-data-readiness](../kernels/architecture/lamport_data_readiness.cu) | 1.10x | 30.570 | 26.243 | 1.165x | 达到预测 | ✓ | 9 |
| [peer-indexed-load](../kernels/memory/peer_indexed_load.cu) | 1.05x | 58.125 | 48.016 | 1.211x | 达到预测 | ✓ | 6 |
| [tma-reduce-add](../kernels/architecture/tma_reduce_add.cu) | 1.30x | 35.077 | 24.555 | 1.429x | 达到预测 | ✓ | 4 |
| [matrix-fragment-store](../kernels/architecture/matrix_fragment_store.cu) | 1.15x | 7.739 | 6.245 | 1.239x | 达到预测 | ✓ | 3 |
| [symmetric-tile-pruning](../kernels/parallel/symmetric_tile_pruning.cu) | 1.25x | 68.021 | 35.510 | 1.916x | 达到预测 | ✓ | 3 |
| [wave-aware-tiling](../kernels/parallel/wave_aware_tiling.cu) | 1.15x | 226.094 | 176.357 | 1.282x | 达到预测 | ✓ | 3 |
| [full-rate-relu](../kernels/instruction/full_rate_relu.cu) | 1.05x | 84.167 | 72.875 | 1.155x | 达到预测 | ✓ | 4 |
| [power-of-two-scale-selection](../kernels/instruction/power_of_two_scale_selection.cu) | 1.12x | 5.819 | 3.809 | 1.528x | 达到预测 | ✓ | 3 |
| [tma-cluster-multicast](../kernels/architecture/tma_cluster_multicast.cu) | 1.10x | 35.713 | 36.426 | 0.980x | 待分析 | ✓ | 6 |
| [tma-store-overlap](../kernels/pipeline/tma_store_overlap.cu) | 1.10x | 19.401 | 14.732 | 1.317x | 达到预测 | ✓ | 3 |
| [tma-descriptor-prefetch](../kernels/architecture/tma_descriptor_prefetch.cu) | 1.05x | 87.426 | 75.872 | 1.152x | 达到预测 | ✓ | 3 |
| [warp-window-group-lookup](../kernels/parallel/warp_window_group_lookup.cu) | 1.30x | 58.223 | 13.086 | 4.449x | 达到预测 | ✓ | 3 |
| [warp-metadata-cache](../kernels/memory/warp_metadata_cache.cu) | 1.10x | 68.502 | 49.917 | 1.372x | 达到预测 | ✓ | 4 |
| [persistent-query-reuse](../kernels/pipeline/persistent_query_reuse.cu) | 1.05x | 88.967 | 30.399 | 2.927x | 达到预测 | ✓ | 4 |
| [packed-fp4-transpose](../kernels/pack/packed_fp4_transpose.cu) | 1.30x | 40.215 | 14.203 | 2.832x | 达到预测 | ✓ | 3 |
| [compact-grouped-layout](../kernels/memory/compact_grouped_layout.cu) | 1.50x | 68.012 | 4.602 | 14.780x | 达到预测 | ✓ | 4 |
| [global-activation-ring](../kernels/pipeline/global_activation_ring.cu) | 1.15x | 1025.199 | 803.778 | 1.275x | 达到预测 | ✓ | 3 |
| [resident-grid-barrier](../kernels/parallel/resident_grid_barrier.cu) | 1.30x | 34.161 | 21.217 | 1.610x | 达到预测 | ✓ | 3 |
| [reduction-locality-layout](../kernels/parallel/reduction_locality_layout.cu) | 1.05x | 5.727 | 5.447 | 1.051x | 达到预测 | ✓ | 3 |
| [warp-uniform-registers](../kernels/instruction/warp_uniform_registers.cu) | 1.05x | 28.803 | 20.855 | 1.381x | 达到预测 | ✓ | 4 |
| [relaxed-cluster-barrier](../kernels/architecture/relaxed_cluster_barrier.cu) | 1.05x | 30.426 | 5.135 | 5.925x | 达到预测 | ✓ | 3 |
| [tf32-tensor-core-dispatch](../kernels/architecture/tf32_tensor_core_dispatch.cu) | 1.30x | 85.244 | 28.627 | 2.978x | 达到预测 | ✓ | 3 |
| [ragged-output-compaction](../kernels/memory/ragged_output_compaction.cu) | 1.20x | 7.653 | 4.228 | 1.810x | 达到预测 | ✓ | 3 |
| [peer-compute-overlap](../kernels/pipeline/peer_compute_overlap.cu) | 1.15x | 186.782 | 94.815 | 1.970x | 达到预测 | ✓ | 5 |
| [async-copy-zero-fill](../kernels/pipeline/async_copy_zero_fill.cu) | 1.15x | 20.550 | 11.024 | 1.864x | 达到预测 | ✓ | 4 |
| [ring-phase-tracking](../kernels/pipeline/ring_phase_tracking.cu) | 1.10x | 21.075 | 15.453 | 1.364x | 达到预测 | ✓ | 4 |
| [warp-counted-mbarrier](../kernels/architecture/warp_counted_mbarrier.cu) | 1.10x | 42.961 | 7.436 | 5.778x | 达到预测 | ✓ | 4 |
| [runtime-fragment-specialization](../kernels/instruction/runtime_fragment_specialization.cu) | 1.10x | 74.396 | 64.202 | 1.159x | 达到预测 | ✓ | 3 |
| [symmetric-clamp-f32](../kernels/instruction/symmetric_clamp_f32.cu) | 1.05x | 33.326 | 16.406 | 2.031x | 达到预测 | ✓ | 3 |
| [packed-clamp-count](../kernels/instruction/packed_clamp_count.cu) | 1.10x | 5.212 | 4.551 | 1.145x | 达到预测 | ✓ | 3 |
| [bf16-domain-quantization](../kernels/pack/bf16_domain_quantization.cu) | 1.10x | 6.801 | 4.940 | 1.377x | 达到预测 | ✓ | 6 |
| [async-cluster-store](../kernels/architecture/async_cluster_store.cu) | 1.10x | 26.321 | 17.977 | 1.464x | 达到预测 | ✓ | 3 |
| [wgmma-scaled-accumulator-pipeline](../kernels/architecture/wgmma_scaled_accumulator_pipeline.cu) | 1.15x | 15.569 | 16.007 | 0.973x | 待分析 | ✓ | 6 |
| [parallel-merge-path](../kernels/parallel/parallel_merge_path.cu) | 1.50x | 93.006 | 25.979 | 3.580x | 达到预测 | ✓ | 3 |
| [paired-query-kv-union](../kernels/parallel/paired_query_kv_union.cu) | 1.15x | 93.996 | 80.990 | 1.161x | 达到预测 | ✓ | 4 |
| [contiguous-kv-fastpath](../kernels/pipeline/contiguous_kv_fastpath.cu) | 1.10x | 36.942 | 32.487 | 1.137x | 达到预测 | ✓ | 4 |
| [grid-tag-counter-reset](../kernels/pipeline/grid_tag_counter_reset.cu) | 1.10x | 6.170 | 5.115 | 1.206x | 达到预测 | ✓ | 3 |
| [warp-fp32-native-max](../kernels/architecture/warp_fp32_native_max.cu) | 1.15x | - | - | - | 等待匹配 GPU | - | 3 |
| [bf16-direct-fp32-accumulate](../kernels/instruction/bf16_direct_fp32_accumulate.cu) | 1.10x | - | - | - | 等待匹配 GPU | - | 3 |
| [shared-bulk-zero](../kernels/architecture/shared_bulk_zero.cu) | 1.15x | - | - | - | 等待匹配 GPU | - | 4 |
| [tma-gather4](../kernels/architecture/tma_gather4.cu) | 1.10x | - | - | - | 等待匹配 GPU | - | 3 |
| [tmem-wide-load](../kernels/architecture/tmem_wide_load.cu) | 1.15x | - | - | - | 等待匹配 GPU | - | 3 |
| [l2-streaming-eviction-hint](../kernels/memory/l2_streaming_eviction_hint.cu) | 1.10x | 127.665 | 108.297 | 1.179x | 达到预测 | ✓ | 3 |
| [tcgen05-two-cta-umma](../kernels/architecture/tcgen05_two_cta_umma.cu) | 1.10x | - | - | - | 等待匹配 GPU | - | 4 |
| [wgmma-swap-ab-skinny](../kernels/architecture/wgmma_swap_ab_skinny.cu) | 1.50x | 22.732 | 5.770 | 3.940x | 达到预测 | ✓ | 3 |
| [cached-readiness-mask](../kernels/pipeline/cached_readiness_mask.cu) | 1.10x | 469.807 | 110.544 | 4.250x | 达到预测 | ✓ | 5 |
| [nvlink-alternating-barrier](../kernels/architecture/nvlink_alternating_barrier.cu) | 1.30x | 313.257 | 57.600 | 5.438x | 达到预测 | ✓ | 7 |
| [atomic-counter-isolation](../kernels/memory/atomic_counter_isolation.cu) | 1.10x | 94.637 | 14.499 | 6.527x | 达到预测 | ✓ | 5 |
| [aligned-input-copy-elision](../kernels/memory/aligned_input_copy_elision.cu) | 1.20x | 35.679 | 13.012 | 2.742x | 达到预测 | ✓ | 3 |
| [quartet-hash-reduction](../kernels/instruction/quartet_hash_reduction.cu) | 1.10x | 29.843 | 28.007 | 1.066x | 待分析 | ✓ | 5 |
| [packed-rs-bf16-x2](../kernels/pack/packed_rs_bf16_x2.cu) | 1.10x | - | - | - | 等待匹配 GPU | - | 3 |
