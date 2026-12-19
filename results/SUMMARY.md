# H20 实验结果

正确性通过并实测 211 个实验，其中 209 个达到预测。
耗时来自 CUDA Event 的独立 A/B 测量，NCU 指标来自单独的 profiling run。
指标、SASS 指令与全部迭代保存在 [结构化结果](experiments.json)，[交互报告](report.html) 可查看细节。

| 实验 | 预测 | Baseline (μs) | Optimized (μs) | 加速 | 状态 | NCU | 次数 |
|---|---:|---:|---:|---:|---|---|---:|
| [coalesced-access](../demos/memory/coalesced_access.cu) | 1.30x | 162.246 | 58.719 | 2.763x | 达到预测 | ✓ | 5 |
| [vectorized-load-store](../demos/memory/vectorized_load_store.cu) | 1.15x | 7.518 | 3.248 | 2.315x | 达到预测 | ✓ | 5 |
| [shared-memory-staging](../demos/memory/shared_memory_staging.cu) | 1.40x | 262.699 | 45.934 | 5.719x | 达到预测 | ✓ | 5 |
| [smem-padding](../demos/memory/smem_padding.cu) | 1.15x | 139.610 | 45.817 | 3.047x | 达到预测 | ✓ | 5 |
| [smem-swizzle](../demos/memory/smem_swizzle.cu) | 1.15x | 139.490 | 45.786 | 3.047x | 达到预测 | ✓ | 6 |
| [layout-transform](../demos/memory/layout_transform.cu) | 1.40x | 73.575 | 47.778 | 1.540x | 达到预测 | ✓ | 5 |
| [block-swizzle](../demos/memory/block_swizzle.cu) | 1.05x | 991.810 | 714.532 | 1.388x | 达到预测 | ✓ | 5 |
| [cache-policy](../demos/memory/cache_policy.cu) | 1.10x | 42.640 | 6.836 | 6.237x | 达到预测 | ✓ | 6 |
| [smem-storage-reuse](../demos/memory/smem_storage_reuse.cu) | 1.10x | 34.910 | 21.620 | 1.615x | 达到预测 | ✓ | 5 |
| [collective-store](../demos/memory/collective_store.cu) | 1.05x | 5.219 | 4.704 | 1.110x | 达到预测 | ✓ | 5 |
| [vector-tail-predication](../demos/memory/vector_tail_predication.cu) | 1.10x | 7.394 | 3.359 | 2.201x | 达到预测 | ✓ | 5 |
| [packed-predicate](../demos/instruction/packed_predicate.cu) | 2.00x | 82.964 | 27.070 | 3.065x | 达到预测 | ✓ | 3 |
| [fused-arithmetic](../demos/instruction/fused_arithmetic.cu) | 1.20x | 6.519 | 4.688 | 1.391x | 达到预测 | ✓ | 3 |
| [loop-unroll](../demos/instruction/loop_unroll.cu) | 1.10x | 7.974 | 6.368 | 1.252x | 达到预测 | ✓ | 3 |
| [instruction-level-parallelism](../demos/instruction/instruction_level_parallelism.cu) | 1.40x | 4.239 | 2.895 | 1.464x | 达到预测 | ✓ | 4 |
| [register-reuse](../demos/instruction/register_reuse.cu) | 1.10x | 13.643 | 9.885 | 1.380x | 达到预测 | ✓ | 4 |
| [index-simplification](../demos/instruction/index_simplification.cu) | 1.10x | 9.145 | 7.303 | 1.252x | 达到预测 | ✓ | 3 |
| [special-function](../demos/instruction/special_function.cu) | 1.10x | 13.418 | 11.467 | 1.170x | 达到预测 | ✓ | 3 |
| [mixed-precision](../demos/instruction/mixed_precision.cu) | 1.15x | 70.980 | 51.366 | 1.382x | 达到预测 | ✓ | 5 |
| [quantized-representation](../demos/instruction/quantized_representation.cu) | 1.20x | 34.426 | 25.396 | 1.356x | 达到预测 | ✓ | 4 |
| [thread-coarsening](../demos/parallel/thread_coarsening.cu) | 1.10x | 12.958 | 9.514 | 1.362x | 达到预测 | ✓ | 3 |
| [cta-tiling](../demos/parallel/cta_tiling.cu) | 1.40x | 1990.593 | 562.538 | 3.539x | 达到预测 | ✓ | 3 |
| [thread-tiling](../demos/parallel/thread_tiling.cu) | 1.10x | 562.438 | 307.003 | 1.832x | 达到预测 | ✓ | 3 |
| [warp-mma-tiling](../demos/parallel/warp_mma_tiling.cu) | 1.30x | 68.304 | 42.138 | 1.621x | 达到预测 | ✓ | 3 |
| [warp-swizzle](../demos/parallel/warp_swizzle.cu) | 1.03x | 60.283 | 57.187 | 1.054x | 达到预测 | ✓ | 4 |
| [warp-reduction](../demos/parallel/warp_reduction.cu) | 1.20x | 61.715 | 24.887 | 2.480x | 达到预测 | ✓ | 4 |
| [hierarchical-reduction](../demos/parallel/hierarchical_reduction.cu) | 4.00x | 100.412 | 20.173 | 4.978x | 达到预测 | ✓ | 3 |
| [subwarp-mapping](../demos/parallel/subwarp_mapping.cu) | 1.40x | 41.612 | 11.925 | 3.489x | 达到预测 | ✓ | 3 |
| [work-partition](../demos/parallel/work_partition.cu) | 1.40x | 30.351 | 12.291 | 2.469x | 达到预测 | ✓ | 3 |
| [fine-grained-tiling](../demos/parallel/fine_grained_tiling.cu) | 1.05x | 2286.920 | 1946.401 | 1.175x | 达到预测 | ✓ | 3 |
| [online-reduction](../demos/parallel/online_reduction.cu) | 1.05x | 80.475 | 61.962 | 1.299x | 达到预测 | ✓ | 4 |
| [kernel-fusion](../demos/parallel/kernel_fusion.cu) | 1.30x | 165.040 | 86.926 | 1.899x | 达到预测 | ✓ | 3 |
| [atomic-contention](../demos/parallel/atomic_contention.cu) | 2.00x | 2853.597 | 42.282 | 67.490x | 达到预测 | ✓ | 3 |
| [software-prefetch](../demos/pipeline/software_prefetch.cu) | 1.10x | 9.767 | 8.143 | 1.200x | 达到预测 | ✓ | 3 |
| [smem-double-buffer](../demos/pipeline/smem_double_buffer.cu) | 1.05x | 10.548 | 9.892 | 1.066x | 达到预测 | ✓ | 3 |
| [register-double-buffer](../demos/pipeline/register_double_buffer.cu) | 1.05x | 10.731 | 10.055 | 1.067x | 达到预测 | ✓ | 4 |
| [async-copy](../demos/pipeline/async_copy.cu) | 1.05x | 50.090 | 34.062 | 1.471x | 达到预测 | ✓ | 4 |
| [multistage-pipeline](../demos/pipeline/multistage_pipeline.cu) | 1.05x | 8.418 | 7.685 | 1.095x | 达到预测 | ✓ | 3 |
| [async-granularity](../demos/pipeline/async_granularity.cu) | 1.10x | 9.882 | 6.754 | 1.463x | 达到预测 | ✓ | 3 |
| [warp-specialization](../demos/pipeline/warp_specialization.cu) | 1.10x | 47.985 | 37.930 | 1.265x | 达到预测 | ✓ | 4 |
| [selective-synchronization](../demos/pipeline/selective_synchronization.cu) | 1.20x | 10.316 | 6.196 | 1.665x | 达到预测 | ✓ | 3 |
| [register-budget](../demos/pipeline/register_budget.cu) | 1.05x | 34.220 | 29.673 | 1.153x | 达到预测 | ✓ | 6 |
| [persistent-scheduling](../demos/pipeline/persistent_scheduling.cu) | 1.20x | 190.033 | 55.188 | 3.443x | 达到预测 | ✓ | 3 |
| [tensor-core-dispatch](../demos/architecture/tensor_core_dispatch.cu) | 2.00x | 562.556 | 41.946 | 13.412x | 达到预测 | ✓ | 4 |
| [matrix-fragment-load](../demos/architecture/matrix_fragment_load.cu) | 1.15x | 13.270 | 9.836 | 1.349x | 达到预测 | ✓ | 6 |
| [tma-load](../demos/architecture/tma_load.cu) | 1.05x | 41.331 | 35.865 | 1.152x | 达到预测 | ✓ | 4 |
| [tma-store](../demos/architecture/tma_store.cu) | 1.05x | 41.166 | 39.090 | 1.053x | 达到预测 | ✓ | 4 |
| [wgmma-operand-placement](../demos/architecture/wgmma_operand_placement.cu) | 1.05x | 3.182 | 2.967 | 1.072x | 达到预测 | ✓ | 3 |
| [wgmma-async-overlap](../demos/architecture/wgmma_async_overlap.cu) | 1.15x | 16.987 | 12.746 | 1.333x | 达到预测 | ✓ | 6 |
| [block-scaled-mma](../demos/architecture/block_scaled_mma.cu) | 1.50x | - | - | - | 等待匹配 GPU | - | 3 |
| [packed-load-store](../demos/pack/packed_load_store.cu) | 1.20x | 22.913 | 4.359 | 5.256x | 达到预测 | ✓ | 3 |
| [packed-add](../demos/pack/packed_add.cu) | 1.20x | 6.239 | 4.298 | 1.452x | 达到预测 | ✓ | 5 |
| [packed-sub](../demos/pack/packed_sub.cu) | 1.20x | 6.377 | 4.429 | 1.440x | 达到预测 | ✓ | 4 |
| [packed-mul](../demos/pack/packed_mul.cu) | 1.20x | 6.366 | 4.439 | 1.434x | 达到预测 | ✓ | 4 |
| [packed-fma](../demos/pack/packed_fma.cu) | 1.20x | 6.979 | 4.396 | 1.588x | 达到预测 | ✓ | 4 |
| [packed-neg](../demos/pack/packed_neg.cu) | 1.10x | 3.156 | 2.546 | 1.240x | 达到预测 | ✓ | 4 |
| [packed-abs](../demos/pack/packed_abs.cu) | 1.10x | 3.139 | 2.561 | 1.226x | 达到预测 | ✓ | 4 |
| [packed-min](../demos/pack/packed_min.cu) | 1.20x | 3.188 | 2.622 | 1.216x | 达到预测 | ✓ | 4 |
| [packed-max](../demos/pack/packed_max.cu) | 1.20x | 3.207 | 2.593 | 1.237x | 达到预测 | ✓ | 4 |
| [packed-tanh](../demos/pack/packed_tanh.cu) | 1.10x | 3.164 | 2.565 | 1.233x | 达到预测 | ✓ | 5 |
| [packed-exp2](../demos/pack/packed_exp2.cu) | 1.10x | 3.145 | 2.556 | 1.230x | 达到预测 | ✓ | 5 |
| [packed-comparison](../demos/pack/packed_comparison.cu) | 1.10x | 12.512 | 7.311 | 1.711x | 达到预测 | ✓ | 3 |
| [packed-fp-convert](../demos/pack/packed_fp_convert.cu) | 1.10x | 11.828 | 7.055 | 1.677x | 达到预测 | ✓ | 3 |
| [packed-int-convert](../demos/pack/packed_int_convert.cu) | 1.10x | 11.867 | 7.033 | 1.687x | 达到预测 | ✓ | 3 |
| [packed-int16-native](../demos/pack/packed_int16_native.cu) | 1.10x | 12.290 | 7.201 | 1.707x | 达到预测 | ✓ | 3 |
| [packed-int-simd](../demos/pack/packed_int_simd.cu) | 1.10x | 11.885 | 4.649 | 2.557x | 达到预测 | ✓ | 3 |
| [packed-int-dot](../demos/pack/packed_int_dot.cu) | 1.20x | 5.813 | 4.508 | 1.290x | 达到预测 | ✓ | 3 |
| [packed-data-movement](../demos/pack/packed_data_movement.cu) | 1.20x | 6.877 | 3.143 | 2.188x | 达到预测 | ✓ | 3 |
| [packed-atomic](../demos/pack/packed_atomic.cu) | 1.10x | 17.450 | 8.875 | 1.966x | 达到预测 | ✓ | 3 |
| [packed-math-api](../demos/pack/packed_math_api.cu) | 1.05x | 7.018 | 4.544 | 1.544x | 达到预测 | ✓ | 3 |
| [packed-fp32-arithmetic](../demos/pack/packed_fp32_arithmetic.cu) | 1.20x | - | - | - | 等待匹配 GPU | - | 2 |
| [packed-low-fp-extension](../demos/pack/packed_low_fp_extension.cu) | 1.20x | - | - | - | 等待匹配 GPU | - | 2 |
| [packed-add-bf16](../demos/pack/packed_add.cu) | 1.20x | 6.191 | 4.289 | 1.443x | 达到预测 | ✓ | 4 |
| [packed-sub-bf16](../demos/pack/packed_sub.cu) | 1.20x | 6.227 | 4.320 | 1.441x | 达到预测 | ✓ | 4 |
| [packed-mul-bf16](../demos/pack/packed_mul.cu) | 1.20x | 6.215 | 4.327 | 1.436x | 达到预测 | ✓ | 4 |
| [packed-fma-bf16](../demos/pack/packed_fma.cu) | 1.20x | 7.008 | 4.365 | 1.606x | 达到预测 | ✓ | 4 |
| [packed-neg-bf16](../demos/pack/packed_neg.cu) | 1.10x | 3.134 | 2.573 | 1.218x | 达到预测 | ✓ | 4 |
| [packed-abs-bf16](../demos/pack/packed_abs.cu) | 1.10x | 3.133 | 2.559 | 1.224x | 达到预测 | ✓ | 4 |
| [packed-min-bf16](../demos/pack/packed_min.cu) | 1.20x | 3.179 | 2.579 | 1.232x | 达到预测 | ✓ | 4 |
| [packed-max-bf16](../demos/pack/packed_max.cu) | 1.20x | 3.174 | 2.558 | 1.241x | 达到预测 | ✓ | 4 |
| [packed-tanh-bf16](../demos/pack/packed_tanh.cu) | 1.10x | 3.036 | 2.438 | 1.245x | 达到预测 | ✓ | 5 |
| [packed-exp2-bf16](../demos/pack/packed_exp2.cu) | 1.10x | 3.148 | 2.565 | 1.227x | 达到预测 | ✓ | 5 |
| [packed-comparison-bf16](../demos/pack/packed_comparison.cu) | 1.10x | 12.380 | 7.243 | 1.709x | 达到预测 | ✓ | 3 |
| [packed-fp-convert-bf16](../demos/pack/packed_fp_convert.cu) | 1.10x | 11.948 | 7.126 | 1.677x | 达到预测 | ✓ | 3 |
| [packed-int16-add-u16](../demos/pack/packed_int16_native.cu) | 1.10x | 12.464 | 7.398 | 1.685x | 达到预测 | ✓ | 3 |
| [packed-int16-min-s16](../demos/pack/packed_int16_native.cu) | 1.10x | 12.284 | 7.193 | 1.708x | 达到预测 | ✓ | 3 |
| [packed-int16-min-u16](../demos/pack/packed_int16_native.cu) | 1.10x | 12.310 | 7.230 | 1.703x | 达到预测 | ✓ | 3 |
| [packed-int16-max-s16](../demos/pack/packed_int16_native.cu) | 1.10x | 12.437 | 7.359 | 1.690x | 达到预测 | ✓ | 3 |
| [packed-int16-max-u16](../demos/pack/packed_int16_native.cu) | 1.10x | 12.278 | 7.237 | 1.697x | 达到预测 | ✓ | 3 |
| [packed-int-simd-add-x2](../demos/pack/packed_int_simd.cu) | 1.10x | 12.433 | 7.323 | 1.698x | 达到预测 | ✓ | 3 |
| [packed-int-simd-sub-x2](../demos/pack/packed_int_simd.cu) | 1.10x | 12.494 | 7.367 | 1.696x | 达到预测 | ✓ | 3 |
| [packed-int-simd-sub-x4](../demos/pack/packed_int_simd.cu) | 1.10x | 12.044 | 4.769 | 2.525x | 达到预测 | ✓ | 4 |
| [packed-int-simd-average-x2](../demos/pack/packed_int_simd.cu) | 1.10x | 12.462 | 7.390 | 1.686x | 达到预测 | ✓ | 3 |
| [packed-int-simd-average-x4](../demos/pack/packed_int_simd.cu) | 1.10x | 12.029 | 4.729 | 2.544x | 达到预测 | ✓ | 3 |
| [packed-int-simd-absdiff-x2](../demos/pack/packed_int_simd.cu) | 1.10x | 12.509 | 7.475 | 1.673x | 达到预测 | ✓ | 3 |
| [packed-int-simd-absdiff-x4](../demos/pack/packed_int_simd.cu) | 1.10x | 12.172 | 4.587 | 2.654x | 达到预测 | ✓ | 3 |
| [packed-int-simd-min-x2](../demos/pack/packed_int_simd.cu) | 1.10x | 12.417 | 7.353 | 1.689x | 达到预测 | ✓ | 3 |
| [packed-int-simd-min-x4](../demos/pack/packed_int_simd.cu) | 1.10x | 12.069 | 4.774 | 2.528x | 达到预测 | ✓ | 4 |
| [packed-int-simd-max-x2](../demos/pack/packed_int_simd.cu) | 1.10x | 12.341 | 7.227 | 1.708x | 达到预测 | ✓ | 4 |
| [packed-int-simd-max-x4](../demos/pack/packed_int_simd.cu) | 1.10x | 12.005 | 4.799 | 2.502x | 达到预测 | ✓ | 3 |
| [packed-int-simd-compare-x2](../demos/pack/packed_int_simd.cu) | 1.10x | 12.349 | 7.318 | 1.687x | 达到预测 | ✓ | 4 |
| [packed-int-simd-compare-x4](../demos/pack/packed_int_simd.cu) | 1.10x | 11.966 | 4.641 | 2.578x | 达到预测 | ✓ | 3 |
| [packed-fp32-sub](../demos/pack/packed_fp32_arithmetic.cu) | 1.20x | - | - | - | 等待匹配 GPU | - | 2 |
| [packed-fp32-mul](../demos/pack/packed_fp32_arithmetic.cu) | 1.20x | - | - | - | 等待匹配 GPU | - | 2 |
| [packed-fp32-fma](../demos/pack/packed_fp32_arithmetic.cu) | 1.20x | - | - | - | 等待匹配 GPU | - | 2 |
| [packed-fp8-encode-e4m3](../demos/pack/packed_fp8_convert.cu) | 1.10x | 11.833 | 6.940 | 1.705x | 达到预测 | ✓ | 2 |
| [packed-fp8-decode-e4m3](../demos/pack/packed_fp8_convert.cu) | 1.10x | 11.756 | 6.896 | 1.705x | 达到预测 | ✓ | 2 |
| [packed-fp8-encode-e5m2](../demos/pack/packed_fp8_convert.cu) | 1.10x | 11.846 | 6.930 | 1.709x | 达到预测 | ✓ | 2 |
| [packed-fp8-decode-e5m2](../demos/pack/packed_fp8_convert.cu) | 1.10x | 11.739 | 6.944 | 1.690x | 达到预测 | ✓ | 2 |
| [packed-int-convert-u16](../demos/pack/packed_int_convert_variants.cu) | 1.10x | 11.972 | 7.286 | 1.643x | 达到预测 | ✓ | 3 |
| [packed-int-convert-s8](../demos/pack/packed_int_convert_variants.cu) | 1.10x | 11.865 | 6.277 | 1.890x | 达到预测 | ✓ | 3 |
| [packed-int-convert-u8](../demos/pack/packed_int_convert_variants.cu) | 1.10x | 11.947 | 6.361 | 1.878x | 达到预测 | ✓ | 3 |
| [packed-int-convert-s4](../demos/pack/packed_int_convert_variants.cu) | 1.10x | 16.223 | 9.597 | 1.690x | 达到预测 | ✓ | 3 |
| [packed-int-convert-u4](../demos/pack/packed_int_convert_variants.cu) | 1.10x | 15.852 | 9.454 | 1.677x | 达到预测 | ✓ | 3 |
| [packed-int-convert-s2](../demos/pack/packed_int_convert_variants.cu) | 1.10x | 17.831 | 5.908 | 3.018x | 达到预测 | ✓ | 4 |
| [packed-int-convert-u2](../demos/pack/packed_int_convert_variants.cu) | 1.10x | 17.751 | 5.940 | 2.988x | 达到预测 | ✓ | 4 |
| [packed-dp2a-lo](../demos/pack/packed_dp2a.cu) | 1.10x | 6.001 | 4.534 | 1.323x | 达到预测 | ✓ | 2 |
| [packed-dp2a-hi](../demos/pack/packed_dp2a.cu) | 1.10x | 5.845 | 4.372 | 1.337x | 达到预测 | ✓ | 2 |
| [packed-math-sqrt-bf16](../demos/pack/packed_math_api_variants.cu) | 1.05x | 7.097 | 4.641 | 1.529x | 达到预测 | ✓ | 2 |
| [packed-math-rsqrt-f16](../demos/pack/packed_math_api_variants.cu) | 1.05x | 6.974 | 4.543 | 1.535x | 达到预测 | ✓ | 2 |
| [packed-math-rsqrt-bf16](../demos/pack/packed_math_api_variants.cu) | 1.05x | 7.297 | 4.820 | 1.514x | 达到预测 | ✓ | 2 |
| [packed-math-rcp-f16](../demos/pack/packed_math_api_variants.cu) | 1.05x | 6.963 | 4.515 | 1.542x | 达到预测 | ✓ | 2 |
| [packed-math-rcp-bf16](../demos/pack/packed_math_api_variants.cu) | 1.05x | 7.409 | 4.793 | 1.546x | 达到预测 | ✓ | 2 |
| [packed-math-ceil-f16](../demos/pack/packed_math_api_variants.cu) | 1.05x | 7.099 | 4.670 | 1.520x | 达到预测 | ✓ | 2 |
| [packed-math-ceil-bf16](../demos/pack/packed_math_api_variants.cu) | 1.05x | 7.121 | 4.670 | 1.525x | 达到预测 | ✓ | 2 |
| [packed-math-floor-f16](../demos/pack/packed_math_api_variants.cu) | 1.05x | 7.005 | 4.630 | 1.513x | 达到预测 | ✓ | 2 |
| [packed-math-floor-bf16](../demos/pack/packed_math_api_variants.cu) | 1.05x | 7.028 | 4.630 | 1.518x | 达到预测 | ✓ | 2 |
| [packed-math-trunc-f16](../demos/pack/packed_math_api_variants.cu) | 1.05x | 6.966 | 4.537 | 1.536x | 达到预测 | ✓ | 2 |
| [packed-math-trunc-bf16](../demos/pack/packed_math_api_variants.cu) | 1.05x | 6.924 | 4.511 | 1.535x | 达到预测 | ✓ | 2 |
| [packed-math-rint-f16](../demos/pack/packed_math_api_variants.cu) | 1.05x | 6.937 | 4.524 | 1.533x | 达到预测 | ✓ | 2 |
| [packed-math-rint-bf16](../demos/pack/packed_math_api_variants.cu) | 1.05x | 7.028 | 4.614 | 1.523x | 达到预测 | ✓ | 2 |
| [packed-math-exp-f16](../demos/pack/packed_math_api_variants.cu) | 1.05x | 7.247 | 4.802 | 1.509x | 达到预测 | ✓ | 2 |
| [packed-math-exp-bf16](../demos/pack/packed_math_api_variants.cu) | 1.05x | 7.188 | 4.697 | 1.531x | 达到预测 | ✓ | 2 |
| [packed-math-exp2-f16](../demos/pack/packed_math_api_variants.cu) | 1.05x | 7.183 | 4.670 | 1.538x | 达到预测 | ✓ | 2 |
| [packed-math-exp2-bf16](../demos/pack/packed_math_api_variants.cu) | 1.05x | 7.151 | 4.705 | 1.520x | 达到预测 | ✓ | 2 |
| [packed-math-exp10-f16](../demos/pack/packed_math_api_variants.cu) | 1.05x | 7.322 | 4.877 | 1.501x | 达到预测 | ✓ | 2 |
| [packed-math-exp10-bf16](../demos/pack/packed_math_api_variants.cu) | 1.05x | 7.237 | 4.738 | 1.527x | 达到预测 | ✓ | 2 |
| [packed-math-log-f16](../demos/pack/packed_math_api_variants.cu) | 1.05x | 7.257 | 4.720 | 1.537x | 达到预测 | ✓ | 2 |
| [packed-math-log-bf16](../demos/pack/packed_math_api_variants.cu) | 1.05x | 7.174 | 4.704 | 1.525x | 达到预测 | ✓ | 2 |
| [packed-math-log2-f16](../demos/pack/packed_math_api_variants.cu) | 1.05x | 7.222 | 4.759 | 1.517x | 达到预测 | ✓ | 2 |
| [packed-math-log2-bf16](../demos/pack/packed_math_api_variants.cu) | 1.05x | 7.138 | 4.660 | 1.532x | 达到预测 | ✓ | 2 |
| [packed-math-log10-f16](../demos/pack/packed_math_api_variants.cu) | 1.05x | 7.267 | 4.736 | 1.534x | 达到预测 | ✓ | 2 |
| [packed-math-log10-bf16](../demos/pack/packed_math_api_variants.cu) | 1.05x | 7.167 | 4.667 | 1.536x | 达到预测 | ✓ | 2 |
| [packed-math-sin-f16](../demos/pack/packed_math_api_variants.cu) | 1.05x | 8.342 | 6.096 | 1.369x | 达到预测 | ✓ | 2 |
| [packed-math-sin-bf16](../demos/pack/packed_math_api_variants.cu) | 1.05x | 8.261 | 6.611 | 1.250x | 达到预测 | ✓ | 2 |
| [packed-math-cos-f16](../demos/pack/packed_math_api_variants.cu) | 1.05x | 7.936 | 5.989 | 1.325x | 达到预测 | ✓ | 2 |
| [packed-math-cos-bf16](../demos/pack/packed_math_api_variants.cu) | 1.05x | 8.259 | 6.669 | 1.238x | 达到预测 | ✓ | 2 |
| [packed-math-div-f16](../demos/pack/packed_math_api_variants.cu) | 1.05x | 7.204 | 4.789 | 1.504x | 达到预测 | ✓ | 2 |
| [packed-math-div-bf16](../demos/pack/packed_math_api_variants.cu) | 1.05x | 7.219 | 4.780 | 1.510x | 达到预测 | ✓ | 2 |
| [packed-add-sat-f16](../demos/pack/packed_modifiers.cu) | 1.10x | 7.134 | 4.603 | 1.550x | 达到预测 | ✓ | 2 |
| [packed-sub-sat-f16](../demos/pack/packed_modifiers.cu) | 1.10x | 7.261 | 4.688 | 1.549x | 达到预测 | ✓ | 2 |
| [packed-mul-sat-f16](../demos/pack/packed_modifiers.cu) | 1.10x | 7.150 | 4.571 | 1.564x | 达到预测 | ✓ | 2 |
| [packed-fma-sat-f16](../demos/pack/packed_modifiers.cu) | 1.10x | 7.844 | 4.866 | 1.612x | 达到预测 | ✓ | 2 |
| [packed-fma-relu-f16](../demos/pack/packed_modifiers.cu) | 1.10x | 7.970 | 4.977 | 1.601x | 达到预测 | ✓ | 2 |
| [packed-fma-relu-bf16](../demos/pack/packed_modifiers.cu) | 1.10x | 7.861 | 4.916 | 1.599x | 达到预测 | ✓ | 2 |
| [packed-min-nan-f16](../demos/pack/packed_modifiers.cu) | 1.10x | 7.184 | 4.688 | 1.532x | 达到预测 | ✓ | 2 |
| [packed-min-nan-bf16](../demos/pack/packed_modifiers.cu) | 1.10x | 7.115 | 4.563 | 1.559x | 达到预测 | ✓ | 2 |
| [packed-max-nan-f16](../demos/pack/packed_modifiers.cu) | 1.10x | 7.260 | 4.704 | 1.543x | 达到预测 | ✓ | 2 |
| [packed-max-nan-bf16](../demos/pack/packed_modifiers.cu) | 1.10x | 7.265 | 4.707 | 1.543x | 达到预测 | ✓ | 2 |
| [packed-min-xorsign-f16](../demos/pack/packed_modifiers.cu) | 1.10x | 7.193 | 4.693 | 1.532x | 达到预测 | ✓ | 2 |
| [packed-min-xorsign-bf16](../demos/pack/packed_modifiers.cu) | 1.10x | 7.088 | 4.534 | 1.563x | 达到预测 | ✓ | 2 |
| [packed-max-xorsign-f16](../demos/pack/packed_modifiers.cu) | 1.10x | 7.141 | 4.567 | 1.564x | 达到预测 | ✓ | 2 |
| [packed-max-xorsign-bf16](../demos/pack/packed_modifiers.cu) | 1.10x | 7.108 | 4.556 | 1.560x | 达到预测 | ✓ | 2 |
| [packed-setp-f16](../demos/pack/packed_setp.cu) | 1.05x | 12.495 | 7.393 | 1.690x | 达到预测 | ✓ | 2 |
| [packed-fma-oob-f16](../demos/pack/packed_fma_oob.cu) | 1.05x | 7.990 | 4.990 | 1.601x | 达到预测 | ✓ | 2 |
| [packed-fma-oob-relu-f16](../demos/pack/packed_fma_oob.cu) | 1.05x | 7.795 | 4.875 | 1.599x | 达到预测 | ✓ | 2 |
| [packed-setp-bf16](../demos/pack/packed_setp.cu) | 1.05x | 12.356 | 7.295 | 1.694x | 达到预测 | ✓ | 2 |
| [packed-fma-oob-bf16](../demos/pack/packed_fma_oob.cu) | 1.05x | 7.837 | 4.859 | 1.613x | 达到预测 | ✓ | 2 |
| [packed-fma-oob-relu-bf16](../demos/pack/packed_fma_oob.cu) | 1.05x | 7.869 | 4.882 | 1.612x | 达到预测 | ✓ | 2 |
| [packed-atomic-bf16](../demos/pack/packed_atomic_variants.cu) | 1.05x | 17.254 | 8.701 | 1.983x | 达到预测 | ✓ | 2 |
| [packed-atomic-float2](../demos/pack/packed_atomic_variants.cu) | 1.05x | 13.489 | 8.526 | 1.582x | 达到预测 | ✓ | 2 |
| [packed-atomic-float4](../demos/pack/packed_atomic_variants.cu) | 1.05x | 23.627 | 8.996 | 2.626x | 达到预测 | ✓ | 2 |
| [packed-int16-min-relu](../demos/pack/packed_int16_relu.cu) | 1.10x | 12.279 | 7.219 | 1.701x | 达到预测 | ✓ | 1 |
| [packed-int16-max-relu](../demos/pack/packed_int16_relu.cu) | 1.10x | 12.321 | 7.200 | 1.711x | 达到预测 | ✓ | 1 |
| [packed-fp6-encode-e2m3](../demos/pack/packed_fp6_convert.cu) | 1.10x | - | - | - | 等待匹配 GPU | - | 1 |
| [packed-fp6-decode-e2m3](../demos/pack/packed_fp6_convert.cu) | 1.10x | - | - | - | 等待匹配 GPU | - | 1 |
| [packed-fp6-encode-e3m2](../demos/pack/packed_fp6_convert.cu) | 1.10x | - | - | - | 等待匹配 GPU | - | 1 |
| [packed-fp6-decode-e3m2](../demos/pack/packed_fp6_convert.cu) | 1.10x | - | - | - | 等待匹配 GPU | - | 1 |
| [packed-e8m0-encode](../demos/pack/packed_e8m0_convert.cu) | 1.10x | - | - | - | 等待匹配 GPU | - | 1 |
| [packed-e8m0-decode](../demos/pack/packed_e8m0_convert.cu) | 1.10x | - | - | - | 等待匹配 GPU | - | 1 |
| [packed-rs-fp4-x4](../demos/pack/packed_stochastic_rounding.cu) | 1.05x | - | - | - | 等待匹配 GPU | - | 1 |
| [packed-rs-fp6-e2m3-x4](../demos/pack/packed_stochastic_rounding.cu) | 1.05x | - | - | - | 等待匹配 GPU | - | 1 |
| [packed-rs-fp6-e3m2-x4](../demos/pack/packed_stochastic_rounding.cu) | 1.05x | - | - | - | 等待匹配 GPU | - | 1 |
| [packed-rs-fp8-e4m3-x4](../demos/pack/packed_stochastic_rounding.cu) | 1.05x | - | - | - | 等待匹配 GPU | - | 1 |
| [packed-rs-fp8-e5m2-x4](../demos/pack/packed_stochastic_rounding.cu) | 1.05x | - | - | - | 等待匹配 GPU | - | 1 |
| [runtime-task-balancing](../demos/parallel/runtime_task_balancing.cu) | 1.50x | 180.127 | 14.410 | 12.500x | 达到预测 | ✓ | 1 |
| [sparse-tile-elision](../demos/parallel/sparse_tile_elision.cu) | 2.00x | 27.215 | 12.070 | 2.255x | 达到预测 | ✓ | 1 |
| [indirect-tile-load](../demos/memory/indirect_tile_load.cu) | 1.30x | 29.388 | 13.858 | 2.121x | 达到预测 | ✓ | 1 |
| [contiguous-range-reservation](../demos/parallel/contiguous_range_reservation.cu) | 1.30x | 624.735 | 13.150 | 47.509x | 达到预测 | ✓ | 1 |
| [last-cta-finalization](../demos/parallel/last_cta_finalization.cu) | 1.10x | 5.170 | 4.560 | 1.134x | 达到预测 | ✓ | 1 |
| [runtime-grid-trimming](../demos/pipeline/runtime_grid_trimming.cu) | 1.50x | 4.309 | 2.278 | 1.891x | 达到预测 | ✓ | 1 |
| [programmatic-dependent-launch](../demos/pipeline/programmatic_dependent_launch.cu) | 1.25x | 117.857 | 60.892 | 1.936x | 达到预测 | ✓ | 1 |
| [parallel-prefix-lookup](../demos/parallel/parallel_prefix_lookup.cu) | 1.05x | 16.724 | 11.875 | 1.408x | 达到预测 | ✓ | 1 |
| [cluster-distributed-reduction](../demos/architecture/cluster_distributed_reduction.cu) | 1.10x | 4.525 | 3.249 | 1.393x | 达到预测 | ✓ | 1 |
| [compensated-bf16-gemm](../demos/architecture/compensated_bf16_gemm.cu) | 1.50x | 80.771 | 48.299 | 1.672x | 达到预测 | ✓ | 2 |
| [device-tma-descriptor](../demos/architecture/device_tma_descriptor.cu) | 2.00x | 42.743 | 5.733 | 7.455x | 达到预测 | ✓ | 2 |
| [sample-verified-topk](../demos/parallel/sample_verified_topk.cu) | 1.10x | 32.770 | 25.634 | 1.278x | 达到预测 | ✓ | 2 |
| [hierarchical-topk-merge](../demos/parallel/hierarchical_topk_merge.cu) | 1.20x | 18.613 | 15.377 | 1.210x | 达到预测 | ✓ | 1 |
| [radix-histogram-select](../demos/parallel/radix_histogram_select.cu) | 1.05x | 33.238 | 28.592 | 1.163x | 达到预测 | ✓ | 2 |
| [gumbel-max-sampling](../demos/instruction/gumbel_max_sampling.cu) | 1.20x | 12.870 | 5.243 | 2.455x | 达到预测 | ✓ | 2 |
| [vectorized-philox-rng](../demos/instruction/vectorized_philox_rng.cu) | 1.08x | 15.569 | 9.002 | 1.730x | 达到预测 | ✓ | 3 |
| [packed-fp4-software-decode](../demos/pack/packed_fp4_software_decode.cu) | 1.20x | 14.122 | 5.382 | 2.624x | 达到预测 | ✓ | 1 |
| [grid-constant-parameters](../demos/architecture/grid_constant_parameters.cu) | 1.15x | 233.670 | 9.581 | 24.389x | 达到预测 | ✓ | 1 |
| [parallel-prefix-scan](../demos/parallel/parallel_prefix_scan.cu) | 1.30x | 113.435 | 3.732 | 30.393x | 达到预测 | ✓ | 1 |
| [warp-integer-reduction](../demos/parallel/warp_integer_reduction.cu) | 1.20x | 23.661 | 10.482 | 2.257x | 达到预测 | ✓ | 1 |
| [warp-ballot-rank](../demos/parallel/warp_ballot_rank.cu) | 1.05x | 4.669 | 2.747 | 1.700x | 达到预测 | ✓ | 2 |
| [scale-hoisting](../demos/instruction/scale_hoisting.cu) | 1.05x | 9.472 | 8.501 | 1.114x | 达到预测 | ✓ | 2 |
| [nvlink-multimem-reduce](../demos/architecture/nvlink_multimem_reduce.cu) | 1.10x | - | - | - | 等待多卡拓扑 | - | 2 |
| [nvlink-two-shot-allreduce](../demos/architecture/nvlink_two_shot_allreduce.cu) | 1.20x | - | - | - | 等待多卡拓扑 | - | 2 |
| [lamport-data-readiness](../demos/architecture/lamport_data_readiness.cu) | 1.10x | - | - | - | 等待多卡拓扑 | - | 2 |
| [peer-indexed-load](../demos/memory/peer_indexed_load.cu) | 1.05x | - | - | - | 等待多卡拓扑 | - | 2 |
| [tma-reduce-add](../demos/architecture/tma_reduce_add.cu) | 1.30x | 35.092 | 24.607 | 1.426x | 达到预测 | ✓ | 2 |
| [matrix-fragment-store](../demos/architecture/matrix_fragment_store.cu) | 1.15x | 7.735 | 6.230 | 1.242x | 达到预测 | ✓ | 1 |
| [symmetric-tile-pruning](../demos/parallel/symmetric_tile_pruning.cu) | 1.25x | 68.178 | 35.515 | 1.920x | 达到预测 | ✓ | 1 |
| [wave-aware-tiling](../demos/parallel/wave_aware_tiling.cu) | 1.15x | 226.073 | 176.416 | 1.281x | 达到预测 | ✓ | 1 |
| [full-rate-relu](../demos/instruction/full_rate_relu.cu) | 1.05x | 84.021 | 72.703 | 1.156x | 达到预测 | ✓ | 2 |
| [power-of-two-scale-selection](../demos/instruction/power_of_two_scale_selection.cu) | 1.12x | 5.845 | 3.788 | 1.543x | 达到预测 | ✓ | 1 |
| [tma-cluster-multicast](../demos/architecture/tma_cluster_multicast.cu) | 1.10x | 99.634 | 100.289 | 0.993x | 待分析 | ✓ | 3 |
| [tma-store-overlap](../demos/pipeline/tma_store_overlap.cu) | 1.10x | 19.387 | 14.799 | 1.310x | 达到预测 | ✓ | 1 |
| [tma-descriptor-prefetch](../demos/architecture/tma_descriptor_prefetch.cu) | 1.05x | 87.346 | 75.835 | 1.152x | 达到预测 | ✓ | 1 |
| [warp-window-group-lookup](../demos/parallel/warp_window_group_lookup.cu) | 1.30x | 58.301 | 13.211 | 4.413x | 达到预测 | ✓ | 1 |
| [warp-metadata-cache](../demos/memory/warp_metadata_cache.cu) | 1.10x | 68.636 | 50.060 | 1.371x | 达到预测 | ✓ | 2 |
| [persistent-query-reuse](../demos/pipeline/persistent_query_reuse.cu) | 1.05x | 89.340 | 30.406 | 2.938x | 达到预测 | ✓ | 2 |
| [packed-fp4-transpose](../demos/pack/packed_fp4_transpose.cu) | 1.30x | 40.228 | 14.068 | 2.860x | 达到预测 | ✓ | 1 |
| [compact-grouped-layout](../demos/memory/compact_grouped_layout.cu) | 1.50x | 68.047 | 4.570 | 14.891x | 达到预测 | ✓ | 1 |
| [global-activation-ring](../demos/pipeline/global_activation_ring.cu) | 1.15x | 1025.802 | 804.365 | 1.275x | 达到预测 | ✓ | 1 |
| [resident-grid-barrier](../demos/parallel/resident_grid_barrier.cu) | 1.30x | 33.307 | 21.279 | 1.565x | 达到预测 | ✓ | 1 |
| [reduction-locality-layout](../demos/parallel/reduction_locality_layout.cu) | 1.05x | 5.633 | 5.319 | 1.059x | 达到预测 | ✓ | 1 |
| [warp-uniform-registers](../demos/instruction/warp_uniform_registers.cu) | 1.05x | 10.422 | 10.413 | 1.001x | 待分析 | ✓ | 1 |
| [relaxed-cluster-barrier](../demos/architecture/relaxed_cluster_barrier.cu) | 1.05x | 30.398 | 5.129 | 5.927x | 达到预测 | ✓ | 1 |
| [tf32-tensor-core-dispatch](../demos/architecture/tf32_tensor_core_dispatch.cu) | 1.30x | 85.118 | 28.513 | 2.985x | 达到预测 | ✓ | 1 |
| [ragged-output-compaction](../demos/memory/ragged_output_compaction.cu) | 1.20x | 7.667 | 4.240 | 1.808x | 达到预测 | ✓ | 1 |
| [peer-compute-overlap](../demos/pipeline/peer_compute_overlap.cu) | 1.15x | - | - | - | 等待多卡拓扑 | - | 1 |
