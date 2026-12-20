# 学习顺序

已学习 0/260 个独立实验。

按策略先修关系展开。`✓` 表示性能结果已达到预测，学习状态单独维护。

| 实验 | 算子 | 架构 | 预测 | 性能状态 | 先修 |
|---|---|---|---:|---|---|
| [coalesced-access](demos/memory/coalesced_access.cu) | Transpose、Embedding | sm_90 | 1.30x | 2.76x ✓ | - |
| [vectorized-load-store](demos/memory/vectorized_load_store.cu) | Copy、Add、Gather、Reduce | sm_90 | 1.15x | 2.31x ✓ | coalesced-access |
| [shared-memory-staging](demos/memory/shared_memory_staging.cu) | Transpose、GEMM | sm_90 | 1.40x | 5.70x ✓ | coalesced-access |
| [smem-padding](demos/memory/smem_padding.cu) | Transpose、GEMM | sm_90 | 1.15x | 3.05x ✓ | shared-memory-staging |
| [smem-swizzle](demos/memory/smem_swizzle.cu) | Transpose、GEMM、Attention | sm_90 | 1.15x | 3.05x ✓ | smem-padding |
| [layout-transform](demos/memory/layout_transform.cu) | Transpose、GEMM | sm_90 | 1.40x | 1.54x ✓ | coalesced-access |
| [block-swizzle](demos/memory/block_swizzle.cu) | GEMM、Transpose | sm_90 | 1.05x | 1.39x ✓ | layout-transform |
| [cache-policy](demos/memory/cache_policy.cu) | Copy、GEMM | sm_90 | 1.10x | 6.19x ✓ | coalesced-access |
| [smem-storage-reuse](demos/memory/smem_storage_reuse.cu) | Attention、GEMM epilogue | sm_90 | 1.10x | 1.61x ✓ | shared-memory-staging |
| [collective-store](demos/memory/collective_store.cu) | GEMM、Transpose、Attention | sm_90 | 1.05x | 1.11x ✓ | vectorized-load-store, smem-swizzle |
| [vector-tail-predication](demos/memory/vector_tail_predication.cu) | 任意非整 tile 的逐元素算子 | sm_90 | 1.10x | 2.24x ✓ | vectorized-load-store |
| [fused-arithmetic](demos/instruction/fused_arithmetic.cu) | Affine、AXPY、GEMM | sm_90 | 1.20x | 1.37x ✓ | - |
| [kernel-fusion](demos/parallel/kernel_fusion.cu) | Softmax、Norm、Attention、Quantize | sm_90 | 1.30x | 1.90x ✓ | fused-arithmetic |
| [indirect-tile-load](demos/memory/indirect_tile_load.cu) | MoE Gate-Up GEMM、paged KV | sm_90 | 1.30x | 2.13x ✓ | coalesced-access, kernel-fusion |
| [peer-indexed-load](demos/memory/peer_indexed_load.cu) | Expert parallel W13 | sm_90 × 2 GPU | 1.05x | 1.21x ✓ | indirect-tile-load |
| [instruction-level-parallelism](demos/instruction/instruction_level_parallelism.cu) | 多累加器 Dot、GEMM | sm_90 | 1.40x | 1.49x ✓ | fused-arithmetic |
| [software-prefetch](demos/pipeline/software_prefetch.cu) | Copy+Compute、GEMM、Attention | sm_90 | 1.10x | 1.20x ✓ | instruction-level-parallelism |
| [warp-metadata-cache](demos/memory/warp_metadata_cache.cu) | SM90 paged MQA logits | sm_90 | 1.10x | 1.37x ✓ | software-prefetch, indirect-tile-load |
| [warp-reduction](demos/parallel/warp_reduction.cu) | Sum、Max、Dot、Softmax | sm_90 | 1.20x | 2.48x ✓ | - |
| [hierarchical-reduction](demos/parallel/hierarchical_reduction.cu) | Reduce、Dot | sm_90 | 4.00x | 4.98x ✓ | warp-reduction |
| [atomic-contention](demos/parallel/atomic_contention.cu) | Histogram、Reduce、NMS | sm_90 | 2.00x | 67.70x ✓ | hierarchical-reduction |
| [contiguous-range-reservation](demos/parallel/contiguous_range_reservation.cu) | MoE routing | sm_90 | 1.30x | 47.74x ✓ | atomic-contention |
| [parallel-prefix-scan](demos/parallel/parallel_prefix_scan.cu) | MoE 路由索引、任务表 | sm_90 | 1.30x | 30.01x ✓ | hierarchical-reduction, contiguous-range-reservation |
| [cta-tiling](demos/parallel/cta_tiling.cu) | GEMM | sm_90 | 1.40x | 3.54x ✓ | shared-memory-staging |
| [sparse-tile-elision](demos/parallel/sparse_tile_elision.cu) | Block-sparse Attention | sm_90 | 2.00x | 2.24x ✓ | cta-tiling, vector-tail-predication |
| [compact-grouped-layout](demos/memory/compact_grouped_layout.cu) | Grouped K/M GEMM、MoE wgrad | sm_90 | 1.50x | 14.78x ✓ | parallel-prefix-scan, vector-tail-predication, sparse-tile-elision |
| [ragged-output-compaction](demos/memory/ragged_output_compaction.cu) | Lightning Indexer MQA logits | sm_90 | 1.20x | 1.81x ✓ | layout-transform, kernel-fusion, sparse-tile-elision |
| [l2-streaming-eviction-hint](demos/memory/l2_streaming_eviction_hint.cu) | DeepGEMM streaming activations/weight cache hints | sm_90 | 1.10x | 1.18x ✓ | cache-policy, software-prefetch |
| [atomic-counter-isolation](demos/memory/atomic_counter_isolation.cu) | SM100 sparse MQA WorkspaceState / V41 QKV publication | sm_90 | 1.10x | 6.53x ✓ | atomic-contention, cache-policy |
| [packed-load-store](demos/pack/packed_load_store.cu) | Copy、Embedding、Add、Reduce | sm_90 | 1.20x | 5.25x ✓ | vectorized-load-store |
| [packed-fp-convert](demos/pack/packed_fp_convert.cu) | Cast、FP8 Quantize、Dequantize | sm_90 | 1.10x | 1.68x ✓ | packed-load-store |
| [mixed-precision](demos/instruction/mixed_precision.cu) | Dot、Reduce、Norm、GEMM | sm_90 | 1.15x | 1.38x ✓ | packed-fp-convert |
| [quantized-representation](demos/instruction/quantized_representation.cu) | Quantize、Dequantize、GEMM | sm_90 | 1.20x | 1.35x ✓ | mixed-precision |
| [aligned-input-copy-elision](demos/memory/aligned_input_copy_elision.cu) | DeepGEMM per_token_cast_to_fp8 PR #526 | sm_90 | 1.20x | 2.74x ✓ | vector-tail-predication, quantized-representation |
| [packed-predicate](demos/instruction/packed_predicate.cu) | Mask 生成、NMS | sm_90 | 2.00x | 3.05x ✓ | warp-reduction |
| [loop-unroll](demos/instruction/loop_unroll.cu) | Add、Reduce、GEMM | sm_90 | 1.10x | 1.26x ✓ | - |
| [register-reuse](demos/instruction/register_reuse.cu) | Attention、GEMM epilogue | sm_90 | 1.10x | 1.38x ✓ | instruction-level-parallelism |
| [index-simplification](demos/instruction/index_simplification.cu) | RoPE、Transpose | sm_90 | 1.10x | 1.24x ✓ | - |
| [special-function](demos/instruction/special_function.cu) | Exp、Sigmoid、GELU、Softmax | sm_90 | 1.10x | 1.16x ✓ | - |
| [gumbel-max-sampling](demos/instruction/gumbel_max_sampling.cu) | Sampler temperature fast path | sm_90 | 1.20x | 2.50x ✓ | special-function, hierarchical-reduction |
| [thread-coarsening](demos/parallel/thread_coarsening.cu) | Copy、Embedding、Histogram | sm_90 | 1.10x | 1.36x ✓ | - |
| [vectorized-philox-rng](demos/instruction/vectorized_philox_rng.cu) | Sampler RNG | sm_90 | 1.08x | 1.74x ✓ | thread-coarsening, vectorized-load-store |
| [packed-add](demos/pack/packed_add.cu) | Add、Residual Add | sm_90 | 1.20x | 1.43x ✓ | packed-load-store |
| [packed-int16-native](demos/pack/packed_int16_native.cu) | INT16 Add、Clamp、ReLU、Mask | sm_90 | 1.10x | 1.71x ✓ | packed-add |
| [packed-int-simd](demos/pack/packed_int_simd.cu) | 整数 Add、Clip、距离、比较 | sm_90 | 1.10x | 2.53x ✓ | packed-int16-native |
| [packed-int-dot](demos/pack/packed_int_dot.cu) | INT8 Dot、量化 GEMV | sm_90 | 1.20x | 1.28x ✓ | packed-int-simd |
| [scale-hoisting](demos/instruction/scale_hoisting.cu) | Blockwise FP8 GEMM、W4A8 decode、RMSNorm | sm_90 | 1.05x | 1.12x ✓ | quantized-representation, fused-arithmetic, packed-int-dot |
| [full-rate-relu](demos/instruction/full_rate_relu.cu) | SM90 FP8 MQA logits epilogue | sm_90 | 1.05x | 1.15x ✓ | fused-arithmetic, special-function, scale-hoisting |
| [packed-data-movement](demos/pack/packed_data_movement.cu) | Mask、低精度布局转换、Shuffle | sm_90 | 1.20x | 2.16x ✓ | packed-load-store |
| [power-of-two-scale-selection](demos/instruction/power_of_two_scale_selection.cu) | MXFP8/MXFP4 软件量化 | sm_90 | 1.12x | 1.53x ✓ | quantized-representation, packed-data-movement |
| [tensor-core-dispatch](demos/architecture/tensor_core_dispatch.cu) | GEMM、GEMV | sm_90a | 2.00x | 13.37x ✓ | cta-tiling, mixed-precision |
| [matrix-fragment-load](demos/architecture/matrix_fragment_load.cu) | Fragment Load、GEMM | sm_90a | 1.15x | 1.35x ✓ | shared-memory-staging |
| [wgmma-operand-placement](demos/architecture/wgmma_operand_placement.cu) | GEMM、Attention | sm_90a | 1.05x | 1.07x ✓ | tensor-core-dispatch, matrix-fragment-load |
| [warp-uniform-registers](demos/instruction/warp_uniform_registers.cu) | SM90 WGMMA descriptor/warpgroup index | sm_90a | 1.05x | 1.38x ✓ | index-simplification, register-reuse, wgmma-operand-placement |
| [runtime-fragment-specialization](demos/instruction/runtime_fragment_specialization.cu) | SM90 FP8 1D2D scale promotion | sm_90 | 1.10x | 1.16x ✓ | loop-unroll, scale-hoisting |
| [packed-min](demos/pack/packed_min.cu) | Clip、HardSwish | sm_90 | 1.20x | 1.22x ✓ | packed-add |
| [packed-min-bf16](demos/pack/packed_min_bf16.cu) | Clip、HardSwish | sm_90 | 1.20x | 1.25x ✓ | packed-min |
| [packed-min-xorsign-bf16](demos/pack/packed_min_xorsign_bf16.cu) | Clip、HardSwish | sm_90 | 1.10x | 1.56x ✓ | packed-min-bf16 |
| [symmetric-clamp-f32](demos/instruction/symmetric_clamp_f32.cu) | MegaMoE activation clamp | sm_90 | 1.05x | 2.03x ✓ | packed-min-xorsign-bf16, fused-arithmetic |
| [bf16-direct-fp32-accumulate](demos/instruction/bf16_direct_fp32_accumulate.cu) | SM100 Mega mHC norm accumulation | sm_100a | 1.10x | 待对应GPU | mixed-precision, fused-arithmetic |
| [quartet-hash-reduction](demos/instruction/quartet_hash_reduction.cu) | SM100 swapAB stochastic rounding quartet hash | sm_90 | 1.10x | 1.07x 待分析 | warp-reduction, layout-transform, vectorized-philox-rng |
| [packed-sub](demos/pack/packed_sub.cu) | Sub、Norm 中心化 | sm_90 | 1.20x | 1.45x ✓ | packed-add |
| [packed-mul](demos/pack/packed_mul.cu) | Mul、Dot、RMSNorm | sm_90 | 1.20x | 1.44x ✓ | packed-add |
| [packed-fma](demos/pack/packed_fma.cu) | AXPY、LayerNorm affine、GEMM epilogue | sm_90 | 1.20x | 1.60x ✓ | packed-mul, fused-arithmetic |
| [packed-neg](demos/pack/packed_neg.cu) | RoPE、Sigmoid | sm_90 | 1.10x | 1.23x ✓ | packed-add |
| [packed-abs](demos/pack/packed_abs.cu) | Abs、Quantization amax | sm_90 | 1.10x | 1.25x ✓ | packed-neg |
| [packed-max](demos/pack/packed_max.cu) | ReLU、Clip、Quantization | sm_90 | 1.20x | 1.22x ✓ | packed-min |
| [packed-tanh](demos/pack/packed_tanh.cu) | GELU、Tanh | sm_90 | 1.10x | 1.24x ✓ | packed-add |
| [packed-exp2](demos/pack/packed_exp2.cu) | Softmax、Sigmoid | sm_90 | 1.10x | 1.24x ✓ | packed-tanh |
| [packed-comparison](demos/pack/packed_comparison.cu) | Compare、HardShrink、Mask | sm_90 | 1.10x | 1.70x ✓ | packed-add |
| [packed-int-convert](demos/pack/packed_int_convert.cu) | INT8/INT4 Quantize、Clip | sm_90 | 1.10x | 1.67x ✓ | packed-load-store |
| [packed-atomic](demos/pack/packed_atomic.cu) | Histogram、Scatter Add | sm_90 | 1.10x | 1.96x ✓ | packed-add |
| [packed-math-api](demos/pack/packed_math_api.cu) | Norm、Activation、RoPE；检查是否真正生成硬件 packed 指令 | sm_90 | 1.05x | 1.53x ✓ | packed-tanh |
| [packed-fp32-arithmetic](demos/pack/packed_fp32_arithmetic.cu) | FP32 Add、Mul、AXPY；Blackwell 实验 | sm_100a | 1.20x | 待对应GPU | packed-add |
| [packed-low-fp-extension](demos/pack/packed_low_fp_extension.cu) | Block-scaled Quantize 和 GEMM；列出精确架构，单独验证 | sm_100a | 1.20x | 待对应GPU | packed-fp-convert |
| [packed-add-bf16](demos/pack/packed_add_bf16.cu) | Add、Residual Add | sm_90 | 1.20x | 1.45x ✓ | packed-add |
| [packed-sub-bf16](demos/pack/packed_sub_bf16.cu) | Sub、Norm 中心化 | sm_90 | 1.20x | 1.44x ✓ | packed-sub |
| [packed-mul-bf16](demos/pack/packed_mul_bf16.cu) | Mul、Dot、RMSNorm | sm_90 | 1.20x | 1.43x ✓ | packed-mul |
| [packed-fma-bf16](demos/pack/packed_fma_bf16.cu) | AXPY、LayerNorm affine、GEMM epilogue | sm_90 | 1.20x | 1.58x ✓ | packed-fma |
| [packed-neg-bf16](demos/pack/packed_neg_bf16.cu) | RoPE、Sigmoid | sm_90 | 1.10x | 1.24x ✓ | packed-neg |
| [packed-abs-bf16](demos/pack/packed_abs_bf16.cu) | Abs、Quantization amax | sm_90 | 1.10x | 1.23x ✓ | packed-abs |
| [packed-max-bf16](demos/pack/packed_max_bf16.cu) | ReLU、Clip、Quantization | sm_90 | 1.20x | 1.23x ✓ | packed-max |
| [packed-tanh-bf16](demos/pack/packed_tanh_bf16.cu) | GELU、Tanh | sm_90 | 1.10x | 1.24x ✓ | packed-tanh |
| [packed-exp2-bf16](demos/pack/packed_exp2_bf16.cu) | Softmax、Sigmoid | sm_90 | 1.10x | 1.24x ✓ | packed-exp2 |
| [packed-comparison-bf16](demos/pack/packed_comparison_bf16.cu) | Compare、HardShrink、Mask | sm_90 | 1.10x | 1.70x ✓ | packed-comparison |
| [packed-fp-convert-bf16](demos/pack/packed_fp_convert_bf16.cu) | Cast、FP8 Quantize、Dequantize | sm_90 | 1.10x | 1.68x ✓ | packed-fp-convert |
| [packed-int16-add-u16](demos/pack/packed_int16_add_u16.cu) | INT16 Add、Clamp、ReLU、Mask | sm_90 | 1.10x | 1.69x ✓ | packed-int16-native |
| [packed-int16-min-s16](demos/pack/packed_int16_min_s16.cu) | INT16 Add、Clamp、ReLU、Mask | sm_90 | 1.10x | 1.70x ✓ | packed-int16-native |
| [packed-int16-min-u16](demos/pack/packed_int16_min_u16.cu) | INT16 Add、Clamp、ReLU、Mask | sm_90 | 1.10x | 1.71x ✓ | packed-int16-native |
| [packed-int16-max-s16](demos/pack/packed_int16_max_s16.cu) | INT16 Add、Clamp、ReLU、Mask | sm_90 | 1.10x | 1.70x ✓ | packed-int16-native |
| [packed-int16-max-u16](demos/pack/packed_int16_max_u16.cu) | INT16 Add、Clamp、ReLU、Mask | sm_90 | 1.10x | 1.69x ✓ | packed-int16-native |
| [packed-int-simd-add-x2](demos/pack/packed_int_simd_add_x2.cu) | 整数 Add、Clip、距离、比较 | sm_90 | 1.10x | 1.70x ✓ | packed-int-simd |
| [packed-int-simd-sub-x2](demos/pack/packed_int_simd_sub_x2.cu) | 整数 Add、Clip、距离、比较 | sm_90 | 1.10x | 1.69x ✓ | packed-int-simd |
| [packed-int-simd-sub-x4](demos/pack/packed_int_simd_sub_x4.cu) | 整数 Add、Clip、距离、比较 | sm_90 | 1.10x | 2.57x ✓ | packed-int-simd |
| [packed-int-simd-average-x2](demos/pack/packed_int_simd_average_x2.cu) | 整数 Add、Clip、距离、比较 | sm_90 | 1.10x | 1.69x ✓ | packed-int-simd |
| [packed-int-simd-average-x4](demos/pack/packed_int_simd_average_x4.cu) | 整数 Add、Clip、距离、比较 | sm_90 | 1.10x | 2.58x ✓ | packed-int-simd |
| [packed-int-simd-absdiff-x2](demos/pack/packed_int_simd_absdiff_x2.cu) | 整数 Add、Clip、距离、比较 | sm_90 | 1.10x | 1.65x ✓ | packed-int-simd |
| [packed-int-simd-absdiff-x4](demos/pack/packed_int_simd_absdiff_x4.cu) | 整数 Add、Clip、距离、比较 | sm_90 | 1.10x | 2.60x ✓ | packed-int-simd |
| [packed-int-simd-min-x2](demos/pack/packed_int_simd_min_x2.cu) | 整数 Add、Clip、距离、比较 | sm_90 | 1.10x | 1.71x ✓ | packed-int-simd |
| [packed-int-simd-min-x4](demos/pack/packed_int_simd_min_x4.cu) | 整数 Add、Clip、距离、比较 | sm_90 | 1.10x | 2.55x ✓ | packed-int-simd |
| [packed-int-simd-max-x2](demos/pack/packed_int_simd_max_x2.cu) | 整数 Add、Clip、距离、比较 | sm_90 | 1.10x | 1.70x ✓ | packed-int-simd |
| [packed-int-simd-max-x4](demos/pack/packed_int_simd_max_x4.cu) | 整数 Add、Clip、距离、比较 | sm_90 | 1.10x | 2.50x ✓ | packed-int-simd |
| [packed-int-simd-compare-x2](demos/pack/packed_int_simd_compare_x2.cu) | 整数 Add、Clip、距离、比较 | sm_90 | 1.10x | 1.67x ✓ | packed-int-simd |
| [packed-int-simd-compare-x4](demos/pack/packed_int_simd_compare_x4.cu) | 整数 Add、Clip、距离、比较 | sm_90 | 1.10x | 2.60x ✓ | packed-int-simd |
| [packed-fp32-sub](demos/pack/packed_fp32_sub.cu) | FP32 Add、Mul、AXPY；Blackwell 实验 | sm_100a | 1.20x | 待对应GPU | packed-fp32-arithmetic |
| [packed-fp32-mul](demos/pack/packed_fp32_mul.cu) | FP32 Add、Mul、AXPY；Blackwell 实验 | sm_100a | 1.20x | 待对应GPU | packed-fp32-arithmetic |
| [packed-fp32-fma](demos/pack/packed_fp32_fma.cu) | FP32 Add、Mul、AXPY；Blackwell 实验 | sm_100a | 1.20x | 待对应GPU | packed-fp32-arithmetic |
| [packed-fp8-encode-e4m3](demos/pack/packed_fp8_encode_e4m3.cu) | Cast、FP8 Quantize、Dequantize | sm_90 | 1.10x | 1.68x ✓ | packed-fp-convert |
| [packed-fp8-decode-e4m3](demos/pack/packed_fp8_decode_e4m3.cu) | Cast、FP8 Quantize、Dequantize | sm_90 | 1.10x | 1.70x ✓ | packed-fp-convert |
| [packed-fp8-encode-e5m2](demos/pack/packed_fp8_encode_e5m2.cu) | Cast、FP8 Quantize、Dequantize | sm_90 | 1.10x | 1.70x ✓ | packed-fp-convert |
| [packed-fp8-decode-e5m2](demos/pack/packed_fp8_decode_e5m2.cu) | Cast、FP8 Quantize、Dequantize | sm_90 | 1.10x | 1.69x ✓ | packed-fp-convert |
| [packed-int-convert-u16](demos/pack/packed_int_convert_u16.cu) | INT8/INT4 Quantize、Clip | sm_90 | 1.10x | 1.65x ✓ | packed-int-convert |
| [packed-int-convert-s8](demos/pack/packed_int_convert_s8.cu) | INT8/INT4 Quantize、Clip | sm_90 | 1.10x | 1.87x ✓ | packed-int-convert |
| [packed-int-convert-u8](demos/pack/packed_int_convert_u8.cu) | INT8/INT4 Quantize、Clip | sm_90 | 1.10x | 1.87x ✓ | packed-int-convert |
| [packed-int-convert-s4](demos/pack/packed_int_convert_s4.cu) | INT8/INT4 Quantize、Clip | sm_90 | 1.10x | 1.68x ✓ | packed-int-convert |
| [packed-int-convert-u4](demos/pack/packed_int_convert_u4.cu) | INT8/INT4 Quantize、Clip | sm_90 | 1.10x | 1.68x ✓ | packed-int-convert |
| [packed-int-convert-s2](demos/pack/packed_int_convert_s2.cu) | INT8/INT4 Quantize、Clip | sm_90 | 1.10x | 2.99x ✓ | packed-int-convert |
| [packed-int-convert-u2](demos/pack/packed_int_convert_u2.cu) | INT8/INT4 Quantize、Clip | sm_90 | 1.10x | 2.98x ✓ | packed-int-convert |
| [packed-dp2a-lo](demos/pack/packed_dp2a_lo.cu) | INT8 Dot、量化 GEMV | sm_90 | 1.10x | 1.33x ✓ | packed-int-dot |
| [packed-dp2a-hi](demos/pack/packed_dp2a_hi.cu) | INT8 Dot、量化 GEMV | sm_90 | 1.10x | 1.34x ✓ | packed-int-dot |
| [packed-math-sqrt-bf16](demos/pack/packed_math_sqrt_bf16.cu) | Norm、Activation、RoPE；检查是否真正生成硬件 packed 指令 | sm_90 | 1.05x | 1.52x ✓ | packed-math-api |
| [packed-math-rsqrt-f16](demos/pack/packed_math_rsqrt_f16.cu) | Norm、Activation、RoPE；检查是否真正生成硬件 packed 指令 | sm_90 | 1.05x | 1.53x ✓ | packed-math-api |
| [packed-math-rsqrt-bf16](demos/pack/packed_math_rsqrt_bf16.cu) | Norm、Activation、RoPE；检查是否真正生成硬件 packed 指令 | sm_90 | 1.05x | 1.53x ✓ | packed-math-api |
| [packed-math-rcp-f16](demos/pack/packed_math_rcp_f16.cu) | Norm、Activation、RoPE；检查是否真正生成硬件 packed 指令 | sm_90 | 1.05x | 1.53x ✓ | packed-math-api |
| [packed-math-rcp-bf16](demos/pack/packed_math_rcp_bf16.cu) | Norm、Activation、RoPE；检查是否真正生成硬件 packed 指令 | sm_90 | 1.05x | 1.54x ✓ | packed-math-api |
| [packed-math-ceil-f16](demos/pack/packed_math_ceil_f16.cu) | Norm、Activation、RoPE；检查是否真正生成硬件 packed 指令 | sm_90 | 1.05x | 1.53x ✓ | packed-math-api |
| [packed-math-ceil-bf16](demos/pack/packed_math_ceil_bf16.cu) | Norm、Activation、RoPE；检查是否真正生成硬件 packed 指令 | sm_90 | 1.05x | 1.53x ✓ | packed-math-api |
| [packed-math-floor-f16](demos/pack/packed_math_floor_f16.cu) | Norm、Activation、RoPE；检查是否真正生成硬件 packed 指令 | sm_90 | 1.05x | 1.54x ✓ | packed-math-api |
| [packed-math-floor-bf16](demos/pack/packed_math_floor_bf16.cu) | Norm、Activation、RoPE；检查是否真正生成硬件 packed 指令 | sm_90 | 1.05x | 1.52x ✓ | packed-math-api |
| [packed-math-trunc-f16](demos/pack/packed_math_trunc_f16.cu) | Norm、Activation、RoPE；检查是否真正生成硬件 packed 指令 | sm_90 | 1.05x | 1.53x ✓ | packed-math-api |
| [packed-math-trunc-bf16](demos/pack/packed_math_trunc_bf16.cu) | Norm、Activation、RoPE；检查是否真正生成硬件 packed 指令 | sm_90 | 1.05x | 1.52x ✓ | packed-math-api |
| [packed-math-rint-f16](demos/pack/packed_math_rint_f16.cu) | Norm、Activation、RoPE；检查是否真正生成硬件 packed 指令 | sm_90 | 1.05x | 1.53x ✓ | packed-math-api |
| [packed-math-rint-bf16](demos/pack/packed_math_rint_bf16.cu) | Norm、Activation、RoPE；检查是否真正生成硬件 packed 指令 | sm_90 | 1.05x | 1.53x ✓ | packed-math-api |
| [packed-math-exp-f16](demos/pack/packed_math_exp_f16.cu) | Norm、Activation、RoPE；检查是否真正生成硬件 packed 指令 | sm_90 | 1.05x | 1.50x ✓ | packed-math-api |
| [packed-math-exp-bf16](demos/pack/packed_math_exp_bf16.cu) | Norm、Activation、RoPE；检查是否真正生成硬件 packed 指令 | sm_90 | 1.05x | 1.51x ✓ | packed-math-api |
| [packed-math-exp2-f16](demos/pack/packed_math_exp2_f16.cu) | Norm、Activation、RoPE；检查是否真正生成硬件 packed 指令 | sm_90 | 1.05x | 1.53x ✓ | packed-math-api |
| [packed-math-exp2-bf16](demos/pack/packed_math_exp2_bf16.cu) | Norm、Activation、RoPE；检查是否真正生成硬件 packed 指令 | sm_90 | 1.05x | 1.53x ✓ | packed-math-api |
| [packed-math-exp10-f16](demos/pack/packed_math_exp10_f16.cu) | Norm、Activation、RoPE；检查是否真正生成硬件 packed 指令 | sm_90 | 1.05x | 1.48x ✓ | packed-math-api |
| [packed-math-exp10-bf16](demos/pack/packed_math_exp10_bf16.cu) | Norm、Activation、RoPE；检查是否真正生成硬件 packed 指令 | sm_90 | 1.05x | 1.53x ✓ | packed-math-api |
| [packed-math-log-f16](demos/pack/packed_math_log_f16.cu) | Norm、Activation、RoPE；检查是否真正生成硬件 packed 指令 | sm_90 | 1.05x | 1.53x ✓ | packed-math-api |
| [packed-math-log-bf16](demos/pack/packed_math_log_bf16.cu) | Norm、Activation、RoPE；检查是否真正生成硬件 packed 指令 | sm_90 | 1.05x | 1.53x ✓ | packed-math-api |
| [packed-math-log2-f16](demos/pack/packed_math_log2_f16.cu) | Norm、Activation、RoPE；检查是否真正生成硬件 packed 指令 | sm_90 | 1.05x | 1.54x ✓ | packed-math-api |
| [packed-math-log2-bf16](demos/pack/packed_math_log2_bf16.cu) | Norm、Activation、RoPE；检查是否真正生成硬件 packed 指令 | sm_90 | 1.05x | 1.54x ✓ | packed-math-api |
| [packed-math-log10-f16](demos/pack/packed_math_log10_f16.cu) | Norm、Activation、RoPE；检查是否真正生成硬件 packed 指令 | sm_90 | 1.05x | 1.53x ✓ | packed-math-api |
| [packed-math-log10-bf16](demos/pack/packed_math_log10_bf16.cu) | Norm、Activation、RoPE；检查是否真正生成硬件 packed 指令 | sm_90 | 1.05x | 1.51x ✓ | packed-math-api |
| [packed-math-sin-f16](demos/pack/packed_math_sin_f16.cu) | Norm、Activation、RoPE；检查是否真正生成硬件 packed 指令 | sm_90 | 1.05x | 1.37x ✓ | packed-math-api |
| [packed-math-sin-bf16](demos/pack/packed_math_sin_bf16.cu) | Norm、Activation、RoPE；检查是否真正生成硬件 packed 指令 | sm_90 | 1.05x | 1.25x ✓ | packed-math-api |
| [packed-math-cos-f16](demos/pack/packed_math_cos_f16.cu) | Norm、Activation、RoPE；检查是否真正生成硬件 packed 指令 | sm_90 | 1.05x | 1.33x ✓ | packed-math-api |
| [packed-math-cos-bf16](demos/pack/packed_math_cos_bf16.cu) | Norm、Activation、RoPE；检查是否真正生成硬件 packed 指令 | sm_90 | 1.05x | 1.24x ✓ | packed-math-api |
| [packed-math-div-f16](demos/pack/packed_math_div_f16.cu) | Norm、Activation、RoPE；检查是否真正生成硬件 packed 指令 | sm_90 | 1.05x | 1.50x ✓ | packed-math-api |
| [packed-math-div-bf16](demos/pack/packed_math_div_bf16.cu) | Norm、Activation、RoPE；检查是否真正生成硬件 packed 指令 | sm_90 | 1.05x | 1.50x ✓ | packed-math-api |
| [packed-add-sat-f16](demos/pack/packed_add_sat_f16.cu) | Add、Residual Add | sm_90 | 1.10x | 1.54x ✓ | packed-add |
| [packed-sub-sat-f16](demos/pack/packed_sub_sat_f16.cu) | Sub、Norm 中心化 | sm_90 | 1.10x | 1.55x ✓ | packed-sub |
| [packed-mul-sat-f16](demos/pack/packed_mul_sat_f16.cu) | Mul、Dot、RMSNorm | sm_90 | 1.10x | 1.55x ✓ | packed-mul |
| [packed-fma-sat-f16](demos/pack/packed_fma_sat_f16.cu) | AXPY、LayerNorm affine、GEMM epilogue | sm_90 | 1.10x | 1.61x ✓ | packed-fma |
| [packed-fma-relu-f16](demos/pack/packed_fma_relu_f16.cu) | AXPY、LayerNorm affine、GEMM epilogue | sm_90 | 1.10x | 1.61x ✓ | packed-fma |
| [packed-fma-relu-bf16](demos/pack/packed_fma_relu_bf16.cu) | AXPY、LayerNorm affine、GEMM epilogue | sm_90 | 1.10x | 1.61x ✓ | packed-fma-bf16 |
| [packed-min-nan-f16](demos/pack/packed_min_nan_f16.cu) | Clip、HardSwish | sm_90 | 1.10x | 1.56x ✓ | packed-min |
| [packed-min-nan-bf16](demos/pack/packed_min_nan_bf16.cu) | Clip、HardSwish | sm_90 | 1.10x | 1.55x ✓ | packed-min-bf16 |
| [packed-max-nan-f16](demos/pack/packed_max_nan_f16.cu) | ReLU、Clip、Quantization | sm_90 | 1.10x | 1.55x ✓ | packed-max |
| [packed-max-nan-bf16](demos/pack/packed_max_nan_bf16.cu) | ReLU、Clip、Quantization | sm_90 | 1.10x | 1.54x ✓ | packed-max-bf16 |
| [packed-min-xorsign-f16](demos/pack/packed_min_xorsign_f16.cu) | Clip、HardSwish | sm_90 | 1.10x | 1.56x ✓ | packed-min |
| [packed-max-xorsign-f16](demos/pack/packed_max_xorsign_f16.cu) | ReLU、Clip、Quantization | sm_90 | 1.10x | 1.56x ✓ | packed-max |
| [packed-max-xorsign-bf16](demos/pack/packed_max_xorsign_bf16.cu) | ReLU、Clip、Quantization | sm_90 | 1.10x | 1.54x ✓ | packed-max-bf16 |
| [packed-setp-f16](demos/pack/packed_setp_f16.cu) | Compare、HardShrink、Mask | sm_90 | 1.05x | 1.68x ✓ | packed-comparison |
| [packed-fma-oob-f16](demos/pack/packed_fma_oob_f16.cu) | AXPY、LayerNorm affine、GEMM epilogue | sm_90 | 1.05x | 1.60x ✓ | packed-fma |
| [packed-fma-oob-relu-f16](demos/pack/packed_fma_oob_relu_f16.cu) | AXPY、LayerNorm affine、GEMM epilogue | sm_90 | 1.05x | 1.62x ✓ | packed-fma |
| [packed-setp-bf16](demos/pack/packed_setp_bf16.cu) | Compare、HardShrink、Mask | sm_90 | 1.05x | 1.70x ✓ | packed-comparison-bf16 |
| [packed-fma-oob-bf16](demos/pack/packed_fma_oob_bf16.cu) | AXPY、LayerNorm affine、GEMM epilogue | sm_90 | 1.05x | 1.60x ✓ | packed-fma-bf16 |
| [packed-fma-oob-relu-bf16](demos/pack/packed_fma_oob_relu_bf16.cu) | AXPY、LayerNorm affine、GEMM epilogue | sm_90 | 1.05x | 1.61x ✓ | packed-fma-bf16 |
| [packed-atomic-bf16](demos/pack/packed_atomic_bf16.cu) | Histogram、Scatter Add | sm_90 | 1.05x | 1.99x ✓ | packed-atomic |
| [packed-atomic-float2](demos/pack/packed_atomic_float2.cu) | Histogram、Scatter Add | sm_90 | 1.05x | 1.56x ✓ | packed-atomic |
| [packed-atomic-float4](demos/pack/packed_atomic_float4.cu) | Histogram、Scatter Add | sm_90 | 1.05x | 2.63x ✓ | packed-atomic |
| [packed-int16-min-relu](demos/pack/packed_int16_min_relu.cu) | INT16 Add、Clamp、ReLU、Mask | sm_90 | 1.10x | 1.70x ✓ | packed-int16-native |
| [packed-int16-max-relu](demos/pack/packed_int16_max_relu.cu) | INT16 Add、Clamp、ReLU、Mask | sm_90 | 1.10x | 1.71x ✓ | packed-int16-native |
| [packed-fp6-encode-e2m3](demos/pack/packed_fp6_encode_e2m3.cu) | Block-scaled Quantize 和 GEMM；列出精确架构，单独验证 | sm_100a | 1.10x | 待对应GPU | packed-low-fp-extension |
| [packed-fp6-decode-e2m3](demos/pack/packed_fp6_decode_e2m3.cu) | Block-scaled Quantize 和 GEMM；列出精确架构，单独验证 | sm_100a | 1.10x | 待对应GPU | packed-low-fp-extension |
| [packed-fp6-encode-e3m2](demos/pack/packed_fp6_encode_e3m2.cu) | Block-scaled Quantize 和 GEMM；列出精确架构，单独验证 | sm_100a | 1.10x | 待对应GPU | packed-low-fp-extension |
| [packed-fp6-decode-e3m2](demos/pack/packed_fp6_decode_e3m2.cu) | Block-scaled Quantize 和 GEMM；列出精确架构，单独验证 | sm_100a | 1.10x | 待对应GPU | packed-low-fp-extension |
| [packed-e8m0-encode](demos/pack/packed_e8m0_encode.cu) | Block-scaled Quantize 和 GEMM；列出精确架构，单独验证 | sm_100a | 1.10x | 待对应GPU | packed-low-fp-extension |
| [packed-e8m0-decode](demos/pack/packed_e8m0_decode.cu) | Block-scaled Quantize 和 GEMM；列出精确架构，单独验证 | sm_100a | 1.10x | 待对应GPU | packed-low-fp-extension |
| [packed-rs-fp4-x4](demos/pack/packed_rs_fp4_x4.cu) | Block-scaled Quantize 和 GEMM；列出精确架构，单独验证 | sm_100a | 1.05x | 待对应GPU | packed-low-fp-extension |
| [packed-rs-fp6-e2m3-x4](demos/pack/packed_rs_fp6_e2m3_x4.cu) | Block-scaled Quantize 和 GEMM；列出精确架构，单独验证 | sm_100a | 1.05x | 待对应GPU | packed-low-fp-extension |
| [packed-rs-fp6-e3m2-x4](demos/pack/packed_rs_fp6_e3m2_x4.cu) | Block-scaled Quantize 和 GEMM；列出精确架构，单独验证 | sm_100a | 1.05x | 待对应GPU | packed-low-fp-extension |
| [packed-rs-fp8-e4m3-x4](demos/pack/packed_rs_fp8_e4m3_x4.cu) | Block-scaled Quantize 和 GEMM；列出精确架构，单独验证 | sm_100a | 1.05x | 待对应GPU | packed-low-fp-extension |
| [packed-rs-fp8-e5m2-x4](demos/pack/packed_rs_fp8_e5m2_x4.cu) | Block-scaled Quantize 和 GEMM；列出精确架构，单独验证 | sm_100a | 1.05x | 待对应GPU | packed-low-fp-extension |
| [packed-fp4-software-decode](demos/pack/packed_fp4_software_decode.cu) | H20 W4A8 MoE | sm_90 | 1.20x | 2.65x ✓ | packed-data-movement, packed-fp-convert, quantized-representation |
| [packed-fp4-transpose](demos/pack/packed_fp4_transpose.cu) | FP4 weight layout transpose | sm_90 | 1.30x | 2.83x ✓ | packed-data-movement, layout-transform |
| [packed-clamp-count](demos/instruction/packed_clamp_count.cu) | CastToFP8WithClamp epilogue | sm_90 | 1.10x | 1.15x ✓ | packed-predicate, packed-max-bf16 |
| [bf16-domain-quantization](demos/pack/bf16_domain_quantization.cu) | SM100 epilogue BF16 to E4M3 | sm_90 | 1.10x | 1.38x ✓ | packed-max-bf16, packed-mul-bf16, power-of-two-scale-selection |
| [packed-rs-bf16-x2](demos/pack/packed_rs_bf16_x2.cu) | SM100 StochasticRoundToBF16 epilogue | sm_100a | 1.10x | 待对应GPU | packed-convert, quartet-hash-reduction |
| [thread-tiling](demos/parallel/thread_tiling.cu) | GEMM | sm_90 | 1.10x | 1.83x ✓ | cta-tiling |
| [warp-mma-tiling](demos/parallel/warp_mma_tiling.cu) | GEMM、Attention | sm_90 | 1.30x | 1.64x ✓ | tensor-core-dispatch |
| [warp-swizzle](demos/parallel/warp_swizzle.cu) | GEMM | sm_90 | 1.03x | 1.05x ✓ | warp-mma-tiling |
| [subwarp-mapping](demos/parallel/subwarp_mapping.cu) | GEMV、短行 Reduce | sm_90 | 1.40x | 3.52x ✓ | warp-reduction |
| [work-partition](demos/parallel/work_partition.cu) | Attention、GEMV | sm_90 | 1.40x | 2.48x ✓ | hierarchical-reduction |
| [fine-grained-tiling](demos/parallel/fine_grained_tiling.cu) | Attention | sm_90 | 1.05x | 1.17x ✓ | cta-tiling |
| [online-reduction](demos/parallel/online_reduction.cu) | Softmax、Attention | sm_90 | 1.05x | 1.30x ✓ | warp-reduction, special-function |
| [persistent-scheduling](demos/pipeline/persistent_scheduling.cu) | GEMM tile scheduler、长短序列任务 | sm_90 | 1.20x | 3.45x ✓ | thread-coarsening |
| [runtime-task-balancing](demos/parallel/runtime_task_balancing.cu) | 动态 Decode Attention | sm_90 | 1.50x | 12.68x ✓ | work-partition, persistent-scheduling |
| [last-cta-finalization](demos/parallel/last_cta_finalization.cu) | Split-K、Top-K | sm_90 | 1.10x | 1.13x ✓ | work-partition, kernel-fusion |
| [parallel-prefix-lookup](demos/parallel/parallel_prefix_lookup.cu) | RoPE ragged request lookup | sm_90 | 1.05x | 1.41x ✓ | subwarp-mapping, index-simplification |
| [sample-verified-topk](demos/parallel/sample_verified_topk.cu) | Filtered Top-K | sm_90 | 1.10x | 1.28x ✓ | hierarchical-reduction, atomic-contention |
| [hierarchical-topk-merge](demos/parallel/hierarchical_topk_merge.cu) | Sampler、Top-K | sm_90 | 1.20x | 1.21x ✓ | work-partition, hierarchical-reduction |
| [radix-histogram-select](demos/parallel/radix_histogram_select.cu) | Filtered Top-K | sm_90 | 1.05x | 1.16x ✓ | atomic-contention, packed-data-movement |
| [warp-integer-reduction](demos/parallel/warp_integer_reduction.cu) | Top-K histogram rank | sm_90 | 1.20x | 2.28x ✓ | warp-reduction |
| [warp-ballot-rank](demos/parallel/warp_ballot_rank.cu) | Filtered Top-K 小边界 | sm_90 | 1.05x | 1.73x ✓ | packed-predicate, hierarchical-topk-merge |
| [symmetric-tile-pruning](demos/parallel/symmetric_tile_pruning.cu) | Batched SYRK | sm_90 | 1.25x | 1.92x ✓ | tensor-core-dispatch, cta-tiling |
| [wave-aware-tiling](demos/parallel/wave_aware_tiling.cu) | GEMM config heuristic | sm_90 | 1.15x | 1.28x ✓ | cta-tiling, persistent-scheduling |
| [warp-window-group-lookup](demos/parallel/warp_window_group_lookup.cu) | SM90 masked grouped GEMM | sm_90 | 1.30x | 4.45x ✓ | parallel-prefix-scan, parallel-prefix-lookup, runtime-task-balancing |
| [selective-synchronization](demos/pipeline/selective_synchronization.cu) | Producer/Consumer、双缓冲 | sm_90 | 1.20x | 1.68x ✓ | warp-reduction |
| [resident-grid-barrier](demos/parallel/resident_grid_barrier.cu) | Persistent MegaMoE grid sync | sm_90 | 1.30x | 1.61x ✓ | persistent-scheduling, selective-synchronization, last-cta-finalization |
| [reduction-locality-layout](demos/parallel/reduction_locality_layout.cu) | SM90 H32 MQA logits epilogue | sm_90 | 1.05x | 1.05x ✓ | layout-transform, warp-reduction, subwarp-mapping |
| [parallel-merge-path](demos/parallel/parallel_merge_path.cu) | SM100 sparse MQA metadata | sm_90 | 1.50x | 3.58x ✓ | parallel-prefix-scan, parallel-prefix-lookup |
| [persistent-query-reuse](demos/pipeline/persistent_query_reuse.cu) | Paged MQA logits Q/KV独立生命周期 | sm_90 | 1.05x | 2.93x ✓ | persistent-scheduling, register-reuse, indirect-tile-load |
| [paired-query-kv-union](demos/parallel/paired_query_kv_union.cu) | SM100 sparse MQA shared KV metadata | sm_90 | 1.15x | 1.16x ✓ | indirect-tile-load, persistent-query-reuse, parallel-merge-path |
| [smem-double-buffer](demos/pipeline/smem_double_buffer.cu) | GEMM | sm_90 | 1.05x | 1.06x ✓ | software-prefetch, shared-memory-staging |
| [register-double-buffer](demos/pipeline/register_double_buffer.cu) | GEMM | sm_90 | 1.05x | 1.08x ✓ | software-prefetch |
| [async-copy](demos/pipeline/async_copy.cu) | Tile Copy、GEMM | sm_90 | 1.05x | 1.47x ✓ | shared-memory-staging |
| [multistage-pipeline](demos/pipeline/multistage_pipeline.cu) | GEMM、Attention | sm_90 | 1.05x | 1.10x ✓ | async-copy, smem-double-buffer |
| [async-granularity](demos/pipeline/async_granularity.cu) | Async Copy、流水线 | sm_90 | 1.10x | 1.47x ✓ | async-copy |
| [tma-load](demos/architecture/tma_load.cu) | Tile Copy、GEMM、Attention | sm_90a | 1.05x | 1.15x ✓ | async-copy |
| [warp-specialization](demos/pipeline/warp_specialization.cu) | GEMM、Attention | sm_90 | 1.10x | 1.27x ✓ | tma-load, multistage-pipeline |
| [register-budget](demos/pipeline/register_budget.cu) | Warp-specialized GEMM | sm_90a | 1.05x | 1.16x ✓ | register-reuse, warp-specialization |
| [runtime-grid-trimming](demos/pipeline/runtime_grid_trimming.cu) | Decode task assignment | sm_90 | 1.50x | 1.92x ✓ | vector-tail-predication, runtime-task-balancing |
| [programmatic-dependent-launch](demos/pipeline/programmatic_dependent_launch.cu) | Fused MoE、iHC、AllReduce | sm_90 | 1.25x | 1.94x ✓ | selective-synchronization, kernel-fusion |
| [tma-store](demos/architecture/tma_store.cu) | GEMM/Attention epilogue | sm_90a | 1.05x | 1.06x ✓ | tma-load |
| [wgmma-async-overlap](demos/architecture/wgmma_async_overlap.cu) | GEMM、FA3 | sm_90a | 1.15x | 1.33x ✓ | wgmma-operand-placement, multistage-pipeline |
| [tma-store-overlap](demos/pipeline/tma_store_overlap.cu) | Persistent GEMM epilogue | sm_90a | 1.10x | 1.32x ✓ | tma-store, wgmma-async-overlap |
| [global-activation-ring](demos/pipeline/global_activation_ring.cu) | SM90 MegaMoE ring activation pool | sm_90 | 1.15x | 1.28x ✓ | persistent-scheduling, smem-storage-reuse, kernel-fusion |
| [peer-compute-overlap](demos/pipeline/peer_compute_overlap.cu) | SM90 MoE Down GEMM + Combine Send | sm_90 × 2 GPU | 1.15x | 1.97x ✓ | peer-indexed-load, runtime-task-balancing |
| [async-copy-zero-fill](demos/pipeline/async_copy_zero_fill.cu) | Sparse MQA KV partial token | sm_90 | 1.15x | 1.86x ✓ | async-copy, vector-tail-predication |
| [ring-phase-tracking](demos/pipeline/ring_phase_tracking.cu) | Sparse MQA/Mega mHC RingPipeline | sm_90 | 1.10x | 1.36x ✓ | multistage-pipeline, index-simplification |
| [contiguous-kv-fastpath](demos/pipeline/contiguous_kv_fastpath.cu) | SM100 sparse MQA contiguous KV split | sm_90a | 1.10x | 1.14x ✓ | tma-load, async-copy, indirect-tile-load |
| [grid-tag-counter-reset](demos/pipeline/grid_tag_counter_reset.cu) | CastToFP8WithClamp init/finalize | sm_90 | 1.10x | 1.21x ✓ | resident-grid-barrier, warp-integer-reduction |
| [cached-readiness-mask](demos/pipeline/cached_readiness_mask.cu) | MegaMoE L2KBlockDependency | sm_90 | 1.10x | 4.25x ✓ | global-activation-ring, selective-synchronization |
| [block-scaled-mma](demos/architecture/block_scaled_mma.cu) | FP4 GEMM，SM120 需对应硬件验证 | sm_120a | 1.50x | 待对应GPU | tensor-core-dispatch, packed-low-fp-extension |
| [cluster-distributed-reduction](demos/architecture/cluster_distributed_reduction.cu) | Top-K histogram、iHC、RMSNorm | sm_90 | 1.10x | 1.28x ✓ | hierarchical-reduction, selective-synchronization |
| [compensated-bf16-gemm](demos/architecture/compensated_bf16_gemm.cu) | Router GEMM、iHC | sm_90 | 1.50x | 1.67x ✓ | mixed-precision, tensor-core-dispatch |
| [device-tma-descriptor](demos/architecture/device_tma_descriptor.cu) | Ragged Attention、Grouped GEMM | sm_90a | 2.00x | 7.39x ✓ | tma-load, selective-synchronization |
| [grid-constant-parameters](demos/architecture/grid_constant_parameters.cu) | TMA descriptor、Attention 参数结构 | sm_90 | 1.15x | 24.27x ✓ | register-reuse, tma-load |
| [nvlink-multimem-reduce](demos/architecture/nvlink_multimem_reduce.cu) | TP AllReduce + RMSNorm | sm_90 × 8 GPU | 1.10x | 1.41x ✓ | packed-add-bf16, kernel-fusion |
| [nvlink-two-shot-allreduce](demos/architecture/nvlink_two_shot_allreduce.cu) | TP AllReduce | sm_90 × 4 GPU | 1.20x | 1.22x ✓ | work-partition, nvlink-multimem-reduce |
| [lamport-data-readiness](demos/architecture/lamport_data_readiness.cu) | Low-latency P2P AllReduce | sm_90 × 2 GPU | 1.10x | 1.16x ✓ | selective-synchronization, programmatic-dependent-launch |
| [tma-reduce-add](demos/architecture/tma_reduce_add.cu) | K-grouped GEMM、batched accumulation | sm_90a | 1.30x | 1.43x ✓ | tma-store, atomic-contention |
| [matrix-fragment-store](demos/architecture/matrix_fragment_store.cu) | WGMMA BF16 epilogue | sm_90a | 1.15x | 1.24x ✓ | matrix-fragment-load, tma-store |
| [tma-cluster-multicast](demos/architecture/tma_cluster_multicast.cu) | SM90 GEMM A/B multicast | sm_90a | 1.10x | 0.98x 待分析 | tma-load, cluster-distributed-reduction |
| [tma-descriptor-prefetch](demos/architecture/tma_descriptor_prefetch.cu) | Grouped GEMM / Attention | sm_90a | 1.05x | 1.15x ✓ | tma-load, software-prefetch |
| [relaxed-cluster-barrier](demos/architecture/relaxed_cluster_barrier.cu) | Hopper GEMM cluster init/sync | sm_90a | 1.05x | 5.93x ✓ | selective-synchronization, cluster-distributed-reduction |
| [tf32-tensor-core-dispatch](demos/architecture/tf32_tensor_core_dispatch.cu) | SM90 TF32 HC prenorm GEMM | sm_90 | 1.30x | 2.98x ✓ | tensor-core-dispatch, mixed-precision |
| [warp-counted-mbarrier](demos/architecture/warp_counted_mbarrier.cu) | SM100 sparse MQA producer/consumer barriers | sm_90a | 1.10x | 5.78x ✓ | async-granularity, selective-synchronization |
| [async-cluster-store](demos/architecture/async_cluster_store.cu) | SM100 MegaMoE/L2 task exchange and Newton-Schulz | sm_90a | 1.10x | 1.46x ✓ | cluster-distributed-reduction, async-granularity |
| [wgmma-scaled-accumulator-pipeline](demos/architecture/wgmma_scaled_accumulator_pipeline.cu) | SM90 MXFP8 grouped GEMM PR #362 | sm_90a | 1.15x | 0.97x 待分析 | wgmma-async-overlap, scale-hoisting, register-double-buffer |
| [warp-fp32-native-max](demos/architecture/warp_fp32_native_max.cu) | SM100 MegaGate score TopK | sm_100a | 1.15x | 待对应GPU | warp-reduction, warp-integer-reduction |
| [shared-bulk-zero](demos/architecture/shared_bulk_zero.cu) | SM100 MegaMoE dispatch cache init | sm_100a | 1.15x | 待对应GPU | shared-memory-staging, vectorized-load-store |
| [tma-gather4](demos/architecture/tma_gather4.cu) | SM100 paged MQA KV scale pages | sm_100a | 1.10x | 待对应GPU | tma-load, indirect-tile-load |
| [tmem-wide-load](demos/architecture/tmem_wide_load.cu) | SM100 GEMM/MQA TMEM epilogue | sm_100a | 1.15x | 待对应GPU | register-reuse, matrix-fragment-load |
| [tcgen05-two-cta-umma](demos/architecture/tcgen05_two_cta_umma.cu) | SM100 BF16/FP8 2-SM GEMM | sm_100a | 1.10x | 待对应GPU | tensor-core-dispatch, tmem-wide-load, cluster-distributed-reduction |
| [wgmma-swap-ab-skinny](demos/architecture/wgmma_swap_ab_skinny.cu) | SM90 FP8 masked GEMM swapAB PR #192 | sm_90a | 1.50x | 3.94x ✓ | warp-mma-tiling, wgmma-operand-placement, layout-transform |
| [nvlink-alternating-barrier](demos/architecture/nvlink_alternating_barrier.cu) | DeepGEMM MegaMoE NVLink barrier | sm_90 × 2 GPU | 1.30x | 5.44x ✓ | resident-grid-barrier, lamport-data-readiness |
