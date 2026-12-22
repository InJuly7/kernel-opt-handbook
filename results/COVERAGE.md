# 课程覆盖审计

原始策略 52 个，Pack 子项 22 个，hpc-ops 扩展实验 26 个，DeepGEMM 扩展实验 49 个。独立 CUDA 源文件 260 个，共 260 个实验配置。

| 范围 | 总数 | 达到预测 | 等待架构 | 等待多卡 | 其余待验证 |
|---|---:|---:|---:|---:|---:|
| 原始策略 | 52 | 51 | 1 | 0 | 0 |
| Pack 子项 | 22 | 20 | 2 | 0 | 0 |
| hpc-ops 扩展 | 26 | 26 | 0 | 0 | 0 |
| DeepGEMM 扩展 | 49 | 39 | 7 | 0 | 3 |
| 所有独立实验 | 260 | 233 | 24 | 0 | 3 |
| Hopper 单卡实验 | 230 | 227 | 0 | 0 | 3 |
| Hopper 多卡实验 | 6 | 6 | 0 | 0 | 0 |

Hopper 单卡已具备双份源级 NCU 数据：230/230。
Hopper 多卡已具备两组 NCU 数据（kernel 或 application-range）：6/6。

## 硬件与验证未决项

- [block-scaled-mma](../kernels/architecture/block_scaled_mma.cu) — sm_120a，等待架构
- [packed-fp32-arithmetic](../kernels/pack/packed_fp32_arithmetic.cu) — sm_100a，等待架构
- [packed-low-fp-extension](../kernels/pack/packed_low_fp_extension.cu) — sm_100a，等待架构
- [packed-fp32-sub](../kernels/pack/packed_fp32_sub.cu) — sm_100a，等待架构
- [packed-fp32-mul](../kernels/pack/packed_fp32_mul.cu) — sm_100a，等待架构
- [packed-fp32-fma](../kernels/pack/packed_fp32_fma.cu) — sm_100a，等待架构
- [packed-fp6-encode-e2m3](../kernels/pack/packed_fp6_encode_e2m3.cu) — sm_100a，等待架构
- [packed-fp6-decode-e2m3](../kernels/pack/packed_fp6_decode_e2m3.cu) — sm_100a，等待架构
- [packed-fp6-encode-e3m2](../kernels/pack/packed_fp6_encode_e3m2.cu) — sm_100a，等待架构
- [packed-fp6-decode-e3m2](../kernels/pack/packed_fp6_decode_e3m2.cu) — sm_100a，等待架构
- [packed-e8m0-encode](../kernels/pack/packed_e8m0_encode.cu) — sm_100a，等待架构
- [packed-e8m0-decode](../kernels/pack/packed_e8m0_decode.cu) — sm_100a，等待架构
- [packed-rs-fp4-x4](../kernels/pack/packed_rs_fp4_x4.cu) — sm_100a，等待架构
- [packed-rs-fp6-e2m3-x4](../kernels/pack/packed_rs_fp6_e2m3_x4.cu) — sm_100a，等待架构
- [packed-rs-fp6-e3m2-x4](../kernels/pack/packed_rs_fp6_e3m2_x4.cu) — sm_100a，等待架构
- [packed-rs-fp8-e4m3-x4](../kernels/pack/packed_rs_fp8_e4m3_x4.cu) — sm_100a，等待架构
- [packed-rs-fp8-e5m2-x4](../kernels/pack/packed_rs_fp8_e5m2_x4.cu) — sm_100a，等待架构
- [tma-cluster-multicast](../kernels/architecture/tma_cluster_multicast.cu) — sm_90a，待分析
- [wgmma-scaled-accumulator-pipeline](../kernels/architecture/wgmma_scaled_accumulator_pipeline.cu) — sm_90a，待分析
- [warp-fp32-native-max](../kernels/architecture/warp_fp32_native_max.cu) — sm_100a，等待架构
- [bf16-direct-fp32-accumulate](../kernels/instruction/bf16_direct_fp32_accumulate.cu) — sm_100a，等待架构
- [shared-bulk-zero](../kernels/architecture/shared_bulk_zero.cu) — sm_100a，等待架构
- [tma-gather4](../kernels/architecture/tma_gather4.cu) — sm_100a，等待架构
- [tmem-wide-load](../kernels/architecture/tmem_wide_load.cu) — sm_100a，等待架构
- [tcgen05-two-cta-umma](../kernels/architecture/tcgen05_two_cta_umma.cu) — sm_100a，等待架构
- [quartet-hash-reduction](../kernels/instruction/quartet_hash_reduction.cu) — sm_90，待分析
- [packed-rs-bf16-x2](../kernels/pack/packed_rs_bf16_x2.cu) — sm_100a，等待架构

## 初始策略逐项覆盖

| 策略 ID | 状态 |
|---|---|
| [coalesced-access](../kernels/memory/coalesced_access.cu) | 达到预测 |
| [vectorized-load-store](../kernels/memory/vectorized_load_store.cu) | 达到预测 |
| [shared-memory-staging](../kernels/memory/shared_memory_staging.cu) | 达到预测 |
| [smem-padding](../kernels/memory/smem_padding.cu) | 达到预测 |
| [smem-swizzle](../kernels/memory/smem_swizzle.cu) | 达到预测 |
| [layout-transform](../kernels/memory/layout_transform.cu) | 达到预测 |
| [block-swizzle](../kernels/memory/block_swizzle.cu) | 达到预测 |
| [cache-policy](../kernels/memory/cache_policy.cu) | 达到预测 |
| [smem-storage-reuse](../kernels/memory/smem_storage_reuse.cu) | 达到预测 |
| [collective-store](../kernels/memory/collective_store.cu) | 达到预测 |
| [vector-tail-predication](../kernels/memory/vector_tail_predication.cu) | 达到预测 |
| [packed-arithmetic](../LEARNING_ORDER.md) | 达到预测 |
| [packed-convert](../LEARNING_ORDER.md) | 达到预测 |
| [packed-predicate](../kernels/instruction/packed_predicate.cu) | 达到预测 |
| [fused-arithmetic](../kernels/instruction/fused_arithmetic.cu) | 达到预测 |
| [loop-unroll](../kernels/instruction/loop_unroll.cu) | 达到预测 |
| [instruction-level-parallelism](../kernels/instruction/instruction_level_parallelism.cu) | 达到预测 |
| [register-reuse](../kernels/instruction/register_reuse.cu) | 达到预测 |
| [index-simplification](../kernels/instruction/index_simplification.cu) | 达到预测 |
| [special-function](../kernels/instruction/special_function.cu) | 达到预测 |
| [mixed-precision](../kernels/instruction/mixed_precision.cu) | 达到预测 |
| [quantized-representation](../kernels/instruction/quantized_representation.cu) | 达到预测 |
| [thread-coarsening](../kernels/parallel/thread_coarsening.cu) | 达到预测 |
| [cta-tiling](../kernels/parallel/cta_tiling.cu) | 达到预测 |
| [thread-tiling](../kernels/parallel/thread_tiling.cu) | 达到预测 |
| [warp-mma-tiling](../kernels/parallel/warp_mma_tiling.cu) | 达到预测 |
| [warp-swizzle](../kernels/parallel/warp_swizzle.cu) | 达到预测 |
| [warp-reduction](../kernels/parallel/warp_reduction.cu) | 达到预测 |
| [hierarchical-reduction](../kernels/parallel/hierarchical_reduction.cu) | 达到预测 |
| [subwarp-mapping](../kernels/parallel/subwarp_mapping.cu) | 达到预测 |
| [work-partition](../kernels/parallel/work_partition.cu) | 达到预测 |
| [fine-grained-tiling](../kernels/parallel/fine_grained_tiling.cu) | 达到预测 |
| [online-reduction](../kernels/parallel/online_reduction.cu) | 达到预测 |
| [kernel-fusion](../kernels/parallel/kernel_fusion.cu) | 达到预测 |
| [atomic-contention](../kernels/parallel/atomic_contention.cu) | 达到预测 |
| [software-prefetch](../kernels/pipeline/software_prefetch.cu) | 达到预测 |
| [smem-double-buffer](../kernels/pipeline/smem_double_buffer.cu) | 达到预测 |
| [register-double-buffer](../kernels/pipeline/register_double_buffer.cu) | 达到预测 |
| [async-copy](../kernels/pipeline/async_copy.cu) | 达到预测 |
| [multistage-pipeline](../kernels/pipeline/multistage_pipeline.cu) | 达到预测 |
| [async-granularity](../kernels/pipeline/async_granularity.cu) | 达到预测 |
| [warp-specialization](../kernels/pipeline/warp_specialization.cu) | 达到预测 |
| [selective-synchronization](../kernels/pipeline/selective_synchronization.cu) | 达到预测 |
| [register-budget](../kernels/pipeline/register_budget.cu) | 达到预测 |
| [persistent-scheduling](../kernels/pipeline/persistent_scheduling.cu) | 达到预测 |
| [tensor-core-dispatch](../kernels/architecture/tensor_core_dispatch.cu) | 达到预测 |
| [matrix-fragment-load](../kernels/architecture/matrix_fragment_load.cu) | 达到预测 |
| [tma-load](../kernels/architecture/tma_load.cu) | 达到预测 |
| [tma-store](../kernels/architecture/tma_store.cu) | 达到预测 |
| [wgmma-operand-placement](../kernels/architecture/wgmma_operand_placement.cu) | 达到预测 |
| [wgmma-async-overlap](../kernels/architecture/wgmma_async_overlap.cu) | 达到预测 |
| [block-scaled-mma](../kernels/architecture/block_scaled_mma.cu) | 等待架构 |
| [packed-load-store](../kernels/pack/packed_load_store.cu) | 达到预测 |
| [packed-add](../kernels/pack/packed_add.cu) | 达到预测 |
| [packed-sub](../kernels/pack/packed_sub.cu) | 达到预测 |
| [packed-mul](../kernels/pack/packed_mul.cu) | 达到预测 |
| [packed-fma](../kernels/pack/packed_fma.cu) | 达到预测 |
| [packed-neg](../kernels/pack/packed_neg.cu) | 达到预测 |
| [packed-abs](../kernels/pack/packed_abs.cu) | 达到预测 |
| [packed-min](../kernels/pack/packed_min.cu) | 达到预测 |
| [packed-max](../kernels/pack/packed_max.cu) | 达到预测 |
| [packed-tanh](../kernels/pack/packed_tanh.cu) | 达到预测 |
| [packed-exp2](../kernels/pack/packed_exp2.cu) | 达到预测 |
| [packed-comparison](../kernels/pack/packed_comparison.cu) | 达到预测 |
| [packed-fp-convert](../kernels/pack/packed_fp_convert.cu) | 达到预测 |
| [packed-int-convert](../kernels/pack/packed_int_convert.cu) | 达到预测 |
| [packed-int16-native](../kernels/pack/packed_int16_native.cu) | 达到预测 |
| [packed-int-simd](../kernels/pack/packed_int_simd.cu) | 达到预测 |
| [packed-int-dot](../kernels/pack/packed_int_dot.cu) | 达到预测 |
| [packed-data-movement](../kernels/pack/packed_data_movement.cu) | 达到预测 |
| [packed-atomic](../kernels/pack/packed_atomic.cu) | 达到预测 |
| [packed-math-api](../kernels/pack/packed_math_api.cu) | 达到预测 |
| [packed-fp32-arithmetic](../kernels/pack/packed_fp32_arithmetic.cu) | 等待架构 |
| [packed-low-fp-extension](../kernels/pack/packed_low_fp_extension.cu) | 等待架构 |
| [runtime-task-balancing](../kernels/parallel/runtime_task_balancing.cu) | 达到预测 |
| [sparse-tile-elision](../kernels/parallel/sparse_tile_elision.cu) | 达到预测 |
| [indirect-tile-load](../kernels/memory/indirect_tile_load.cu) | 达到预测 |
| [contiguous-range-reservation](../kernels/parallel/contiguous_range_reservation.cu) | 达到预测 |
| [last-cta-finalization](../kernels/parallel/last_cta_finalization.cu) | 达到预测 |
| [runtime-grid-trimming](../kernels/pipeline/runtime_grid_trimming.cu) | 达到预测 |
| [programmatic-dependent-launch](../kernels/pipeline/programmatic_dependent_launch.cu) | 达到预测 |
| [parallel-prefix-lookup](../kernels/parallel/parallel_prefix_lookup.cu) | 达到预测 |
| [cluster-distributed-reduction](../kernels/architecture/cluster_distributed_reduction.cu) | 达到预测 |
| [compensated-bf16-gemm](../kernels/architecture/compensated_bf16_gemm.cu) | 达到预测 |
| [device-tma-descriptor](../kernels/architecture/device_tma_descriptor.cu) | 达到预测 |
| [sample-verified-topk](../kernels/parallel/sample_verified_topk.cu) | 达到预测 |
| [hierarchical-topk-merge](../kernels/parallel/hierarchical_topk_merge.cu) | 达到预测 |
| [radix-histogram-select](../kernels/parallel/radix_histogram_select.cu) | 达到预测 |
| [gumbel-max-sampling](../kernels/instruction/gumbel_max_sampling.cu) | 达到预测 |
| [vectorized-philox-rng](../kernels/instruction/vectorized_philox_rng.cu) | 达到预测 |
| [packed-fp4-software-decode](../kernels/pack/packed_fp4_software_decode.cu) | 达到预测 |
| [grid-constant-parameters](../kernels/architecture/grid_constant_parameters.cu) | 达到预测 |
| [parallel-prefix-scan](../kernels/parallel/parallel_prefix_scan.cu) | 达到预测 |
| [warp-integer-reduction](../kernels/parallel/warp_integer_reduction.cu) | 达到预测 |
| [warp-ballot-rank](../kernels/parallel/warp_ballot_rank.cu) | 达到预测 |
| [scale-hoisting](../kernels/instruction/scale_hoisting.cu) | 达到预测 |
| [nvlink-multimem-reduce](../kernels/architecture/nvlink_multimem_reduce.cu) | 达到预测 |
| [nvlink-two-shot-allreduce](../kernels/architecture/nvlink_two_shot_allreduce.cu) | 达到预测 |
| [lamport-data-readiness](../kernels/architecture/lamport_data_readiness.cu) | 达到预测 |
| [peer-indexed-load](../kernels/memory/peer_indexed_load.cu) | 达到预测 |
| [tma-reduce-add](../kernels/architecture/tma_reduce_add.cu) | 达到预测 |
| [matrix-fragment-store](../kernels/architecture/matrix_fragment_store.cu) | 达到预测 |
| [symmetric-tile-pruning](../kernels/parallel/symmetric_tile_pruning.cu) | 达到预测 |
| [wave-aware-tiling](../kernels/parallel/wave_aware_tiling.cu) | 达到预测 |
| [full-rate-relu](../kernels/instruction/full_rate_relu.cu) | 达到预测 |
| [power-of-two-scale-selection](../kernels/instruction/power_of_two_scale_selection.cu) | 达到预测 |
| [tma-cluster-multicast](../kernels/architecture/tma_cluster_multicast.cu) | 待分析 |
| [tma-store-overlap](../kernels/pipeline/tma_store_overlap.cu) | 达到预测 |
| [tma-descriptor-prefetch](../kernels/architecture/tma_descriptor_prefetch.cu) | 达到预测 |
| [warp-window-group-lookup](../kernels/parallel/warp_window_group_lookup.cu) | 达到预测 |
| [warp-metadata-cache](../kernels/memory/warp_metadata_cache.cu) | 达到预测 |
| [persistent-query-reuse](../kernels/pipeline/persistent_query_reuse.cu) | 达到预测 |
| [packed-fp4-transpose](../kernels/pack/packed_fp4_transpose.cu) | 达到预测 |
| [compact-grouped-layout](../kernels/memory/compact_grouped_layout.cu) | 达到预测 |
| [global-activation-ring](../kernels/pipeline/global_activation_ring.cu) | 达到预测 |
| [resident-grid-barrier](../kernels/parallel/resident_grid_barrier.cu) | 达到预测 |
| [reduction-locality-layout](../kernels/parallel/reduction_locality_layout.cu) | 达到预测 |
| [warp-uniform-registers](../kernels/instruction/warp_uniform_registers.cu) | 达到预测 |
| [relaxed-cluster-barrier](../kernels/architecture/relaxed_cluster_barrier.cu) | 达到预测 |
| [tf32-tensor-core-dispatch](../kernels/architecture/tf32_tensor_core_dispatch.cu) | 达到预测 |
| [ragged-output-compaction](../kernels/memory/ragged_output_compaction.cu) | 达到预测 |
| [peer-compute-overlap](../kernels/pipeline/peer_compute_overlap.cu) | 达到预测 |
| [async-copy-zero-fill](../kernels/pipeline/async_copy_zero_fill.cu) | 达到预测 |
| [ring-phase-tracking](../kernels/pipeline/ring_phase_tracking.cu) | 达到预测 |
| [warp-counted-mbarrier](../kernels/architecture/warp_counted_mbarrier.cu) | 达到预测 |
| [runtime-fragment-specialization](../kernels/instruction/runtime_fragment_specialization.cu) | 达到预测 |
| [symmetric-clamp-f32](../kernels/instruction/symmetric_clamp_f32.cu) | 达到预测 |
| [packed-clamp-count](../kernels/instruction/packed_clamp_count.cu) | 达到预测 |
| [bf16-domain-quantization](../kernels/pack/bf16_domain_quantization.cu) | 达到预测 |
| [async-cluster-store](../kernels/architecture/async_cluster_store.cu) | 达到预测 |
| [wgmma-scaled-accumulator-pipeline](../kernels/architecture/wgmma_scaled_accumulator_pipeline.cu) | 待分析 |
| [parallel-merge-path](../kernels/parallel/parallel_merge_path.cu) | 达到预测 |
| [paired-query-kv-union](../kernels/parallel/paired_query_kv_union.cu) | 达到预测 |
| [contiguous-kv-fastpath](../kernels/pipeline/contiguous_kv_fastpath.cu) | 达到预测 |
| [grid-tag-counter-reset](../kernels/pipeline/grid_tag_counter_reset.cu) | 达到预测 |
| [warp-fp32-native-max](../kernels/architecture/warp_fp32_native_max.cu) | 等待架构 |
| [bf16-direct-fp32-accumulate](../kernels/instruction/bf16_direct_fp32_accumulate.cu) | 等待架构 |
| [shared-bulk-zero](../kernels/architecture/shared_bulk_zero.cu) | 等待架构 |
| [tma-gather4](../kernels/architecture/tma_gather4.cu) | 等待架构 |
| [tmem-wide-load](../kernels/architecture/tmem_wide_load.cu) | 等待架构 |
| [l2-streaming-eviction-hint](../kernels/memory/l2_streaming_eviction_hint.cu) | 达到预测 |
| [tcgen05-two-cta-umma](../kernels/architecture/tcgen05_two_cta_umma.cu) | 等待架构 |
| [wgmma-swap-ab-skinny](../kernels/architecture/wgmma_swap_ab_skinny.cu) | 达到预测 |
| [cached-readiness-mask](../kernels/pipeline/cached_readiness_mask.cu) | 达到预测 |
| [nvlink-alternating-barrier](../kernels/architecture/nvlink_alternating_barrier.cu) | 达到预测 |
| [atomic-counter-isolation](../kernels/memory/atomic_counter_isolation.cu) | 达到预测 |
| [aligned-input-copy-elision](../kernels/memory/aligned_input_copy_elision.cu) | 达到预测 |
| [quartet-hash-reduction](../kernels/instruction/quartet_hash_reduction.cu) | 待分析 |
| [packed-rs-bf16-x2](../kernels/pack/packed_rs_bf16_x2.cu) | 等待架构 |
