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

- [block-scaled-mma](../demos/architecture/block_scaled_mma.cu) — sm_120a，等待架构
- [packed-fp32-arithmetic](../demos/pack/packed_fp32_arithmetic.cu) — sm_100a，等待架构
- [packed-low-fp-extension](../demos/pack/packed_low_fp_extension.cu) — sm_100a，等待架构
- [packed-fp32-sub](../demos/pack/packed_fp32_sub.cu) — sm_100a，等待架构
- [packed-fp32-mul](../demos/pack/packed_fp32_mul.cu) — sm_100a，等待架构
- [packed-fp32-fma](../demos/pack/packed_fp32_fma.cu) — sm_100a，等待架构
- [packed-fp6-encode-e2m3](../demos/pack/packed_fp6_encode_e2m3.cu) — sm_100a，等待架构
- [packed-fp6-decode-e2m3](../demos/pack/packed_fp6_decode_e2m3.cu) — sm_100a，等待架构
- [packed-fp6-encode-e3m2](../demos/pack/packed_fp6_encode_e3m2.cu) — sm_100a，等待架构
- [packed-fp6-decode-e3m2](../demos/pack/packed_fp6_decode_e3m2.cu) — sm_100a，等待架构
- [packed-e8m0-encode](../demos/pack/packed_e8m0_encode.cu) — sm_100a，等待架构
- [packed-e8m0-decode](../demos/pack/packed_e8m0_decode.cu) — sm_100a，等待架构
- [packed-rs-fp4-x4](../demos/pack/packed_rs_fp4_x4.cu) — sm_100a，等待架构
- [packed-rs-fp6-e2m3-x4](../demos/pack/packed_rs_fp6_e2m3_x4.cu) — sm_100a，等待架构
- [packed-rs-fp6-e3m2-x4](../demos/pack/packed_rs_fp6_e3m2_x4.cu) — sm_100a，等待架构
- [packed-rs-fp8-e4m3-x4](../demos/pack/packed_rs_fp8_e4m3_x4.cu) — sm_100a，等待架构
- [packed-rs-fp8-e5m2-x4](../demos/pack/packed_rs_fp8_e5m2_x4.cu) — sm_100a，等待架构
- [tma-cluster-multicast](../demos/architecture/tma_cluster_multicast.cu) — sm_90a，待分析
- [wgmma-scaled-accumulator-pipeline](../demos/architecture/wgmma_scaled_accumulator_pipeline.cu) — sm_90a，待分析
- [warp-fp32-native-max](../demos/architecture/warp_fp32_native_max.cu) — sm_100a，等待架构
- [bf16-direct-fp32-accumulate](../demos/instruction/bf16_direct_fp32_accumulate.cu) — sm_100a，等待架构
- [shared-bulk-zero](../demos/architecture/shared_bulk_zero.cu) — sm_100a，等待架构
- [tma-gather4](../demos/architecture/tma_gather4.cu) — sm_100a，等待架构
- [tmem-wide-load](../demos/architecture/tmem_wide_load.cu) — sm_100a，等待架构
- [tcgen05-two-cta-umma](../demos/architecture/tcgen05_two_cta_umma.cu) — sm_100a，等待架构
- [quartet-hash-reduction](../demos/instruction/quartet_hash_reduction.cu) — sm_90，待分析
- [packed-rs-bf16-x2](../demos/pack/packed_rs_bf16_x2.cu) — sm_100a，等待架构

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
| [runtime-task-balancing](../demos/parallel/runtime_task_balancing.cu) | 达到预测 |
| [sparse-tile-elision](../demos/parallel/sparse_tile_elision.cu) | 达到预测 |
| [indirect-tile-load](../demos/memory/indirect_tile_load.cu) | 达到预测 |
| [contiguous-range-reservation](../demos/parallel/contiguous_range_reservation.cu) | 达到预测 |
| [last-cta-finalization](../demos/parallel/last_cta_finalization.cu) | 达到预测 |
| [runtime-grid-trimming](../demos/pipeline/runtime_grid_trimming.cu) | 达到预测 |
| [programmatic-dependent-launch](../demos/pipeline/programmatic_dependent_launch.cu) | 达到预测 |
| [parallel-prefix-lookup](../demos/parallel/parallel_prefix_lookup.cu) | 达到预测 |
| [cluster-distributed-reduction](../demos/architecture/cluster_distributed_reduction.cu) | 达到预测 |
| [compensated-bf16-gemm](../demos/architecture/compensated_bf16_gemm.cu) | 达到预测 |
| [device-tma-descriptor](../demos/architecture/device_tma_descriptor.cu) | 达到预测 |
| [sample-verified-topk](../demos/parallel/sample_verified_topk.cu) | 达到预测 |
| [hierarchical-topk-merge](../demos/parallel/hierarchical_topk_merge.cu) | 达到预测 |
| [radix-histogram-select](../demos/parallel/radix_histogram_select.cu) | 达到预测 |
| [gumbel-max-sampling](../demos/instruction/gumbel_max_sampling.cu) | 达到预测 |
| [vectorized-philox-rng](../demos/instruction/vectorized_philox_rng.cu) | 达到预测 |
| [packed-fp4-software-decode](../demos/pack/packed_fp4_software_decode.cu) | 达到预测 |
| [grid-constant-parameters](../demos/architecture/grid_constant_parameters.cu) | 达到预测 |
| [parallel-prefix-scan](../demos/parallel/parallel_prefix_scan.cu) | 达到预测 |
| [warp-integer-reduction](../demos/parallel/warp_integer_reduction.cu) | 达到预测 |
| [warp-ballot-rank](../demos/parallel/warp_ballot_rank.cu) | 达到预测 |
| [scale-hoisting](../demos/instruction/scale_hoisting.cu) | 达到预测 |
| [nvlink-multimem-reduce](../demos/architecture/nvlink_multimem_reduce.cu) | 达到预测 |
| [nvlink-two-shot-allreduce](../demos/architecture/nvlink_two_shot_allreduce.cu) | 达到预测 |
| [lamport-data-readiness](../demos/architecture/lamport_data_readiness.cu) | 达到预测 |
| [peer-indexed-load](../demos/memory/peer_indexed_load.cu) | 达到预测 |
| [tma-reduce-add](../demos/architecture/tma_reduce_add.cu) | 达到预测 |
| [matrix-fragment-store](../demos/architecture/matrix_fragment_store.cu) | 达到预测 |
| [symmetric-tile-pruning](../demos/parallel/symmetric_tile_pruning.cu) | 达到预测 |
| [wave-aware-tiling](../demos/parallel/wave_aware_tiling.cu) | 达到预测 |
| [full-rate-relu](../demos/instruction/full_rate_relu.cu) | 达到预测 |
| [power-of-two-scale-selection](../demos/instruction/power_of_two_scale_selection.cu) | 达到预测 |
| [tma-cluster-multicast](../demos/architecture/tma_cluster_multicast.cu) | 待分析 |
| [tma-store-overlap](../demos/pipeline/tma_store_overlap.cu) | 达到预测 |
| [tma-descriptor-prefetch](../demos/architecture/tma_descriptor_prefetch.cu) | 达到预测 |
| [warp-window-group-lookup](../demos/parallel/warp_window_group_lookup.cu) | 达到预测 |
| [warp-metadata-cache](../demos/memory/warp_metadata_cache.cu) | 达到预测 |
| [persistent-query-reuse](../demos/pipeline/persistent_query_reuse.cu) | 达到预测 |
| [packed-fp4-transpose](../demos/pack/packed_fp4_transpose.cu) | 达到预测 |
| [compact-grouped-layout](../demos/memory/compact_grouped_layout.cu) | 达到预测 |
| [global-activation-ring](../demos/pipeline/global_activation_ring.cu) | 达到预测 |
| [resident-grid-barrier](../demos/parallel/resident_grid_barrier.cu) | 达到预测 |
| [reduction-locality-layout](../demos/parallel/reduction_locality_layout.cu) | 达到预测 |
| [warp-uniform-registers](../demos/instruction/warp_uniform_registers.cu) | 达到预测 |
| [relaxed-cluster-barrier](../demos/architecture/relaxed_cluster_barrier.cu) | 达到预测 |
| [tf32-tensor-core-dispatch](../demos/architecture/tf32_tensor_core_dispatch.cu) | 达到预测 |
| [ragged-output-compaction](../demos/memory/ragged_output_compaction.cu) | 达到预测 |
| [peer-compute-overlap](../demos/pipeline/peer_compute_overlap.cu) | 达到预测 |
| [async-copy-zero-fill](../demos/pipeline/async_copy_zero_fill.cu) | 达到预测 |
| [ring-phase-tracking](../demos/pipeline/ring_phase_tracking.cu) | 达到预测 |
| [warp-counted-mbarrier](../demos/architecture/warp_counted_mbarrier.cu) | 达到预测 |
| [runtime-fragment-specialization](../demos/instruction/runtime_fragment_specialization.cu) | 达到预测 |
| [symmetric-clamp-f32](../demos/instruction/symmetric_clamp_f32.cu) | 达到预测 |
| [packed-clamp-count](../demos/instruction/packed_clamp_count.cu) | 达到预测 |
| [bf16-domain-quantization](../demos/pack/bf16_domain_quantization.cu) | 达到预测 |
| [async-cluster-store](../demos/architecture/async_cluster_store.cu) | 达到预测 |
| [wgmma-scaled-accumulator-pipeline](../demos/architecture/wgmma_scaled_accumulator_pipeline.cu) | 待分析 |
| [parallel-merge-path](../demos/parallel/parallel_merge_path.cu) | 达到预测 |
| [paired-query-kv-union](../demos/parallel/paired_query_kv_union.cu) | 达到预测 |
| [contiguous-kv-fastpath](../demos/pipeline/contiguous_kv_fastpath.cu) | 达到预测 |
| [grid-tag-counter-reset](../demos/pipeline/grid_tag_counter_reset.cu) | 达到预测 |
| [warp-fp32-native-max](../demos/architecture/warp_fp32_native_max.cu) | 等待架构 |
| [bf16-direct-fp32-accumulate](../demos/instruction/bf16_direct_fp32_accumulate.cu) | 等待架构 |
| [shared-bulk-zero](../demos/architecture/shared_bulk_zero.cu) | 等待架构 |
| [tma-gather4](../demos/architecture/tma_gather4.cu) | 等待架构 |
| [tmem-wide-load](../demos/architecture/tmem_wide_load.cu) | 等待架构 |
| [l2-streaming-eviction-hint](../demos/memory/l2_streaming_eviction_hint.cu) | 达到预测 |
| [tcgen05-two-cta-umma](../demos/architecture/tcgen05_two_cta_umma.cu) | 等待架构 |
| [wgmma-swap-ab-skinny](../demos/architecture/wgmma_swap_ab_skinny.cu) | 达到预测 |
| [cached-readiness-mask](../demos/pipeline/cached_readiness_mask.cu) | 达到预测 |
| [nvlink-alternating-barrier](../demos/architecture/nvlink_alternating_barrier.cu) | 达到预测 |
| [atomic-counter-isolation](../demos/memory/atomic_counter_isolation.cu) | 达到预测 |
| [aligned-input-copy-elision](../demos/memory/aligned_input_copy_elision.cu) | 达到预测 |
| [quartet-hash-reduction](../demos/instruction/quartet_hash_reduction.cu) | 待分析 |
| [packed-rs-bf16-x2](../demos/pack/packed_rs_bf16_x2.cu) | 等待架构 |
