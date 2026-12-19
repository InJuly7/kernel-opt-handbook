# 性能假设与实验修订

环境为 `ssh h20` / `song-ncu`，GPU NVIDIA H20-3e，CUDA 12.8，Nsight Compute 2025.1.1。正常运行使用 CUDA Event，所有已实测结果都通过两组输出对比独立的参考验证。完整计时样本、每次预测与结果见 [experiments.json](experiments.json)。

## 初始实验未达到预测时的修订

| 策略 | 初始观察 | 实验修订 | 修订后实测 |
|---|---|---|---:|
| Packed Add（FP16） | 1.080x，同一线程两条标量 PTX 被 ptxas 合并成 HADD2/HFMA2 | 改为真实单元素 scalar thread 与 pair thread 的对比；保留相同数学语义，明确线程映射也改变 | 1.429x |
| Packed Neg | 0.947x，重复偶数次取负被编译器消除 | 单次真实 Neg；两组总元素数一致，使用宽访存的 pair 路径 | 1.252x |
| Packed Tanh/Exp2 | 实测约 1x；SASS 每 pair 仍发射两个 MUFU；BF16 tanh 长递推近似误差超出容差 | 单次激活，让线程映射、pair 访存与转换差异可见，区分 SFU 执行吞吐，并验证单次近似误差 | 约 1.23x |
| Warp Reduction | 1.007x，单次短行归约被 DRAM 读写主导 | 使用迭代行统计；同一行保持寄存器数据，重复通信 | 2.481x |
| Cache Policy | 0.999x，独立重复加载延迟被隐藏 | 依赖式查表；小工作集复用 L1，必须等待当前加载才能确定下一地址 | 6.112x |
| ILP | 1.105x，多驻留 warp 隐藏了依赖链差异 | 每 SM 约一个 warp，比较一条累加链与四条独立链，动态 FMA 数相同 | 1.507x |
| Register Reuse | 0.382x，重复读取缓存的代价大于减少寄存器的收益 | 仿射 epilogue 同样读写量，128 个活跃元素→8 个分段活跃元素 | 1.384x |
| Mixed Precision | 1.049x，FP32 输出流量限制收益；普通归约 1.138x | 相同归约改用每线程8元素，FP32 两条 128-bit load 对 FP16 一条 | 1.383x |
| Quantized Representation | 1.109x，FP32 输出占比大 | 完全可表示的 INT8 数据做 FP32 行归约，转码计入耗时 | 1.351x |
| Block Swizzle | 两种 WMMA GEMM 形状约 0.988x，计算主导 | 内存主导的 pairwise dot，A 小、B 大于 L2，分组 CTA 重用 B | 1.390x |
| Warp Swizzle | 1.012x，2x4 tile 差异小 | 扩大为 4x4 warp MMA tile 和 K；保持相同操作数与计算量 | 1.054x |
| Register Double Buffer | 1.016x，LDS 延迟被其他 warp 隐藏 | 降低驻留到单 warp CTA，比较先读后算 vs 下一 fragment 预读 | 1.074x |
| Async Copy | 1.016x，单个 16B copy 的 commit/wait 开销占比高 | 每 lane 十六次 16B copy 合并成一个 group，固定 shared 数据 | 1.467x |
| Warp Specialization | 0.353x，原 producer 只有一个 warp 负责标量搬运，耗时过高 | 两组都用 TMA，优化组由 producer warp 发请求、consumer 计算，两个 slot 同步 | 1.258x |
| Register Budget | 约 1x，旧基线仅 86/88 registers 且无 spill | producer 提供独立 bias，consumer 160 个值跨同步真正活跃；静态分配 vs 动态下放与申请 | 1.153x |
| Matrix Fragment Load | x4 vs x1 约 1x，共享内存吞吐与重排限制收益 | 手工非连续半字 gather + pack 与 `ldmatrix.x4.trans`，匹配传入矩阵片段布局 | 1.354x |
| WGMMA Async Overlap | 0.999x、1.120x、0.943x；无数据依赖时 ptxas 可自动把独立 FMA 移到 wait 前 | 双寄存器结果 slot，标量 epilogue 真实依赖前一 tile 结果，优化组提前启动下一 tile | 1.335x |
| Packed INT Convert variants | 单个输出word的手工饱和/shift与 cvt.pack 都受输入流量主导，约1x | 对8/16bit比较实际标量量化与packed转换；对subbyte纳入常规的独立打包pass | 约 1.64–1.88x |
| Packed INT2 Convert | 一条长的cvt.pack依赖链，约1.05x；拆成两条独立链仍未达1.10x | 配合明确的4个int4载入，消除stride16的逐标量加载开销 | S2 3.018x、U2 2.988x |
| DP2A LO/HI | 两个乘加及打包路径都受GMEM访存主导，约1.01x | 活跃整数点积累加链复用相同寄存器操作数，隔离IDP.2A和两次IMAD的差异 | LO 1.323x、HI 1.337x |

## 硬件证据示例

以下为 `codex-output/h20/batch-retry-3/`、`batch-retry-4/` 保存的独立 NCU profile 中的指标，性能加速比来自对应正常 CUDA Event 运行。PC sampling 的样本数量取决于采样时长，适宜用于定位热点和结合其他指标归因。

| 策略 | 关键指标 Baseline → Optimized | 性能解释 |
|---|---|---|
| SMEM Swizzle | 额外 shared wavefronts 16,252,928 → 0；short-scoreboard PC samples 1,245 → 178 | XOR 地址变换增加了少量指令，但消除了 shared bank conflict。 |
| Block Swizzle | L2 sector hit rate 0.51% → 81.63%；long-scoreboard samples 55,119 → 24,963 | 调整 CTA 执行顺序改善大 B 行重用。 |
| Register Budget | launch registers/thread 168 → 128；active warp 9.63% → 18.12% | CTA 初始 uniform 预算变小，producer 将预算让给 consumer。 |
| Matrix Fragment Load | 动态 warp 指令 3,567,616 → 2,125,824 | transposed ldmatrix 代替手工半字加载和拼接。 |
| Packed Add | 动态 warp 指令 1,990,656 → 995,328 | 每 pair 运算与线程映射减少动态 warp 指令数。 |

这些记录保留初次失败，后续实验将初始假设和真正的硬件机制对应起来。实测加速不意味着所有输入或实际高性能算子都能获得相同收益。

## Tencent/hpc-ops 扩展迭代（H20）

初始预测保留，失败后基于实测和 SASS/NCU 重新设计。26 个新增实验中，22 个单卡实验全部达到预测。4 个多卡实验已经编译，但当前容器只可见一张 H20，尚无多卡性能与正确性证据。

| 策略 | 首次结果和原因 | 修订后的对照 | 最新加速 |
|---|---|---|---:|
| `vectorized-philox-rng` | 0.972x；四次 scalar API 同组内联后，ptxas 已将生成状态按四元素优化，A/B 动态 warp 指令约 4.23M / 4.36M | 逐元素 RNG 循环对比统一生成四元素后顺序消费，输出一个统计值，CPU Philox4x32-10 参考保持相同序列 | 1.730x |
| `warp-ballot-rank` | 1.029x；64候选的 scalar rank 用共享广播，额外 warp 投票组织并未形成足够差异 | 128候选小 batch，精确 CUB radix sort 与每warp按目标使用 ballot/popcount直接排名对比 | 1.700x |
| `scale-hoisting` | 0.982x；原FP32 workload每组每thread仅两项，虽然 warp 指令少约6%，访存等待掩盖收益 | 两组都使用 signed dp4a，逐pack转换缩放 vs 长K-group累计整数点积，一次转换并缩放，完全可表示输入 | 1.114x |
| `radix-histogram-select` | 唯一 key 的精确阈值 1.570x | 加入 #107 类似的 ties 边界，先写严格大于阈值的元素，再仅补足剩余 K 个 equal 元素；全相等、大量 ties 与普通输入皆验证 | 1.163x |
| `sample-verified-topk` | 1.280x；两行分别使预测候选过少和过多 | 新增全相等与非常窄分布，验证候选溢出回退不丢失精确 Top-K | 1.278x |

`gumbel-max-sampling` 首次编译缺少 `math_constants.h`，补齐 CUDA math constants 后核验同一外部 Gumbel 噪声的 token ID。Philox 的第一次 CPU 参考错误地使用了 `(x+1)/2^32`，查阅容器 cuRAND 实现后改为对应的 float `x*2^-32+2^-33`；随后通过正确性验证。所有修订前的记录仍由 `results/experiments.json` 保存。

| 硬件证据 | 实测变化 |
|---|---|
| `contiguous-range-reservation` | 校验每个 expert 的 slot 都连续且无重复；动态全局 `ATOMG.E.ADD.STRONG.GPU` warp 指令 32,768 → 4,096，同时增加 32,768 个 shared `ATOMS.ADD` warp 指令。偏斜路由负载 47.509x。 |
| `runtime-task-balancing` | 同样 128 个 worker CTA、相同 tile 计算，额外计入 task map kernel。动态 warp 指令总量略增，超长单请求的尾部并行后 180.127 μs → 14.410 μs，12.500x。 |
| `grid-constant-parameters` | 普通大参数取地址时 `STL.64` 动态 warp 指令 2,097,152 → 0，寄存器 28 → 16，24.389x。 |
| `warp-integer-reduction` | 5轮 `SHFL.BFLY`（1,310,720 次 warp 指令）变为 262,144 次 `REDUX.SUM.S32`，2.257x。 |
| `scale-hoisting` | 两组 `IDP.4A.S8.S8` 都为 32,768 次 warp 指令，`I2FP.F32.S32` 32,768 → 1,024，1.114x。 |
| `compensated-bf16-gemm` | CPU独立权重逼近的最大绝对输出误差，单BF16 0.084525 → 双BF16 0.000133；单BF16有63,248个输出超出验证容差，双BF16 Tensor Core两次乘积相对FP32 SIMT 1.672x，预分解静态权重不计入kernel耗时。 |
| `device-tma-descriptor` | 两组TMA consumer的NCU指令总量接近；GPU patch避免CPU回读设备metadata、编码和上传descriptor，端到端CUDA Event 7.455x。重用同一descriptor地址并改变指针、shape后结果也一致。 |
| `programmatic-dependent-launch` | 两个不饱和 CTA 网格拥有独立计算段，PDL缩短正常CUDA Event总耗时，1.936x；NCU独立replay只提供指令证据，不能替代并发timeline。 |

四个多卡实验（`nvlink-multimem-reduce`、`nvlink-two-shot-allreduce`、`lamport-data-readiness`、`peer-indexed-load`）要求2或4张互连GPU。两阶段 allreduce CUDA Event 包含所有rank同步；Lamport数据即信号实验用64-bit payload+epoch 联合发布，NCU profile模式先完成发布再分析消费，避免replay等待的发布者未运行。未经多卡运行的预测保持待验证。

## DeepGEMM 扩展迭代（H20）

新增 22 个独立实验，21 个单卡实验全部通过独立参考验证并采集 A/B 源级 NCU，其中 19 个达到初始收益预测。两项保留未达预测状态。双卡 `peer-compute-overlap` 已通过编译，需两张可互访 GPU 才能验证正确性与收益。

| 策略 | 初始结果与原因 | 修订及最新结果 |
|---|---|---|
| `tma-reduce-add` | 1.174x（预测 1.30x），4 个 partial 的累加数量不足以覆盖 TMA 启动成本 | 增至 16 个 partial，CPU 参考保持相同输出，1.426x |
| `full-rate-relu` | 1.007x（预测 1.05x），输入生成的 FP32 递推占据 FADD/FFMA 路径 | 改用整数 sign-bit 更新与 16 个元素，保留等价 ReLU 和下游 scale，1.156x |
| `tma-cluster-multicast` | 0.963x（预测 1.10x），每次单 tile/两 rank 的 cluster 等待掩盖传输收益 | 增至 4 rank、每个 mbarrier 批量 4 tile，向量读回；64 KiB 改用 opt-in dynamic SMEM 后通过编译，0.993x，未达预测 |
| `warp-metadata-cache` | 1.070x（预测 1.10x），其他全局访问掩盖索引流收益 | 小 consumer table 放入相同 SMEM，突出 page metadata 复用，1.371x |
| `persistent-query-reuse` | 0.700x（预测 1.05x），小 Q 的缓存控制成本超过重复访问收益 | Q 较大且跨多个 KV task 复用，独立 shared Q stage，2.938x |
| `warp-uniform-registers` | 1.001x（预测 1.05x），warp 广播没有令 ptxas 把该整数递推改为 uniform ALU | 保留两组正确结果、SASS 与 NCU，未达预测；对应 DeepGEMM 的描述符/warp index 使用场景仍需独立验证 |

硬件证据摘录（动态 warp 指令来自 NCU 源级 CSV，普通 CUDA Event 计时独立采集）：

| 策略 | Baseline → Optimized |
|---|---|
| `tma-reduce-add` | 总动态 warp 指令 14,221,312 → 5,775,360；优化组出现 `UTMAREDG.2D.ADD`，1.426x。 |
| `matrix-fragment-store` | `STS.U16` 524,288 → 0，`STSM.16.MT88.4` 0 → 65,536，1.242x。 |
| `full-rate-relu` | `FMNMX` 10,223,616 → 0，`FADD` 10,263,552 → 20,487,168；动态总指令接近，吞吐路径不同，1.156x。 |
| `power-of-two-scale-selection` | 动态 warp 指令 1,462,272 → 405,504，保留 exponent/mantissa 边界测试，1.543x。 |
| `warp-window-group-lookup` | 动态 warp 指令 7,668,566 → 2,034,267；使用 warp scan/ballot 定位非空 group，4.413x。 |
| `reduction-locality-layout` | `SHFL.BFLY` 19,968 → 0，相同数学归约由每线程完成，1.059x；输入对应两种上游 fragment 布局，独立 CPU 参考验证。 |
| `relaxed-cluster-barrier` | `MEMBAR.ALL.GPU`、`ERRBAR`、`CGAERRBAR` 各 65,536 → 0，cluster arrive/wait 次数相同，5.927x；各 CTA 写独立区域，不依赖 barrier 的跨 CTA 数据可见性。 |
| `tf32-tensor-core-dispatch` | 优化组动态 `HMMA.1684.F32.TF32` 131,072 次；相同 TF32 精确可表示输入，FP32 累加，2.985x。 |

`TMA cluster multicast` 的最新 4-rank 对照出现 `UTMALDG.2D.MULTICAST`，但 CTA 消费与同步路径增加了动态指令（5,596,052 → 5,701,604），barrier PC samples 1,666 → 1,914。基线 99.634 μs、优化 100.289 μs。TMA 传输数量减少而总耗时未减，不能直接由共享 operand 推断 1.10x。DeepGEMM host heuristic 对单 wave 禁用 multicast，并检查 group 边界等合法条件。

`warp-uniform-registers` 的基线/优化组热循环均为一般寄存器 `IMAD`，动态次数均为 1,280,448。优化组增加了 2,496 次 `SHFL.IDX`，寄存器均为 16/thread；对应 10.422 μs、10.413 μs。该编译器与代码形状下证据没有验证 uniform ALU 假设。两项预测保持初始阈值，严格收益审计因此仍报告未达标。

`peer-compute-overlap` 的对照用同一份独立 compute 输入和 peer-copy payload，两个 variant 都等待计算及传输结束，分别检查两个设备的输出。该实验目前只具备 Hopper PTX/SASS 编译证据，预期 1.15x 待真实互连拓扑验证。
