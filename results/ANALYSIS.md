# 性能假设与实验修订

环境为 `ssh h20` / `song-ncu`，GPU NVIDIA H20-3e，CUDA 12.8，Nsight Compute 2025.1.1。正常运行使用 CUDA Event，所有已实测结果都通过两组输出对比独立的参考验证。完整计时样本、每次预测与结果见 [experiments.json](experiments.json)。

## 两项多卡实验设计修订与复测

初始单节点 H20 实测中，Multimem 与 Lamport 分别为 0.812x 和 1.025x（预测均为 1.10x）。重新核对 hpc-ops 固定版本 `9d3e7caf2cb1553eead7a93a50a1640a649ebb2f` 的 [高吞吐 AllReduce 测试](https://github.com/Tencent/hpc-ops/blob/9d3e7caf2cb1553eead7a93a50a1640a649ebb2f/tests/test_fuse_allreduce_rmsnorm_high_throughput.py#L102) 与 [低延迟 scatter/reduce](https://github.com/Tencent/hpc-ops/blob/9d3e7caf2cb1553eead7a93a50a1640a649ebb2f/src/allreduce/fuse_allreduce_rmsnorm_low_latency.cu#L18-L141)，分别调整 rank 数量与 readiness 协议。原预测数值保持，历史结果仍在 [experiments.json](experiments.json)，受控诊断完整计时样本另见 [multigpu-redesign.json](multigpu-redesign.json)。所有实验均在同一台 8 卡 NV18 H20 节点完成，CUDA 12.8，默认 CUDA Event 每组 30 次、7 组取中位数，NCU 分别采集。

| 实验 | 修订前 | 修订后 | Baseline (μs) | Optimized (μs) | 原预测 |
|---|---:|---:|---:|---:|---:|
| Multimem Reduce | 0.812x | **1.414x** | 1248.873 | 883.028 | 1.10x |
| Lamport Data Readiness | 1.025x | **1.165x** | 30.570 | 26.243 | 1.10x |

### Multimem Reduce：归约 fan-in 与精度

源算子的测试使用 4、8 rank。初版 2 rank 对每个输出只需一次本地读与一次 peer 读，`multimem` 的交换归约开销未被充分摊薄。修订 demo 使用 TP8，同一 GPU 0 输出归约数据，输入为每 rank 64 MiB；普通 kernel 使用 16B 向量读和 FP32 累加，直接从 rank 0 的值初始化累加器，然后依次处理其他 rank，最终只做一次 BF16 舍入。硬件 kernel 使用同一数据和地址布局的 `multimem.ld_reduce...acc::f32.v4.bf16x2`。CPU 采用可精确表示的 dyadic BF16 输入和 FP32 参考，包含抵消与最终 BF16 舍入，并逐元素对比。

用同一 FP32 baseline、同一输入规则和每 rank 消息大小，在 rank 数量变化时测得如下结果。各次测试的 GPU 数量均由实际运行器限制。

| Rank 数 | Baseline (μs) | Optimized (μs) | 加速比 |
|---:|---:|---:|---:|
| 2 | 182.133 | 224.716 | 0.811x |
| 4 | 537.617 | 445.151 | 1.208x |
| 8 | 1248.873 | 883.028 | 1.414x |

原双卡 BF16 普通路径同节点重测为 0.811x，说明双卡初测结论可复现；在等 FP32 精度的 rank sweep 中仍出现相同边界。最终八卡 SASS 的 baseline 逐 rank `LDG.E.128` 与 FP32 `FADD` 对照 optimized `LDGMC.E.F32ADD.BF16x8.RN.STRONG.SYS`。动态 warp 指令 24,903,680 → 1,703,936，寄存器 30 → 16。归约 fan-in 增大时普通读需将每个 peer 的数据送到同一 GPU，交换机聚合减少接收端的读与计算；这里仅隔离归约阶段，完整 AllReduce/RMSNorm 的其他阶段未纳入此 demo 的加速比。

### Lamport：数据本身表示就绪

初版在32位 payload 外再携带32位 epoch，每元素联合记录和数据+flag 都需8字节。真实 scatter 路径使用保留值表示未就绪，producer 写 receiver 所在 GPU 后由 consumer 等待数据；本次使用 `0x80000000`（FP32 负零）作为哨兵，合法数据中的负零转换正零。两组都使用 system-scope release/acquire，分别提交 payload+flag 和 32 位 payload，逻辑跨 peer 发布字节由每个元素 8B 降为 4B。consumer 消费后重置各自就绪字；两组均包含 reset 和所有 rank 的完成同步，计时后再次逐元素验证最后一轮输出及两份哨兵缓冲，确保复用安全。

在相同双卡和 524,288 元素下交叉测试以下四种条件（带 epoch 的版本无需逐轮 reset，保留值版本包含 reset）。

| 发布布局与协议 | Baseline (μs) | Optimized (μs) | 加速比 |
|---|---:|---:|---:|
| producer 本地写、consumer 远端读，64 位 tagged record | 24.342 | 23.810 | 1.022x |
| producer 远端写、consumer 本地读，64 位 tagged record | 30.636 | 31.778 | 0.964x |
| producer 本地写、consumer 远端读，32 位 payload 哨兵 | 24.363 | 18.650 | 1.306x |
| producer 远端写、consumer 本地读，32 位 payload 哨兵（最终 demo） | 30.570 | 26.243 | 1.165x |

改变通信方向不足以让原 64 位 epoch 方案达到预测；32 位数据即信号在两种布局均有收益。正式采用与真实 scatter 一致的远端写、本地消费场景。最终 NCU 的动态 warp 指令，发布 393,216 → 327,680，消费 475,136 → 376,832；消费 long scoreboard PC 样本 235 → 115。NCU 单独测量时发布完成后再执行消费，CUDA Event 正常性能路径保留并发。保留值协议要求业务允许规范化哨兵值，并保证槽位在上一轮消费完成后复用；需要完整 payload 位域或重叠多轮时仍需合适的 epoch/缓冲区生命周期。该微实验不包含完整两阶段 AllReduce 运算。

两项最终 demo 都通过 CPU 参考正确性、PTX/SASS 编译和 A/B NCU，至此 6 个 H20 多卡实验全部达到各自初始预测。

## 单节点 H20 多卡实测

2026-12-20 在 `ssh h20` 的单节点 8 张 NVIDIA H20-3e 上验证。`nvidia-smi topo -m` 显示 GPU 间为 NV18 互连。原 `song-ncu` 只映射一张 GPU，因此使用相同镜像的临时容器映射物理 GPU 4–7，仅在相应 GPU 空闲时运行。CUDA 12.8、NCU 2025.1.1；两卡实验用 GPU 4–5，四卡实验用 GPU 4–7，所有校验通过。各实验的耗时均为 7 组、每组 30 次 CUDA Event 计时的中位数。

| 实验 | GPU 数量 | 预测 | Baseline (μs) | Optimized (μs) | 实测 | 状态 |
|---|---:|---:|---:|---:|---:|---|
| `nvlink-multimem-reduce` | 2 | 1.10x | 182.925 | 225.299 | 0.812x | 未达预测 |
| `nvlink-two-shot-allreduce` | 4 | 1.20x | 621.302 | 509.296 | 1.220x | 达到预测 |
| `lamport-data-readiness` | 2 | 1.10x | 24.091 | 23.507 | 1.025x | 未达预测 |
| `peer-indexed-load` | 2 | 1.05x | 58.125 | 48.016 | 1.211x | 达到预测 |
| `peer-compute-overlap` | 2 | 1.15x | 186.782 | 94.815 | 1.970x | 达到预测 |
| `nvlink-alternating-barrier` | 2 | 1.30x | 313.257 | 57.600 | 5.438x | 达到预测 |

两项未达预测的工作负载、对照和原始预测保持一致。分析结果如下。

- **多播归约**：SASS 的 `LDGMC.E.F32ADD.BF16x8.RN.STRONG.SYS` 确认使用了 multimem，动态 warp 指令由 2,621,440 降至 1,703,936，寄存器由 22 降至 16，但 long scoreboard PC 采样从 24,157 增至 27,453。两卡普通读路径包含一次本地读及一次 peer 读，多播合并读在此工作负载下未能缩短访存关键路径。该结果仅验证本次双卡配置。
- **Lamport 联合发布**：发布和消费动态 warp 指令分别由 344,064 降至 311,296、458,752 降至 376,832，消费的 long scoreboard 采样约 13,050，优化前后相近。两组每元素均传递 8 字节数据并保留两个 kernel launch，远端访问与同步成本限制了收益。NCU 模式先完成发布再分析消费，正常 CUDA Event 计时仍使用原有并发路径。

其余四项均超过预测。`peer-compute-overlap` 的两组计算 kernel 动态指令均为 50,888,704，收益来自并行传输。`nvlink-alternating-barrier` 使用 NCU application-range replay 在 rank 0 采集区间硬件计数，以保持两卡 kernel 同时运行；普通 kernel replay 会影响需要跨卡同步的执行顺序。该次区间 Source 页面没有有效逐 PC 指标，保留区间计数、PTX/SASS 和完整双卡 CUDA Event 结果。五个其他多卡实验均采集两组 per-kernel NCU 指标。参考 [NVIDIA NCU replay 模式说明](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html#application-range-replay)。

## 独立 demo 重构校验

- 159 个原始 CUDA 文件拆为 260 个独立实验文件，每个文件固定策略、数据类型和指令变体。238 个实验包含两个 kernel，其余实验保留对应策略的多阶段 kernel 序列。
- 删除本项目的公共头文件，内联 PTX 迁入文件顶部的 LeetCUDA 宏或同风格宏。沿用原始指令约束、输入、参考、launch 配置、计时设置和收益预测。LeetCUDA 参照提交为 `8cf84d6182d7a540ad882f525ff511f04068bca6`，所有源码通过 ClangFormat 18 检查。
- CUDA 12.8 对全部 260 个文件独立编译成功。逐 kernel 比较 `cuobjdump --dump-sass` 的机器码和 `--dump-resource-usage`：242 个实验拥有完全相同的机器码/资源集合，18 个仅移除原版未执行的 kernel，所有实际执行的 kernel 均保留原机器码、寄存器及共享内存资源。逐 kernel 的哈希和原有结果见 [重构验证](standalone-verification.json)。

H20 单卡复测 230/230 正确，230/230 获得两组 NCU 结果。逐次 launch 对照确认 baseline/optimized 的机器码、grid/block/cluster 配置及寄存器和共享内存资源匹配原版。227 个达到原始预测，3 个仍保留原有未达标记录；重构验收时另有 24 个需匹配架构、6 个需匹配多卡拓扑。多卡后续实测见上节。

CUDA Event 的实际耗时会波动。与重构前的记录相比，230 个加速比的相对变化中位数为 -0.006%，229 个处于 ±3% 内。首轮波动较大的四个实验在同一 H20 上交替运行原版和新版各五次，保留每次测量。

| 实验 | 原版历史加速比 | 新版最后一次加速比 | 交叉复测的相对变化中位数 |
|---|---:|---:|---:|
| `packed-exp2` | 1.230x | 1.239x | +0.37% |
| `cluster-distributed-reduction` | 1.393x | 1.284x | +1.48% |
| `compact-grouped-layout` | 14.891x | 14.780x | -1.32% |
| `bf16-domain-quantization` | 1.409x | 1.377x | -0.65% |

Cluster reduction 的最后一次加速比偏低，原版 baseline 4.525 μs、optimized 3.249 μs，新版 baseline 4.124 μs、optimized 3.212 μs。交叉复测旧版加速比约 1.261–1.439x，新版约 1.299–1.447x；两组 GPU 机器码、launch 配置和资源相同。该实验的优化组绝对耗时没有增加，变化来自正常计时差异和 baseline 耗时波动。完整原始计时及交叉复测记录见 [重构验证](standalone-verification.json)。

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

## DeepGEMM 二次审查（H20 / SM100 编译）

复查固定 commit `09e7d8e7edfb12b84042526bff814844b2c1dbbf`，覆盖第一方174个源文件（36个kernel文件、138个helper/host/测试文件）及全部345个PR完整Git diff。新增27个配置，包括19个H20单卡实验、1个两卡实验和7个SM100专属实验。H20单卡新增实验全部通过独立参考校验及A/B NCU，17个达到预测。首轮的 `warp-uniform-registers` 在实际WGMMA descriptor场景重新验证并达到预测。累计DeepGEMM H20单卡40个正确、37个达到预测，另2个多卡及7个SM100实验只有编译证据。

### 重新设计及保留的未达预测记录

| 策略 | 早期结果 / 原因 | 最新对照与结果 |
|---|---|---|
| `async-copy-zero-fill` | 1.127x；partial控制减少指令，但每tile独立commit/wait及CTA同步占比高 | 两组同时4 tile共用commit/wait，仍读完整partial补零结果，1.870x（预测1.15x） |
| `ring-phase-tracking` | 0.908x；动态step生成和条件更新串行依赖，整数除法取模与增量路径总指令相近 | 结合SM90实际循环，7-stage固定步长1、任意起始位置，1.363x（预测1.10x） |
| `warp-counted-mbarrier` | 0.878x；每lane发布数据时，warp内arrival已由硬件合并发射，额外warp同步与选举增加成本 | 对应Sparse MQA sentinel，仅elected lane发布并代表32个逻辑arrival；32次普通arrival对比一次count=32，5.761x（预测1.10x） |
| `paired-query-kv-union` | 0.592x；单head/128维dot未摊薄merge kernel、branch与shared K利用成本 | 4个heads共用metadata、512维KV，重叠KV load同时消费两query，计入GPU merge开销，1.161x（预测1.15x） |
| `contiguous-kv-fastpath` | 1.016x；16KiB tile的TMA启动与索引检查占比高 | 64KiB split，warp vote检测连续性，有散乱组时仍用同一generic gather，1.136x（预测1.10x） |
| `warp-uniform-registers` | 首轮整数递推1.001x，broadcast未改变递推的register/ALU路径 | 两个math warpgroup执行实际WGMMA descriptor stage步进，基线及优化同样HGMMA数学工作、寄存器数相同，1.381x（预测1.05x） |
| `tma-cluster-multicast` | 首轮2-rank单tile 0.963x、4-rank批量 0.993x | 改为实际2-rank full/empty mbarrier phase handshake，不再每轮cluster sync，并完整消费tile，仅在最后写checksum，0.979x（预测1.10x） |
| `wgmma-scaled-accumulator-pipeline` | 2-deep wait1/promotion 1.002x；4-accumulator full-group 0.865x；按#362使用单一fence后仍为0.861x，寄存器44→92 | 改为每SM一个persistent CTA，降低跨CTA等待隐藏；同样四段FP8 WGMMA及逐段FP32缩放，0.973x（预测1.15x） |
| `quartet-hash-reduction` | 重复GMEM读1.002x；改成实际已在lane register的8组fragment值交换，1.028x，GMEM主导 | 每lane 64步动态fragment hash并归并输出，1.067x（预测1.10x），保持同样hash公式与逻辑quartet位置 |

`wgmma-scaled-accumulator-pipeline` 对应 [#362](https://github.com/deepseek-ai/DeepGEMM/pull/362) 的Hopper MXFP8路径。多accumulator保留每段独立scale与FP32加法顺序。最新SASS两组 `QGMMA.64x32x32.F32.E4M3.E4M3` 动态次数同为59,904；`WARPGROUP.DEPBAR.LE` 59,904 → 14,976，总动态warp指令1,854,840 → 1,839,864。寄存器44 → 92，耗时15.565 → 15.990 μs。源PR还将SF展开移到producer并设独立scale-ready barrier，本实验专门隔离accumulator drain；结果提示应按实测寄存器预算与工作负载选择full、two-deep或serial路径。

`tma-cluster-multicast` 最新 SASS TMA unicast 8,192 → multicast 4,096 次，保持同样2-rank拓扑、每rank的完整shared tile消费、同一full/empty协议。耗时35.855 → 36.635 μs，重复round同步开销已下降，但本shape没有达到1.10x预测。原阈值和历史结果保留；DeepGEMM SM90 heuristic还会按wave数及group boundary决定是否启用multicast。

### 关键指令与硬件证据

| 策略 | 最新实测与A/B源码级证据 |
|---|---|
| `warp-uniform-registers` | 1.381x：`R2UR` 638,976 → 2,496，HGMMA次数及30/thread寄存器相同，动态warp指令11,339,328 → 8,156,928。 |
| `wgmma-swap-ab-skinny` | 3.987x：实际非均匀FP16 M8×N64×K16，两种方向均核对完整FP32输出；`HGMMA.64x8x16.F32` 319,488 → 39,936，同一shared布局，交换方向后转置写回。PR #192 对应FP8 masked GEMM M32等小M shape。 |
| `runtime-fragment-specialization` | 1.155x： `FSEL` 5,111,808 → 0，动态指令21,747,648 → 11,494,080；边界dispatch移到K循环外。 |
| `symmetric-clamp-f32` | 2.024x：优化组用 `FMNMX.XORSIGN` 2,555,904次，`LOP3.LUT` 5,114,304 → 2,496；有限值、非负bound条件。 |
| `bf16-domain-quantization` | 1.409x：优化组 `HMNMX2.BF16_V2` 28,672、`HMUL2.BF16_V2` 32,768；寄存器55 → 40。BF16输入、pow2 SF、输出FP8 code/SF均精确核对，正常有限输入范围下缩放无中间溢出。 |
| `packed-clamp-count` | 1.142x：两个独立16-bit count无低半字进位，`LOP3.LUT` 264,192 → 131,072，寄存器19 → 17。 |
| `parallel-merge-path` | 3.536x：动态warp指令18,323,322 → 1,528,477；验证重复key、跨diagonal partition去重、两侧原slot和填充sentinel。 |
| `paired-query-kv-union` | 1.161x：动态warp指令18,939,904 → 16,229,264（logits kernel），正常计时还包括merge metadata kernel；全共享、部分共享和disjoint均校验。 |
| `async-copy-zero-fill` | 1.870x：优化组 `LDGSTS.E.BYPASS.128.ZFILL` 65,536次；动态warp指令2,019,011 → 1,189,888；所有0–4有效word都由另外lane读取校验。 |
| `contiguous-kv-fastpath` | 1.136x：优化组 `UBLKCP.S.G` 1,638次，generic `LDGSTS.E.BYPASS.128` 262,144 → 52,480，连续和散乱地址均正确。 |
| `warp-counted-mbarrier` | 5.761x：同一sentinel/单producer `SYNCS.ARRIVE.TRANS64.A1T0` 2,555,904 → `SYNCS.ARRIVE.TRANS64.ART0` 79,872。各lane独立生产的初次对照仍保留0.878x。 |
| `async-cluster-store` | 1.463x：`STAS.128` 39,936次，完整cluster同步次数约减半，接收侧transaction mbarrier保护生命周期，两rank校验16B payload。 |
| `cached-readiness-mask` | 4.252x：相同 `REDG.E.XOR.64.STRONG.GPU` 39,936次，动态warp指令7,624,656 → 5,312,838；consumer缓存当前generation已经ready的bit，64阶段之后mask完整恢复为零。 |
| `l2-streaming-eviction-hint` | 1.178x：固定16B load与L1 no-allocate，L2 sector hit rate 0.24% → 30.89%；只改变stream policy，hot数据与读取顺序相同。 |
| `atomic-counter-isolation` | 6.456x：相同262,144次动态`REDG.E.ADD.STRONG.GPU`，寄存器相同，计入相同大小的memset；仅logical counter物理stride由4B变128B，缓解同一cache line竞争。 |
| `grid-tag-counter-reset` | 1.195x：相同cooperative grid、312次`REDUX.SUM`及312次global atomic；Event包含baseline独立memset，优化kernel中CTA0发布grid tag。普通launch验证通过，CUDA Graph replay重用grid ID需要额外ready状态/epoch管理。 |
| `aligned-input-copy-elision` | 2.731x：两组同一量化kernel、相同动态warp指令5,603,592，计时包含baseline D2D复制；未对齐N1000额外检查padding fallback；端到端gain来自复制省略。 |

Blackwell `warp-fp32-native-max`、`bf16-direct-fp32-accumulate`、`shared-bulk-zero`、`tma-gather4`、`tmem-wide-load`、`tcgen05-two-cta-umma`、`packed-rs-bf16-x2` 均以 `sm_100a` 编译并生成PTX/SASS。2CTA初次编译的MMA mask参数要求寄存器操作数，修正后通过编译。没有匹配GPU，以上7个实验没有运行验证或NCU。`nvlink-alternating-barrier` 的CUDA代码已编译，需两个支持native peer atomics的互访GPU。普通host同步分段和device persistent双slot +1/-1 barrier都包含所有rank完成时间；实际跨rank正确性与性能待对应拓扑。

`quartet-hash-reduction` 最新动态 `SHFL.IDX` 2,097,152 → `SHFL.BFLY` 1,048,576，常规 `IMAD` 4,202,496 → 2,629,632，总动态指令14,442,496 → 12,877,824，寄存器22 → 18。但相同的hash终结及fragment递推仍占热循环，耗时29.729 → 27.865 μs，1.067x 未达到1.10x。不同swapAB布局的逻辑quartet和role随机位仍用CPU参考逐组核对。

新增 `packed-rs-bf16-x2` 针对源项目 `cvt_rs_bf16x2_f32`，软件基线依据被截断的16位mantissa与同一16位随机字段的加法进位，native两路BF16 cast使用相同字段；CPU参考直接计算carry，输入包含有限正常值、halfway、精确可表示值和0/全1随机字段。只有SM100编译证据。参考 [NVIDIA PTX `cvt` 指令与`.rs`舍入语义](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#data-movement-and-conversion-instructions-cvt)。
