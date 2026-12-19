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
