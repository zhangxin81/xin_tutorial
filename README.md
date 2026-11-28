# xin_tutorial — 教程配套代码

本仓库收录我写的教程/科普文章中**附带的示例代码**，每篇文章的代码独立成
一个（或多个）任务目录，**持续不定时更新**——随新文章发布、旧示例修订而
增补，不设固定发布节奏。

## 门类

任务按主题归入**门类**（category）目录；任务编号全仓库连续、按发布顺序
递增——**目录管主题，编号管顺序**，所以旧文里提到的「任务 06」永远是同
一个目录，不会因归类而变号。

| 门类 | 收录范围 | 任务 |
|---|---|---|
| [`communication/`](communication/) | **通信**：多卡互联与计算通信融合——NCCL/NVSHMEM/P2P、集合通信、copy engine | 01~04 |
| [`cuda/`](cuda/) | **CUDA**：编程模型与运行时特性——stream/event、Graph、launch 机制、内存 API、NCU 剖析 | 05~09 |
| [`kernel/`](kernel/) | **Kernel**：kernel 编写与优化——warp primitives、Triton/CUTLASS、融合策略 | 10~11 |
| `fundamentals/`（规划中） | **基础**：体系结构与系统底座——SM/warp 结构、内存层级、带宽与延迟、数值格式 | — |
| [`parallelism/`](parallelism/) | **并行策略**：模型与张量怎么切，跨卡工作量怎么分 | 12 |
| `systems/`（规划中） | **系统**：推理/训练框架机制——continuous batching、PagedAttention、KV cache 管理与调度 | — |

新任务按文章主线就近归入现有门类；规划中的门类随各自**首个任务**落地建
目录；再往后仍有装不下的新主题（如性能分析方法论、数值算法）时照此扩展，
并同步更新本表与下方索引。下一个任务编号为 13。

另有 [`references/`](references/) 目录收录第三方经典公开资料存档（非原创
任务，不占编号），收录原则与免责声明见其 README。

## 任务索引

### 通信 · communication/

| 目录 | 主题 | 来源教程 | 语言 | 额外依赖 |
|---|---|---|---|---|
| [`communication/01_stream_overlap/`](communication/01_stream_overlap/) | NCCL all-gather 与独立 GEMM 的 stream 级重叠 | 《GPU 计算与通信融合入门》第六章 | Python | PyTorch ≥2.1（带 NCCL） |
| [`communication/02_fused_peer_write_rs/`](communication/02_fused_peer_write_rs/) | GEMM+ReduceScatter：epilogue peer write 到 owner slot | 同上·第七章 | CUDA C++ | 无（仅 nvcc） |
| [`communication/03_nvshmem_warp_specialization/`](communication/03_nvshmem_warp_specialization/) | NVSHMEM 单 kernel 内通信/计算 warp 分工 | 同上·第八章 | CUDA C++ | NVSHMEM ≥2.x |
| [`communication/04_copy_engine_near_zero_sm/`](communication/04_copy_engine_near_zero_sm/) | copy engine near-zero-SM：peer DMA copy 与 SM 计算并发 | 同上·第九章 | CUDA C++ | 无（仅 nvcc） |

### CUDA · cuda/

| 目录 | 主题 | 来源教程 | 语言 | 额外依赖 |
|---|---|---|---|---|
| [`cuda/05_cuda_graph_pitfalls/`](cuda/05_cuda_graph_pitfalls/) | CUDA Graph capture/replay：三条硬约束的易错场景与修复 | 《CUDA Graph：一次录制、多次重放》 | CUDA C++ | 无（仅 nvcc，单 GPU） |
| [`cuda/06_programmatic_dependent_launch/`](cuda/06_programmatic_dependent_launch/) | PDL：同 stream 后继 kernel 提前启动与 producer/consumer 重叠 | 《在 H100 上看见 PDL》 | CUDA C++ + Python | triton demo 需 torch+triton ≥3.5 |
| [`cuda/07_gpu_concurrency_lab/`](cuda/07_gpu_concurrency_lab/) | 单卡并发组织：单/多 Stream 与多进程+MPS 在固定 P99 SLA 下的吞吐权衡 | —（独立实验，暂无配套教程） | Python + CUDA C++ | torch+transformers；MPS 需 Linux；单 GPU |
| [`cuda/08_h100_gemm_tile_hierarchy_ncu/`](cuda/08_h100_gemm_tile_hierarchy_ncu/) | 用 NCU+SASS 读出 cuBLASLt GEMM 的 threadblock/warp/thread 三级分块 | 《矩阵乘法在 H100 上是怎么分块计算的》 | CUDA C++ | 仅 nvcc+NCU；需 H100（SM90） |
| [`cuda/09_cutlass_grouped_gemm_scheduler_ncu/`](cuda/09_cutlass_grouped_gemm_scheduler_ncu/) | CUTLASS grouped GEMM 调度族选型：Pingpong vs Cooperative 的 tile/寄存器/阻塞三笔账 | 《torch 凭什么比手写 CUTLASS 快 25%？》 | CUDA C++ + Python | 仅 nvcc+NCU+torch；需 H100（SM90） |

### Kernel · kernel/

| 目录 | 主题 | 来源教程 | 语言 | 额外依赖 |
|---|---|---|---|---|
| [`kernel/10_b200_fused_add_rmsnorm_ncu/`](kernel/10_b200_fused_add_rmsnorm_ncu/) | B200 上 fused add+RMSNorm 的完整优化阶梯：Triton→CUTE DSL→CUDA C++→CUDA Graph，含 TMA/cache hint/inline PTX 等负例与 NCU 分析全流程 | 《24 小时冲上 NVIDIA kernel 榜单第 15：一次 Agent 自动寻优的完整拆解》（待发布） | Python + CUDA C++ | torch+triton；021 需 CUTLASS Python DSL；NCU 采集需 B200 |
| [`kernel/11_ft_layernorm_reduction_paths_ncu/`](kernel/11_ft_layernorm_reduction_paths_ncu/) | LayerNorm 三条归约路径（block 两遍 / warp-per-row / 联合矩）的 H20 实测与 NCU 对账：BAR.SYNC 4/2/0 与源码同步账一致，消减误差 max_abs 1706 的机制复现 | 《FasterTransformer v5.3 中的 normalization 优化：少同步、少归约，以及数值代价》（待发布） | CUDA C++ | 仅 nvcc+NCU；单 GPU |

### 并行策略 · parallelism/

| 目录 | 主题 | 难度 | 语言 | 额外依赖 |
|---|---|---|---|---|
| [`parallelism/12_moe_expert_balance/`](parallelism/12_moe_expert_balance/) | MoE 专家并行负载均衡：连续摆放、静态重排、动态迁移与热点副本 | 高阶，CPU 计数可直接入门 | Python | 计数仅标准库；通信验证需 PyTorch；GPU 实验需同机两卡 |

各门类关注的问题不同：

- **通信**：01~04 合起来覆盖跨 GPU 计算通信融合的四种粒度（从粗到细）：
  stream overlap → GEMM prologue/epilogue 融合 → kernel 内 warp 分工 →
  copy engine 硬件卸载；
- **CUDA**：05、06 聚焦 kernel 交界处的开销（05 管 host 侧提交开销，06 管
  device 侧 kernel 间空档），07 再往上一层比单卡并发组织（多 Stream / 多进程
  +MPS）在固定 P99 SLA 下的吞吐上限；08 则往下钻进 kernel 内部，用 NCU 指令
  证据读出库 GEMM 的三级分块设计；09 用同一套 NCU 方法回答"同一份 CUTLASS，
  调度族和 tile 该怎么选"。全部单 GPU 即可运行；
- **Kernel**：10 从零打完一条真实算子（fused add+RMSNorm）的优化阶梯——
  先锁语义（两个 BF16 舍入点），再从官方 Triton 基线一路走到 CUDA Graph，
  正例与负例同样留档，NCU 报告贯穿每个版本的去留判断；11 则把"纸面账对
  SASS"的方法用到 LayerNorm 三条归约路径上，同步/指令/DRAM 三笔账逐一对
  实测，连消减误差的退化机制都能从数字里读出来。单 GPU 即可运行；
- **并行策略**：12 把同一批 MoE 路由交给三种专家布局，分别看 rank 接收计数、专家计算与整步时间。CPU 可以先复现热点和迁移决策，两张 GPU 才能测跨卡效果。

## 使用方式

**每个任务目录完全独立**：有自己的 README（环境要求、配置、运行方法、参数、
正确性校验、profiling 命令）和自己的环境配置（Python 任务带 `pyproject.toml`，
CUDA 任务带 `build_and_run.sh` 一键构建脚本）。任务之间互不依赖，进入对应
目录按其 README 操作即可，例如：

```bash
cd communication/01_stream_overlap && cat README.md    # 环境要求与运行方法
cd communication/02_fused_peer_write_rs && ./build_and_run.sh
```

通用硬件底线：除特别说明外，任务需要同一节点 ≥2 张支持 P2P 的 NVIDIA GPU；
是否真的发生计算通信重叠，建议用 Nsight Systems 看 GPU timeline（各任务
README 里有对应的 nsys 命令）。

所有示例强调**可理解、可检查、可观测**（自带正确性校验与计时输出），定位是
教学，不替代 NCCL、CUTLASS、DeepEP 或生产级 fused kernel。

## 更新记录

不定期更新；新任务目录上线或已有任务修订都会记在这里。

- 2026-11-28：新增高阶任务 12_moe_expert_balance（`parallelism/`）：复现 MoE 专家并行不均衡，比较静态重排和动态迁移，另有热点副本实验。附[双 H100 测量记录](parallelism/12_moe_expert_balance/reports/README.md)。
- 2026-08-24：初始发布。任务 01~04（配套《GPU 计算与通信融合入门：术语、
  资源模型与四套可运行代码》），每个任务独立目录、独立环境说明。
- 2026-09-02：新增任务 05_cuda_graph_pitfalls（配套《CUDA Graph：一次录制、
  多次重放》）：capture/replay 的三条硬约束各构造一个可复现 bug 与对应修复，
  附启动开销对比；单 GPU 即可运行。
- 2026-09-07：新增任务 06_programmatic_dependent_launch（配套《在 H100 上
  看见 PDL》）：CUDA C++ 与 Triton 双版本 producer/consumer 重叠 demo。
- 2026-09-08：新增任务 07_gpu_concurrency_lab（`cuda/`）：单 Stream / 多
  Stream / 多进程+MPS 三种并发组织在固定 P99 SLA 下的单卡吞吐对比基准，含
  block slot 占用微基准与多 Stream 输出一致性检查；单 GPU 可运行。
- 2026-09-08：建立门类目录结构：01~04 移入 `communication/`，05、06 移入
  `cuda/`，任务编号不变、git 历史保留；同时规划 `kernel/`、`fundamentals/`、
  `parallelism/`、`systems/` 四个门类，各自随首个任务落地。
- 2026-09-09：新增任务 08_h100_gemm_tile_hierarchy_ncu（`cuda/`，配套
  《矩阵乘法在 H100 上是怎么分块计算的》）：cuBLASLt 8192³ BF16 GEMM 的
  NCU 剖析，从 kernel 名、Launch Statistics、SASS 指令与 TMA 流量四路证据
  交叉验证 threadblock/warp/thread 三级 tile，附已验证采集的证据文件。
- 2026-09-23：新增任务 10_b200_fused_add_rmsnorm_ncu（新建 `kernel/` 门类，
  配套《24 小时冲上 NVIDIA kernel 榜单第 15》：B200 上 fused add+RMSNorm 从官方
  Triton 基线到 CUDA Graph 的完整版本阶梯，含 NCU 采集/分析脚本与已验证
  报告，TMA、cache hint、inline PTX、benchmark-aware 缓存等负例一并留档）。
- 2026-09-11：新增任务 09_cutlass_grouped_gemm_scheduler_ncu（`cuda/`，配套
  《torch 凭什么比手写 CUTLASS 快 25%？》）：CUTLASS grouped GEMM 在
  Pingpong 与 Cooperative 两套调度族间的选型实证——tile 账（80 vs 320 个
  输出 tile 对 132 个 SM）、寄存器账（累加器 256 regs 上限）与 Warp State
  阻塞构成（Barrier vs Long Scoreboard）；附 torch 对比基准与 NCU 采集/
  解析脚本（profiling 产物按规范写在仓库外 worker_results/）。
- 2026-09-24：新建 `references/` 目录（第三方经典资料存档，不占任务编号），
  首份收录 Mark Harris《Optimizing Parallel Reduction in CUDA》讲稿
  （CUDA 并行归约 7 级优化经典教程，版权归 NVIDIA 所有，仅供学习交流，
  侵权请联系删除）。
- 2026-09-29：新增任务 11_ft_layernorm_reduction_paths_ncu（`kernel/`，配套
  《FasterTransformer v5.3 中的 normalization 优化》）：LayerNorm 三条归约
  路径（block 两遍 / warp-per-row / 联合矩）的 H20 实测与 NCU 对账——SASS
  `BAR.SYNC` 4/2/0 与源码同步账逐条对上，动态指令数 32%/81%，DRAM 读不随
  遍历数变化的 L2 解释，联合矩消减误差 max_abs≈1706 的机制复现；附 Event
  计时/误差/NCU 完整证据文件（raw.csv、SASS 反汇编入库）。
- 2026-09-29：`references/` 收录第二份资料：NVIDIA《Faster Transformer for
  Giant NLP Model Inference》培训讲义（BoYang Hsueh，2023-02-09，56 页），
  即任务 11 配套文章的原始出处——normalization 三条路径、GEMM 累加类型、
  K/V cache 与 INT8 weight-only 量化都在其中；仅供学习交流，版权归原作者
  所有，侵权请联系删除。

## 参考资料

- 2026-09-24 起新增 [`references/`](references/) 目录：存档第三方经典公开
  资料（讲稿、论文等），仅供学习交流，版权归原作者所有，侵权请联系删除。

## License

MIT。任务 12 保留其独立的 [Apache-2.0 许可证](parallelism/12_moe_expert_balance/LICENSE)。
