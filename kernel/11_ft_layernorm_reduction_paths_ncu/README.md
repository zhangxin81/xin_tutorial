# 任务 11:LayerNorm 三条归约路径的实测与 NCU 对账

教程《FasterTransformer v5.3 中的 normalization 优化:少同步、少归约,以及数值
代价》配套代码。示例程序把讲义里的三条 LayerNorm 路径补成可编译、可校验、
可压测的单文件 CUDA 程序,再用 Nsight Compute 把每条路径的成本账核对到 SASS
指令级:

- `block2`:block-per-row,先均值、后中心二阶矩的稳定两遍法(讲义基线);
- `warp`:warp-per-row,仍两遍统计,但统计量不出 warp,整条 kernel 0 次
  `__syncthreads()`;
- `joint`:block-per-row,一遍遍历同时归约 `sum(x)` 与 `sum(x²)`,方差用
  E[x²] − E[x]²。

一句话:**讲义里的"4 warpReduce + 4 sync / 2 warpReduce + 2 sync / 0 sync"
不是纸面账——SASS 里真能数出 4 / 2 / 0 条 `BAR.SYNC`。**

## 文件

| 文件 | 内容 |
|---|---|
| `src/layernorm_compare.cu` | 三条 kernel + CPU double 参考 + 误差统计(max_abs/rms/nonfinite)+ CUDA Event 计时 + nominal GB/s |
| `build_and_run.sh` | 一键构建 + 三个实验配置冒烟运行 |
| `scripts/profile_ncu.sh` | NCU 采集三条 kernel(`--launch-skip 20 --launch-count 1 --set full`)并导出 raw.csv / sass.txt / ncu_summary.md,产物默认写在仓库外 `worker_results/` |
| `scripts/summarize_results.py` | 从 benchmark stdout 与 NCU 导出文件生成汇总表 |
| `reports/` | 一次已验证采集(2026-09-28,H20,CUDA 12.9,NCU 2025.2.1)的证据文件,教程中所有数字的出处 |

`reports/` 下 `benchmark_stdout.txt` 是三组实验的原始 stdout;`env.txt` 记录
环境版本;`ncu/*.raw.csv` 是 `--page raw --csv` 导出的指标宽表,`ncu/*.sass.txt`
是带计数器的 SASS 反汇编(本任务文件不大,完整入库,与任务 08 的策略不同),
`ncu/sass_bar_sync_shfl_excerpt.txt` 是 `BAR.SYNC`/`SHFL` 行的速查摘录。
用 `scripts/summarize_results.py reports` 可从这些文件原样复算出
`ncu_summary.md`。

## 实测数据速查(H20,FP32)

**Event 计时**(300 iter 平均,warmup 50):

| shape | 输入 | block2 ms | warp ms | 加速比 | joint ms | 加速比 |
|---|---|---:|---:|---:|---:|---:|
| 4096×1024 | N(0,1) | 0.019677 | 0.010628 | 1.85× | 0.016745 | 1.18× |
| 65536×128 | N(0,1) | 0.163278 | 0.030320 | 5.39× | 0.138834 | 1.18× |
| 4096×1024 | 10000+N(0,1) | 0.019683 | 0.010719 | 1.84× | 0.016757 | 1.18× |

**NCU**(4096×1024 单发采集):

| kernel | NCU 时长 us | 动态指令 `inst_executed` | `BAR.SYNC` 静态 | `SHFL` 静态 | DRAM 读 MB | L2 命中率 | SM 吞吐 % |
|---|---:|---:|---:|---:|---:|---:|---:|
| block2 | 26.272 | 6,623,232 | 4 | 30 | 16.786 | 51.9% | 44.6 |
| warp | 13.568 | 2,150,400 | 0 | 12 | 16.788 | 63.7% | 29.3 |
| joint | 23.552 | 5,353,472 | 2 | 30 | 16.785 | 53.0% | 40.5 |

**消减压力场景**(10000+N(0,1),对 CPU double 参考的输出误差):

| kernel | max_abs | rms |
|---|---:|---:|
| block2 | 0.00137 | 0.00044 |
| warp | 0.00157 | 0.00047 |
| joint | 1706.34 | 214.08 |

## 核心证据:账怎么对上

1. **同步账**:源码里 block2 有 4 处 `__syncthreads()`(`block_reduce_sum`
   内部 1 处 ×2 + 发布均值/倒数标准差各 1 处),joint 有 2 处
   (`block_reduce_pair` 内部 1 处 + 发布 1 处),warp 有 0 处。SASS 静态指令
   正好数出 `BAR.SYNC` 4 / 2 / 0 条,与讲义的纸面账一致。
2. **指令账**:去掉跨 warp 归约与 shared memory 发布后,warp 的动态指令数
   只有 block2 的 32%;joint 合并两条 block reduction,省约 19%。warp 的静态
   `SHFL` 从 30 条降到 12 条:剩下的是两条 warp 内归约循环(各 5 条)+ 两次
   lane 0 广播。
3. **DRAM 账"骗人"**:三条 kernel 的 DRAM 读都是 16.79 MB ≈ 一份输入——
   16 MB 工作集基本驻留 L2(命中率 52%~64%),"少一次输入遍历"省的是 L2
   访问和指令发射,不是 DRAM 流量。这正是 joint 只有 1.18× 而 warp 有 1.85×
   的原因:warp 砍掉的是最贵的 block-wide barrier 等待,joint 砍掉的是便宜的
   L2 往返。
4. **短行场景**(65536×128):block-per-row 启动 256 线程只用到 128 个(一半
   线程空转)还要过 4 次 barrier,nominal GB/s 只有 616;warp-per-row 每个
   lane 摊 4 个元素、0 barrier,拿到 5.39×。
5. **消减机制**:offset=10000 时 E[x²]≈1e8,FP32 在 1e8 的 ulp≈8,算出的
   方差可能为负,被 `fmaxf(·, 0)` 钳到 0,`inv_std` 退化为
   `rsqrtf(ε)≈316`,|x−mean|≈5 的元素被放大到千位量级——实测 max_abs
   1706 正是这个机制给出的量级。两遍法也不是零误差(sum≈4e7,ulp≈4,误差从
   7.5e-7 涨到 1.4e-3),但不爆炸。

## 数据口径注意

- `nominal GB/s` 按"算法读写遍数×元素数×4B÷实测时长"估算,仅供同一程序内
  对比。warp 路径在 4096×1024 上报出 4736 GB/s,超过 H20 的 HBM 标称带宽
  (4.0 TB/s),恰恰说明工作集留在 L2、瓶颈不在 DRAM。
- NCU 时长(26.3 us)系统性高于 Event 计时(19.7 us):NCU 锁频、replay 并
  附加采集开销。NCU 用来读结构与指令证据;延迟结论以 CUDA Event 为准。
- 正确性参考是 CPU double 逐元素计算;误差口径是输出值(不是统计量)的
  max_abs / rms。加速比均相对 block2。

## 环境要求

| 项 | 要求 |
|---|---|
| GPU | 任意 ≥1 张 NVIDIA GPU(`__shfl_*_sync` 需 Volta 及以后;实测为 H20/SM90) |
| CUDA Toolkit | ≥11.x,`nvcc`(实测 12.9) |
| Nsight Compute | ≥2025.x CLI,仅 `profile_ncu.sh` 需要;读性能计数器需相应权限 |
| Python | ≥3.8,仅 `summarize_results.py` 用(标准库) |

## 构建与运行

```bash
cd kernel/11_ft_layernorm_reduction_paths_ncu
./build_and_run.sh    # 构建 + 三个配置冒烟(50 iter)

# 与实测记录同参数的完整运行(300 iter):
./build/layernorm_compare --rows=4096 --cols=1024 --iters=300 --warmup=50
./build/layernorm_compare --rows=65536 --cols=128 --iters=300 --warmup=50
./build/layernorm_compare --rows=4096 --cols=1024 --iters=300 --warmup=50 \
  --offset=10000 --scale=1

# 只跑单条 kernel(供 NCU 采集):
./build/layernorm_compare --rows=4096 --cols=1024 --iters=40 --warmup=20 \
  --kernel=warp   # all | block2 | warp | joint
```

默认按 `sm_90` 编译;其他架构用 `CUDA_ARCH=sm_80 ./build_and_run.sh` 覆盖。

## Profile

```bash
./scripts/profile_ncu.sh
# 产物默认在 仓库外 ../../../worker_results/layernorm_reduction_paths_ncu_<UTC>/
# 可用 OUT_DIR=<dir> 或 RUN_TAG=<tag> 覆盖;NCU_BIN 指定 ncu 路径。
```

采完后在产物目录内运行
`python3 <repo>/kernel/11_ft_layernorm_reduction_paths_ncu/scripts/summarize_results.py <产物目录>`
生成 `ncu_summary.md`。`reports/` 里提交的就是这样一次采集的完整证据。
