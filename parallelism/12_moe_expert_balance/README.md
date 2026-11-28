# 任务 12 · MoE 专家并行负载均衡

**高阶 · 并行策略**。用一个小 MoE 层观察专家不均衡，再依次加上静态布局、动态重排和热点副本。没用过专家并行也可以跟做：先跑 CPU 计数，再看多卡执行。

[双 H100 测量记录](reports/README.md) · [vLLM / DeepInfer 源码对照](docs/sources.md)

**进阶实验：** [48 层 × 512 专家 EP4](docs/wide.md) · [四张 H100 的三组数据与七张图](reports/ep4/README.md) · [八张 H100：动态副本何时划算](reports/ep8/report.md)

代码不依赖 vLLM、DeepInfer 或模型权重。核心实现约 320 行 Python，另外提供实验入口、测试和画图工具。只保留这条路径：

```text
相同的逻辑 Top-k 路由
  → 选择物理槽位
  → all-to-all 发送 token
  → 各 GPU 执行本地 SwiGLU 专家
  → all-to-all 返回结果
  → 按原 Top-k 权重合并
```

## 没有 GPU，先看接收计数

安装 [uv](https://docs.astral.sh/uv/)，克隆后运行：

```bash
git clone https://github.com/zhangxin81/xin_tutorial.git
cd xin_tutorial/parallelism/12_moe_expert_balance
uv venv --python 3.12
.venv/bin/python -m moe_lab.run count --tokens 512 --steps 32
```

`count` 只用 Python 标准库，不需要安装 PyTorch。它打印每个场景的「最忙 rank 接收次数／平均 rank 接收次数」，并保存 `runs/latest/counts.json`，包括每步布局与各 rank 计数。比值 1 表示接收量相等。

这部分是路由计数实验，不能当作 GPU 耗时或吞吐数据。

要单独观察热点切换，运行 `count --scenario drift --tokens 2048 --steps 64`（前缀与上例相同）。默认种子下，整段的平均负载比为：连续分配 **1.354**、静态重排 **1.353**、动态重排 **1.093**。再看 JSON 中第 32 步热点切换和第 40 步重排前后的各卡计数，不要只看整段平均值。

## 用两张 GPU 跑真实专家计算

需要两张 CUDA GPU，建议同一台机器上的 H100。单卡可以验证代码，但没有跨卡不均衡可比较。各 GPU 容量相同，卡数需整除 `experts + extra`。

```bash
uv pip install --python .venv/bin/python -e '.[dev]'

# 先检查输出、迁移和空消息路径。
.venv/bin/python -m torch.distributed.run \
  --rdzv_backend=c10d --rdzv_endpoint=127.0.0.1:0 --local-addr=127.0.0.1 \
  --nproc_per_node=2 -m moe_lab.run check \
  --tokens 17 --hidden 64 --intermediate 128 --output runs/check

# 同一批路由比较三种布局；自动轮换执行顺序、重复三次。
.venv/bin/python -m torch.distributed.run \
  --rdzv_backend=c10d --rdzv_endpoint=127.0.0.1:0 --local-addr=127.0.0.1 \
  --nproc_per_node=2 -m moe_lab.run bench \
  --output runs/main

.venv/bin/python -m moe_lab.report runs/main
```

双击 `runs/main/report.html` 查看曲线。原始数据在 `steps.csv`，参数和软件版本在 `environment.json`，所有汇总都能由原始 CSV 重算。这里让 PyTorch 自动选取空闲的本地端口，避免与同机任务争抢固定端口。

CPU 也能检查完整通信与数值路径，换成 Gloo 后端：

```bash
.venv/bin/python -m torch.distributed.run \
  --rdzv_backend=c10d --rdzv_endpoint=127.0.0.1:0 --local-addr=127.0.0.1 \
  --nproc_per_node=2 -m moe_lab.run check --device cpu \
  --tokens 17 --hidden 32 --intermediate 64 --output runs/cpu-check
```

## 按这个顺序读代码

| 想观察什么 | 入口与代码 |
| --- | --- |
| 连续分配把多个热点放在同一卡上 | `--policy linear`；`placement.linear` |
| 用独立校准流量生成固定布局 | `--policy static`；`placement.rebalance(step_aware=False)` |
| 只用已执行 step 的计数周期重排 | `--policy dynamic`；`run.update_layout`、`layer.MoE.migrate` |
| 单个热点如何由多个权重副本分担 | `--scenario single-hot --extra 2`；`placement.physical_routes` |
| token 发到哪里、结果怎么回到原 token | `layer.MoE.forward` |
| 三块矩阵如何组成一个专家 | `layer.ffn` |
| DeepInfer 的思路在 Demo 中保留了哪些 | [源码对照](docs/sources.md) |

`static` 和 `dynamic` 都从独立的校准流量开始。静态布局随后保持不变；动态布局保留近期计数窗口，每隔 `interval` 步尝试重排，预计计数目标改善超过 5% 才搬运。主实验默认 `extra=0`，因此三种策略保存相同数量的专家。

## 热点变化后，静态布局可能失效

默认运行四种合成流量，所有策略重放相同的路由与输入：

- `stationary`：专家 0、1 较热，适合观察静态重排。
- `drift`：默认 8 个专家时，前半段专家 0、1 较热，后半段改为专家 3、6，适合观察动态恢复和搬运停顿。
- `uniform`：各专家的期望路由概率相同，作为不需要优化的对照。
- `single-hot`：只有专家 0 较热，展示单纯换位置的限制。

这里的「热」通过合成 gate logits 增加 2.0 的偏置制造；每个 token 仍先选不同的逻辑 Top-k expert，再对所选 logits 做 softmax 归一化。随机专家权重未经过训练，实验用来隔离执行机制。

热点副本另开实验，明确多付了多少显存：

```bash
.venv/bin/python -m torch.distributed.run \
  --rdzv_backend=c10d --rdzv_endpoint=127.0.0.1:0 --local-addr=127.0.0.1 \
  --nproc_per_node=2 -m moe_lab.run check \
  --tokens 17 --hidden 64 --intermediate 128 --extra 2 --output runs/check-replicas

.venv/bin/python -m torch.distributed.run \
  --rdzv_backend=c10d --rdzv_endpoint=127.0.0.1:0 --local-addr=127.0.0.1 \
  --nproc_per_node=2 -m moe_lab.run bench \
  --scenario single-hot --extra 2 --output runs/replicas
.venv/bin/python -m moe_lab.report runs/replicas
```

8 个专家增加到 10 个物理槽位，routed expert 的权重常驻量增加 25%。比较 `extra=0` 与 `extra=2` 时，必须同时看吞吐和显存。

## 指标各自回答一个问题

- **计数 max/mean**：这一步各 GPU 实际接收量有多不均衡。
- **expert_ms**：CUDA Event 测得的本地专家执行跨度，含索引和 Python 提交间隙，不等同于纯 GEMM kernel 时间。
- **step_ms**：同步计时的 MoE 整步耗时。分发、合并、统计、策略和实际权重迁移都计入；生成输入、起步 barrier、预热和 CSV 写出不计入。
- **吞吐**：全组输入 token 数除以每步最慢 rank 耗时之和。一个 Top-2 token 的两次专家调用仍只算一个输入 token。
- **migration_bytes**：广播提交的专家权重 payload 字节数，不是 NIC 或 NVLink 实测字节数。
- **peak_allocated_bytes**：PyTorch 张量峰值，包含实验输入和重排临时张量，不包含整个 CUDA context 的显存。

这个 Demo 每步都做接收计数汇总并同步，吞吐反映带观测开销的教学 MoE 层。它没有 attention、KV cache、请求调度、量化或服务接口，不能把结果换成生产模型 QPS。

## 两张 H100 上，负载更匀不总会更快

| 场景（每卡输入） | 比较 | 平均负载比 | 整层吞吐中位数（千 token/s） |
| --- | --- | ---: | ---: |
| 稳定热点，2,048 token | 连续 → 静态 | 1.702 → 1.007 | 517.5 → 588.3（+13.7%） |
| 稳定热点，64 token | 连续 → 静态 | 1.702 → 1.035 | 68.0 → 66.0（未提速） |
| 热点切换，2,048 token | 静态 → 动态 | 1.353 → 1.093 | 557.7 → 585.6（+5.0%） |

热点切换后，动态版在第 40 步重排，每轮一次；三轮测到的搬运时间在 0.80–0.92 ms，
单次广播 48 MiB 权重。稳定热点的静态版有一轮比连续基线慢，三轮都保留。
上表是同一个教学层的实测，不代表完整推理服务吞吐。
[查看每轮结果、BF16 正确性和重跑命令](reports/README.md)。

## 测试与来源

```bash
.venv/bin/python -m pytest -q
.venv/bin/python -m ruff check .
.venv/bin/python -m ruff format --check .
```

数值检查以独立的逻辑专家实现为参考，覆盖静态布局、动态迁移、迁回原布局、热点副本、空专家批量和零长度通信。CPU 使用 FP64；GPU 使用 BF16 并允许舍入误差，详细容差与最大绝对误差保存在 `check.json`。

设计参考 [vLLM](https://github.com/vllm-project/vllm) 与 [DeepInfer](https://github.com/deepseek-ai/DeepInfer) 的公开源码，具体版本与差异见 [docs/sources.md](docs/sources.md)。代码与文章使用了 AI 辅助。Apache-2.0。
