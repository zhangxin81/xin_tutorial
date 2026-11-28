# 双 H100 测量记录

两张同机 H100 80 GB HBM3（NVLink，`nvidia-smi topo -m` 显示 NV18）；
Python 3.12.4、PyTorch 2.14.0+cu130、CUDA 13.0、NCCL 2.30.7。
[测量所用代码](https://github.com/zhangxin81/xin_tutorial/tree/a8d9c56edb62233083559aa8099db36d2424e948/parallelism/12_moe_expert_balance)。

## 吞吐中位数与三轮结果

单位是**千输入 token/s**。每格为三轮的中位数，括号内依次为第 0、1、2 轮；
未剔除离群步。每轮先预热 5 步，再计时 64 步。三种策略在各轮轮换执行顺序。
每个场景下，三种策略使用相同的路由和输入向量。

| 流量 / tokens 每卡 / 额外槽位 | 连续分配 | 静态分配 | 动态分配 |
| --- | ---: | ---: | ---: |
| 稳定热点 / 2,048 / 0 | 517.5（485.3、517.5、539.1） | 588.3（419.9、588.3、592.2） | 594.6（588.9、594.6、599.0） |
| 热点切换 / 2,048 / 0 | 559.5（552.8、579.1、559.5） | 557.7（550.6、572.2、557.7） | 585.6（585.6、578.7、589.0） |
| 均匀 / 2,048 / 0 | 591.6（474.5、591.6、603.2） | 590.4（441.9、590.4、600.9） | 592.2（586.5、592.2、592.9） |
| 单热点 / 2,048 / 0 | 568.1（515.7、569.4、568.1） | 566.3（563.5、566.3、577.5） | 561.5（555.2、575.6、561.5） |
| 单热点 / 2,048 / 2 | 581.5（490.3、581.5、581.5） | 578.6（431.1、581.3、578.6） | 571.5（576.9、571.3、571.5） |
| 稳定热点 / 64 / 0 | 68.0（54.8、68.0、68.1） | 66.0（59.1、66.4、66.0） | 65.7（66.1、65.7、65.1） |

吞吐按每轮输入 token 总数除以耗时计算，每步取最慢 rank 的耗时再相加。
计时包括分发、专家计算、结果合并、统计、在线策略计算和迁移；
预热、输入生成、起步 barrier、数据写出不计时。稳定热点的大批量实验中，
静态布局有一轮出现了约 159 ms 的长步。因此 **+13.7%** 描述三轮中位数的差，
不是三轮都变快，也不能外推到模型服务。

![相同层在稳态和流量切换时的三轮实测速率](../docs/figures/h100-throughput.png)

柱为中位数，点为各轮实测。热点切换还可以先用 CPU 看逐步接收量；这张图只计数，不计时：

![CPU 计数：静态布局在第 32 步失效，动态布局在第 40 步恢复](../docs/figures/drift-counts.png)

前 40 步静态和动态线重合。第 40 步动态布局改为 4,135 / 4,057 次接收，
静态布局还是 6,915 / 1,277 次。GPU 的关键步计数与这两个快照一致。

## 数据文件

[`h100-summary.json`](h100-summary.json) 保存由 GPU 实验的逐 rank CSV
经 [`moe_lab.report`](../moe_lab/report.py) 算出的汇总、热点切换的关键步和
BF16 正确性检查，**不包含完整的逐 rank 原始 CSV**。

- `cases.main`：四种流量，每卡 2,048 个 token，8 个专家，Top-2，输入维度 1,024，
  中间维度 2,048，无额外槽位。热点切换另给前半段 A 和后半段 B 的统计。
- `cases.small`：稳定热点、每卡 64 个 token，其余同上。
- `cases.replicas`：单热点，加 2 个物理槽位。每张卡的 BF16 专家常驻权重从
  48 MiB 增到 60 MiB，不含通信缓冲和临时权重。`linear` 在这个配置也有副本。
- `drift_snapshots`：每轮各布局的关键步。动态布局每轮在第 40 步重排一次，
  单次广播的权重大小为 48 MiB。按毫秒记录迁移区间和整步时间，
  `migration_bytes` 不是 NVLink 的实测流量。
- `correctness`：双卡对照逻辑专家参考实现；额外槽位 0 / 2 两个配置均通过。
  每种配置每卡 17 个 token，输入维度 64，中间维度 128，每卡 10 次前向，
  BF16 最大绝对误差为 0。

## 重跑

在任务目录按照 [README](../README.md) 装好依赖。用测量时的通信选项启动同机双卡：

```bash
export OMP_NUM_THREADS=1 NCCL_NET_PLUGIN=none NCCL_P2P_LEVEL=NVL
run() {
  .venv/bin/python -m torch.distributed.run \
    --rdzv_backend=c10d --rdzv_endpoint=127.0.0.1:0 --local-addr=127.0.0.1 \
    --nproc_per_node=2 -m moe_lab.run "$@"
}

run check --tokens 17 --hidden 64 --intermediate 128 --output runs/check
run check --tokens 17 --hidden 64 --intermediate 128 --extra 2 --output runs/check-replicas
run bench --output runs/main
run bench --tokens 64 --scenario stationary --output runs/small
run bench --scenario single-hot --extra 2 --output runs/replicas

.venv/bin/python -m moe_lab.report runs/main
```

各实验的结果留在各自的 `runs/` 子目录，内有完整 `steps.csv` 和 `environment.json`。
`moe_lab.report` 也可对 `runs/small` 和 `runs/replicas` 生成图表。
