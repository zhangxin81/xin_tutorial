# 八张 H100：固定副本与动态副本

[读实验报告](report.md) · [复跑命令](../../docs/wide.md#八卡对照热点一直不变换了以后持续只出现一阵)。

从 `report.md` 开始读。每组数值都保留逐步记录和三轮结果：

- `data/eplb8.json`：每卡 32 个 token、三种热点持续方式。
- `data/eplb8-large.json`：每卡 512 个 token、持续热点的单独复测。
- `figures/`：负载比、逐步耗时、相对固定版的累计时间差。

用任务 12 的 Python（安装 `.[dev,wide]`）在解压目录重画：

```bash
/path/to/xin_tutorial/parallelism/12_moe_expert_balance/.venv/bin/python \
  plot_scenarios.py --font /path/to/chinese-font.ttf
```

画图不需要 GPU。模型形状参考 Qwen3.8 Flash Next；实际运行的是随机 BF16 权重
和合成路由，不包含模型服务的性能数据。
