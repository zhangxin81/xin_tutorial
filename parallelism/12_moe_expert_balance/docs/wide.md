# 大场景：48 层、512 专家、EP4

[实测数据和配图](../reports/ep4/README.md)。

小例子仍是章节的起点。这个入口把工作负载放大到 48 个 routed MoE 层，每层
512 个逻辑专家、Top-10、hidden 2560、expert intermediate 640。同机四卡上
每卡每层 128 个专家，不增加副本。BF16 专家权重共 225 GiB，每卡约 56.25 GiB；
实际运行还要为通信和重排缓冲留显存。它是带真实矩阵乘法和 NCCL 的 MoE
子图重放，默认用合成路由和随机权重。它不运行模型路由器、attention、共享专家、
KV cache、投机解码或服务调度。

每层有不同热点；第 8 步改变合成输入分布。默认使用明显偏斜的压力样例；
`--skew mild` 让各层热点轻重不同，用作更温和的对照。统计形状按照
`[step, layer, logical_expert]` 保存。静态布局只用独立的校准步；
动态布局每 4 步检查此前 4 步，估计目标改善超过 5% 才重排该层。
重排时，仅跨 rank 的权重用 NCCL 搬运；同 rank 的槽位在本地整理。
计时包括在线放置和同步迁移，不包括生成路由或对照数值检查。

## 重放计数

```bash
uv pip install --python .venv/bin/python -e '.[dev,wide]'
.venv/bin/python -m moe_lab.wide count --tokens 32 --output runs/wide-count.json
```

可选的 `--trace` 接受自己的 NumPy `.npy` 文件，形状是
`[window + steps, layers, ranks * tokens, topk]`。前 `window` 步只用于校准；
后续按原顺序重放。每步输入按来源 rank 排列，单 token 的 expert ID 互异。
这个接口只接收逻辑 ID，使用等权合并，仍不执行原模型，也不是精确输出复现。

## 同机 EP4 GPU 基准

需要支持 BF16 `torch._grouped_mm` 的 CUDA PyTorch；实测使用 PyTorch 2.14.0+cu130。先用小规格验证环境，
再测完整规格；每种策略各跑三轮，轮换顺序。

```bash
export OMP_NUM_THREADS=1 NCCL_NET_PLUGIN=none NCCL_P2P_LEVEL=NVL
ep4() {
  .venv/bin/python -m torch.distributed.run --rdzv_backend=c10d \
    --rdzv_endpoint=127.0.0.1:0 --local-addr=127.0.0.1 --nproc_per_node=4 \
    -m moe_lab.wide "$@"
}
ep4 bench --tokens 24 --steps 4 --window 2 --interval 1 --layers 4 \
  --experts 32 --topk 4 --hidden 256 --mid 128 --repeats 1 --output runs/wide-smoke.json
ep4 bench --tokens 512 --output runs/wide-large.json
ep4 bench --tokens 32 --output runs/wide-small.json
ep4 bench --skew mild --tokens 512 --output runs/wide-mild.json
```

输出每步最慢 rank 的整栈毫秒数、在线布局规划、同步迁移、传给 NCCL 的跨卡权重
payload。吞吐从全组输入 token 数与整栈时间计算，同一 token 经过 48 层也只计一次。
这里测的是组合了分发、专家计算、回传的 48 层 MoE 子图，不是服务吞吐。
