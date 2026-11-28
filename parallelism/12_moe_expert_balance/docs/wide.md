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

## 对照 DeepInfer 的放置和权重搬运

[五轮结果和数据](../reports/ep4/deepinfer/README.md)。

在同一台有 NVLink 的机器上，用 `--deepinfer-src` 加两个对照。它直接跑
DeepInfer 的公开 `policy.py` 和 `shuffle.py`，不用安装或启动完整引擎。
保留同一批输入、合成路由、BF16 权重、每卡槽位数、检查周期和 5% 门槛。

| 运行名称 | 放置策略 | 跨卡搬运 |
| --- | --- | --- |
| `dynamic` | Demo 的 Python 策略 | NCCL all-to-all |
| `upstream_policy` | DeepInfer 的放置函数 | NCCL all-to-all |
| `upstream_mirror` | 同一个 DeepInfer 放置函数 | DeepInfer 的 NVLink 权重镜像 |

`upstream_policy` 和 `upstream_mirror` 使用同样的布局变化，用来单独对照搬法。
DeepInfer 代码通过显式指定的源码目录加载；这个实验不会自动下载依赖，也不会
在镜像路径不可用时偷偷退回 all-to-all。

```bash
git init /tmp/deepinfer-eplb
git -C /tmp/deepinfer-eplb fetch --depth 1 https://github.com/deepseek-ai/DeepInfer.git a679bb86ce36e883a98a97733492b686e5b9a08e
git -C /tmp/deepinfer-eplb checkout --detach FETCH_HEAD
ep4 bench --deepinfer-src /tmp/deepinfer-eplb --tokens 512 --repeats 5 \
  --output runs/wide-deepinfer-stress.json
ep4 bench --deepinfer-src /tmp/deepinfer-eplb --tokens 512 --skew mild \
  --repeats 5 --output runs/wide-deepinfer-mild.json
```

这两条的 `migration_bytes` 都是新布局需要跨卡的专家权重大小，
不包含卡内拷贝，也不是硬件采样到的链路总字节数。镜像缓冲可复用，
初始化和首轮布局不计时。这个对照用的是 Demo 的路由、前向和重排时机，
不测 DeepInfer 服务吞吐，也未开启专家副本。

## 八卡对照：热点一直不变、换了以后持续、只出现一阵

这组单独用 `moe_lab.eplb_scenarios`，每层 512 个逻辑专家加 8 个副本槽位，
每张卡放 65 份权重。固定版在开始前按 A 流量排一次，动态版使用同一初始布局；
两个方案都用 DeepInfer 的公开放置和镜像搬运函数。另一个参考方案在 A/B 切换时
使用独立样本预先算好的布局，并把切换的搬运放在计时之外。它用来衡量换好以后的
前向时间，不代表在线方案实际吞吐。

第 32 步把热门专家换成另一批。为了做出清楚的对照，这批专家特意从 A 布局的同一
张卡上选出来。一组让它们一直热到实验结束，另一组只热 16 步，再回到 A。
动态版每隔 16 步检查，窗口为过去 8 步，保留大 Demo 的 5% 计数门槛。
初始校准和参考布局各用独立样本；正式计时每种流量循环使用固定的 16 批，
保证各版本拿到同一批输入。这些是方便复跑的合成流量，不是真实模型请求。

先按上一节准备固定提交的 DeepInfer 源码。在 **同节点八张 NVLink GPU** 上运行：

```bash
export OMP_NUM_THREADS=1 NCCL_NET_PLUGIN=none NCCL_P2P_LEVEL=NVL
.venv/bin/python -m torch.distributed.run --rdzv_backend=c10d \
  --rdzv_endpoint=127.0.0.1:0 --local-addr=127.0.0.1 --nproc_per_node=8 \
  -m moe_lab.eplb_scenarios --deepinfer-src /tmp/deepinfer-eplb \
  --output runs/eplb8.json
```

每步记录最慢 rank 的用时、算布局和搬运合计时间、跨卡所需的权重字节、
负载比和跨卡的专家分配次数。时间计入在线版的算布局和搬运，
初始布置及换回基准布局核对结果不计时。权重字节不是链路计数器读数。

大批量复测只跑持续热点。第 32 步仍切换热点，但总步数和检查间隔都与上面的实验不同：

```bash
.venv/bin/python -m torch.distributed.run --rdzv_backend=c10d \
  --rdzv_endpoint=127.0.0.1:0 --local-addr=127.0.0.1 --nproc_per_node=8 \
  -m moe_lab.eplb_scenarios --deepinfer-src /tmp/deepinfer-eplb \
  --scenario persistent --tokens 512 --steps 192 --interval 32 \
  --output runs/eplb8-large.json
```

[查看八卡结果、逐步数据和图](../reports/ep8/report.md)。
