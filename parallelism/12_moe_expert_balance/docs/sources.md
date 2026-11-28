# 从源码到教学实现

这份 Demo 用 PyTorch 重写了一个 MoE 层，没有裁剪、打包完整推理引擎。主体只有逻辑路由、物理槽位、token 分发、SwiGLU 专家计算和结果合并。这样读者不需要先弄懂模型加载器、KV cache 或服务调度器。

下面的计数和广播说明针对入门版。48 层版本另有[直接运行 DeepInfer 放置函数和 NVLink 搬运代码的对照](wide.md#对照-deepinfer-的放置和权重搬运)。

## 静态布局参考 vLLM 的装箱方法

[vLLM DefaultEplbPolicy](https://github.com/vllm-project/vllm/blob/09a982f0f1fa401f9a26472984ee09c5ecf84695/vllm/distributed/eplb/policy/default.py) 中的 `balanced_packing` 按负载降序，把专家分给当前最轻、仍有槽位的 GPU。Demo 的 `rebalance(..., step_aware=False)` 先把历史计数相加，再尝试每个未满的 GPU，选择预计最忙 GPU 接收量最小的放法。每卡槽位数相等。

## 动态布局保留 DeepInfer 的逐 step 目标

主要参考 [DeepInfer policy.py](https://github.com/deepseek-ai/DeepInfer/blob/a679bb86ce36e883a98a97733492b686e5b9a08e/deepinfer/model_executor/eplb/policy.py)。

对固定的一层，`history[s][e]` 表示第 s 步逻辑专家 e 收到的 token 次数。副本数为 `copies[e]`，每份副本的预计负载取 `history[s][e] / copies[e]`。

额外副本逐个分配，每次尝试复制各专家，选择下式最小的候选：

```text
sum_s max_e(history[s][e] / copies[e])
```

副本确定后，按每份副本的累计负载降序，依次尝试放到未满的 GPU，比较：

```text
sum_s max_rank(sum_{physical slot on rank}(history[s][logical] / copies[logical]))
```

Demo 用普通 Python 循环把两个目标直接写出来。它没有搬用 DeepInfer 的张量化候选计算和打破并列值的方法，并列时按 ID 顺序决定；因此不能假定它在所有输入上生成与 DeepInfer 完全相同的布局。这两个方法都是贪心近似，不保证全局最优。

## 实际接收计数决定下一次重排

[DeepInfer EPLB runtime](https://github.com/deepseek-ai/DeepInfer/blob/a679bb86ce36e883a98a97733492b686e5b9a08e/deepinfer/model_executor/eplb/__init__.py) 从物理槽位计数恢复逻辑专家计数，再在 EP 组中汇总。Demo 同样从接收端的槽位计数出发，按当前映射相加，再 `all_reduce`。窗口只包含已经执行过的 step，不包含下一批流量。

Demo 为了逐步观测，每个 step 都汇总计数；DeepInfer 在重排时汇总窗口。Demo 增加了计数目标改善超过 5% 才搬运的门槛，并让同一卡上保留的专家尽量不换槽位。这些是教学实现的选择，不是 DeepInfer 的默认行为。

## 权重先搬完，布局才生效

[DeepInfer shuffle.py](https://github.com/deepseek-ai/DeepInfer/blob/a679bb86ce36e883a98a97733492b686e5b9a08e/deepinfer/model_executor/eplb/shuffle.py) 包含通用批量 P2P 和同一 NVLink 域的镜像搬运。Demo 用容易读的同步广播：从旧持有者取权重，搬给新槽位，完成后才更新布局。它搬运的是实际 GPU 张量，没有按新 expert ID 在 GPU 上重新生成随机权重。

Demo 保留旧权重直到新布局完整，可能同时存在旧、新槽位及单个专家的临时缓冲。它不实现异步重排、量化 scale、CUDA Graph、网络拓扑感知或故障恢复。原型中的内部服务数据与部署参数没有进入这个公开实验。

## 路由副本的方式刻意简化

Demo 按每个来源 rank 中、同一逻辑 expert 的出现次数轮转选择副本，单个来源的各副本接收次数最多相差一次。DeepInfer 的普通 gate 路径使用来源 rank 和 token 索引取模。两者都先确定逻辑 expert 和权重，再决定物理位置；同一份逻辑结果不会因为有副本而重复加进输出。

PyTorch 通信接口见 [Distributed communication](https://docs.pytorch.org/docs/stable/distributed.html)。Demo 用 `all_to_all_single` 交换 token 激活与槽位 ID，再按相反方向返回专家结果。为了便于阅读，Top-k 路由作为可复现的合成输入重放，随机专家权重没有经过训练。性能数据衡量这个带观测开销的 MoE 层，不衡量语言模型准确率或服务 QPS。
