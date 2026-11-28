"""Compare fixed and online EPLB with an equal number of expert copies."""

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np

from .deepinfer_eplb import Layout, Mirror, load
from .placement import linear
from .wide import forward, histogram, split_plan

SCENARIOS = ("steady", "persistent", "brief")
POLICIES = ("fixed", "online", "ahead")


def phase(scenario, step, switch, burst):
    if scenario == "steady" or step < switch:
        return 0
    return int(scenario == "persistent" or step < switch + burst)


def make_batches(a, hot, seed, size):
    rng = np.random.default_rng(seed)
    bias = np.zeros((a.layers, a.experts), dtype=np.float32)
    np.put_along_axis(bias, hot, a.bias, axis=1)
    out = []
    for _ in range(size):
        logits = rng.gumbel(size=(a.layers, a.ranks * a.tokens, a.experts)).astype(
            np.float32
        )
        logits += bias[:, None, :]
        ids = np.argpartition(logits, -a.topk, axis=-1)[..., -a.topk :].copy()
        act = np.take_along_axis(logits, ids, axis=-1)
        weights = np.exp(act - act.max(-1, keepdims=True))
        weights /= weights.sum(-1, keepdims=True)
        out.append((ids, weights, histogram(ids, a.experts)))
    return out


def prepare(a, planner):
    rng = np.random.default_rng(a.seed)
    warm = np.array(
        [rng.choice(a.experts, size=a.hot, replace=False) for _ in range(a.layers)]
    )
    calibrate = make_batches(a, warm, a.seed + 1, a.window)
    history = [r[2] for r in calibrate]
    fixed = planner(history)
    # A controlled shift: B's hot experts start together on one card in the A layout.
    cold = []
    for layer, rows in enumerate(fixed):
        choices = sorted({e for e in rows[layer % a.ranks]} - set(warm[layer]))
        if len(choices) < a.hot:
            raise ValueError("Not enough distinct cold experts for the hot set")
        cold.append(rng.choice(choices, size=a.hot, replace=False))
    cold = np.array(cold)
    ahead = planner([b[2] for b in make_batches(a, cold, a.seed + 2, a.window)])
    batches = [
        make_batches(a, hot, a.seed + 3 + index, a.pool)
        for index, hot in enumerate((warm, cold))
    ]
    return history, (fixed, ahead), batches


def count_stats(a, batch, layout, phase_id):
    ids = batch[0]
    ratios = []
    cross = 0
    for layer in range(a.layers):
        _, _, mat = split_plan(ids[layer], layout[layer], a.ranks, a.extra)
        loads = mat.sum(0)
        ratios.append(float(loads.max() / loads.mean()))
        cross += int(mat.sum() - mat.trace())
    return dict(phase=phase_id, ratio=float(np.mean(ratios)), cross=cross)


def bench(a, upstream):
    import torch
    import torch.distributed as dist

    if int(os.environ["LOCAL_WORLD_SIZE"]) != a.ranks:
        raise ValueError("All ranks must be on the same NVLink node")
    rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(rank)
    dev = torch.device("cuda", rank)
    dist.init_process_group("nccl")
    try:
        planner = Layout(upstream[0], dev, a, torch)
        calibration, layouts, pools = prepare(a, planner)
        dtype = torch.bfloat16
        base = [linear(a.experts, a.ranks, a.extra) for _ in range(a.layers)]
        width = 3 * a.hidden * a.mid
        cap = len(base[0][rank])
        g = torch.Generator(device=dev)
        weights = []
        for layer in range(a.layers):
            w = torch.empty((cap, width), device=dev, dtype=dtype)
            for slot, expert in enumerate(base[layer][rank]):
                g.manual_seed(a.seed + 1 + layer * a.experts + expert)
                w[slot].normal_(std=0.02, generator=g)
            weights.append(w)
        x = (
            torch.randn(
                (a.tokens, a.hidden),
                device=dev,
                dtype=dtype,
                generator=g.manual_seed(a.seed + rank),
            )
            * 0.1
        )
        mirror = Mirror(upstream[1], weights[0], a.ranks, torch, dist)
        sl = slice(rank * a.tokens, (rank + 1) * a.tokens)
        current = base
        rows = []

        def replace(new):
            nonlocal current
            bytes_ = mirror.replace(weights, current, new)
            current = new
            return bytes_

        def run(batch):
            ids, mix, _ = batch
            y = x
            for layer in range(a.layers):
                y = y + forward(
                    y,
                    weights[layer],
                    ids[layer],
                    mix[layer][sl],
                    current[layer],
                    rank,
                    a,
                    torch,
                    dist,
                )
            return y

        scenarios = SCENARIOS if a.scenario == "all" else (a.scenario,)
        if rank == 0:
            print(
                "EPLB8_START",
                a.layers,
                a.experts,
                a.ranks,
                a.extra,
                a.steps,
                flush=True,
            )
        for scenario in scenarios:
            for rep in range(a.repeats):
                order = POLICIES[rep % 3 :] + POLICIES[: rep % 3]
                for policy in order:
                    hist = list(calibration)
                    replace(layouts[0])
                    previous_phase = 0
                    run(pools[0][0])
                    for step in range(a.steps):
                        index = phase(scenario, step, a.switch, a.burst)
                        batch = pools[index][step % a.pool]
                        if policy == "ahead" and index != previous_phase:
                            replace(layouts[index])
                        previous_phase = index
                        dist.barrier()
                        torch.cuda.synchronize()
                        start = time.perf_counter()
                        change = 0
                        plan_s = 0.0
                        if policy == "online" and step and step % a.interval == 0:
                            new = planner(hist, current)
                            plan_s = time.perf_counter() - start
                            change = replace(new)
                            torch.cuda.synchronize()
                        setup_s = time.perf_counter() - start
                        out = run(batch)
                        torch.cuda.synchronize()
                        total = time.perf_counter() - start
                        if change or step in (0, a.switch):
                            # Check output against the same input on the base layout.
                            alternative = current
                            replace(base)
                            torch.testing.assert_close(
                                run(batch), out, atol=0.0005, rtol=0.01
                            )
                            replace(alternative)
                            if rank == 0:
                                print(
                                    "EPLB8_CHECK",
                                    scenario,
                                    rep,
                                    policy,
                                    step,
                                    flush=True,
                                )
                        stats = torch.tensor(
                            [total, setup_s, plan_s], device=dev, dtype=torch.float64
                        )
                        dist.reduce(stats, 0, op=dist.ReduceOp.MAX)
                        hist = [*hist[1:], batch[2]]
                        if rank == 0:
                            elapsed, setup, plan = stats.tolist()
                            row = dict(
                                scenario=scenario,
                                policy=policy,
                                repeat=rep,
                                step=step,
                                bytes=change,
                                ms=elapsed * 1000,
                                setup_ms=setup * 1000,
                                plan_ms=plan * 1000,
                                **count_stats(a, batch, current, index),
                            )
                            rows.append(row)
                            print(
                                "EPLB8_STEP",
                                json.dumps(row, separators=(",", ":")),
                                flush=True,
                            )
        if rank == 0:
            a.output.write_text(json.dumps(rows, separators=(",", ":")) + "\n")
            print("EPLB8_DONE", len(rows), flush=True)
    finally:
        dist.destroy_process_group()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--deepinfer-src", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--scenario", choices=(*SCENARIOS, "all"), default="all")
    for name, default in dict(
        ranks=8,
        experts=512,
        layers=48,
        extra=8,
        topk=10,
        hidden=2560,
        mid=640,
        tokens=32,
        steps=128,
        switch=32,
        burst=16,
        interval=16,
        window=8,
        pool=16,
        hot=8,
        repeats=3,
        seed=47,
    ).items():
        p.add_argument("--" + name, type=int, default=default)
    p.add_argument("--bias", type=float, default=4.0)
    a = p.parse_args()
    if (
        min(
            a.ranks,
            a.layers,
            a.experts,
            a.extra,
            a.topk,
            a.hidden,
            a.mid,
            a.tokens,
            a.switch,
            a.burst,
            a.interval,
            a.window,
            a.pool,
            a.hot,
            a.repeats,
        )
        < 1
    ):
        p.error("Dimensions must be positive")
    if (
        (a.experts + a.extra) % a.ranks
        or a.topk > a.experts
        or a.window > a.interval
        or a.switch + a.burst >= a.steps
    ):
        p.error("Check slot divisibility, top-k, window, and phase lengths")
    import torch

    a.output.parent.mkdir(parents=True, exist_ok=True)
    upstream = load(a.deepinfer_src)
    with torch.inference_mode():
        bench(a, upstream)


if __name__ == "__main__":
    main()
