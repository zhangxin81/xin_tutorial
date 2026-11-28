"""Run count-only lessons or real CPU/GPU expert parallel experiments."""

import argparse
import csv
import json
import os
import platform
import statistics
import subprocess
import time
from collections import deque
from pathlib import Path

from .placement import linear, physical_routes, rebalance, score
from .traffic import counts, routes

POLICIES = ["linear", "static", "dynamic"]


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["count", "bench", "check"])
    p.add_argument("--output", type=Path, default=Path("runs/latest"))
    p.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    p.add_argument("--ranks", type=int, default=2, help="Count mode only")
    p.add_argument("--tokens", type=int, default=2048, help="Tokens per rank")
    p.add_argument("--experts", type=int, default=8)
    p.add_argument("--topk", type=int, default=2)
    p.add_argument("--hidden", type=int, default=1024)
    p.add_argument("--intermediate", type=int, default=2048)
    p.add_argument("--steps", type=int, default=64)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--window", type=int, default=8)
    p.add_argument("--interval", type=int, default=8)
    p.add_argument("--extra", type=int, default=0, help="Extra physical slots globally")
    p.add_argument("--seed", type=int, default=7)
    p.add_argument(
        "--scenario",
        choices=["stationary", "drift", "uniform", "single-hot", "all"],
        default="all",
    )
    p.add_argument("--policy", choices=POLICIES + ["all"], default="all")
    a = p.parse_args()
    positive = [
        a.ranks,
        a.tokens,
        a.experts,
        a.topk,
        a.hidden,
        a.intermediate,
        a.steps,
        a.repeats,
        a.window,
        a.interval,
    ]
    if min(positive) < 1 or a.topk > a.experts or a.extra < 0:
        p.error("Sizes must be positive; topk <= experts; extra >= 0")
    if a.scenario in ("drift", "all") and (a.experts < 4 or a.steps % 2):
        p.error("Drift requires >=4 experts and an even step count")
    return a


def calibration(a, ranks, scenario):
    return [
        counts(
            routes(a.seed + 100, -i - 1, a.tokens * ranks, a.experts, a.topk, scenario)[
                0
            ],
            a.experts,
        )
        for i in range(a.window)
    ]


def step_routes(a, ranks, scenario, step):
    return routes(
        a.seed, step - a.steps // 2, a.tokens * ranks, a.experts, a.topk, scenario
    )


def initial_layout(a, ranks, policy, history):
    if policy == "linear":
        return linear(a.experts, ranks, a.extra)
    return rebalance(history, ranks, a.extra, step_aware=policy == "dynamic")


def update_layout(a, ranks, policy, history, layout, step):
    if policy != "dynamic" or step == 0 or step % a.interval:
        return layout
    candidate = rebalance(list(history), ranks, a.extra, previous=layout)
    # A count-based 5% hysteresis prevents moves driven by tiny sampling noise.
    return (
        candidate
        if score(history, candidate) < 0.95 * score(history, layout)
        else layout
    )


def count_run(a):
    a.output.mkdir(parents=True, exist_ok=True)
    rows = []
    scenarios = (
        ["stationary", "drift", "uniform", "single-hot"]
        if a.scenario == "all"
        else [a.scenario]
    )
    policies = POLICIES if a.policy == "all" else [a.policy]
    for scenario in scenarios:
        for policy in policies:
            history = deque(calibration(a, a.ranks, scenario), maxlen=a.window)
            layout = initial_layout(a, a.ranks, policy, history)
            for step in range(a.steps):
                new = update_layout(a, a.ranks, policy, history, layout, step)
                changed = new != layout
                layout = new
                ids, _ = step_routes(a, a.ranks, scenario, step)
                rank_counts = [0] * a.ranks
                for r in range(a.ranks):
                    local = ids[r * a.tokens : (r + 1) * a.tokens]
                    for row in physical_routes(local, layout, r):
                        for physical in row:
                            rank_counts[physical // len(layout[0])] += 1
                history.append(counts(ids, a.experts))
                row = dict(
                    scenario=scenario,
                    policy=policy,
                    step=step,
                    lb=max(rank_counts) / statistics.mean(rank_counts),
                    rank_counts=rank_counts,
                    changed=changed,
                    layout=layout,
                )
                rows.append(row)
            values = [
                r["lb"]
                for r in rows
                if r["scenario"] == scenario and r["policy"] == policy
            ]
            print(
                f"{scenario:12} {policy:7} count max/mean={statistics.mean(values):.3f}"
            )
    (a.output / "counts.json").write_text(json.dumps(rows, indent=2) + "\n")
    print("Count-only data; no measured GPU time or throughput.")


def check_run(a, torch, dist, device):
    from .layer import MoE, reference

    ranks, rank = dist.get_world_size(), dist.get_rank()
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float64
    base = linear(a.experts, ranks, a.extra)
    model = MoE(base, a.hidden, a.intermediate, device, dtype)
    generator = torch.Generator().manual_seed(a.seed + rank)
    x = torch.randn((a.tokens, a.hidden), generator=generator).to(device, dtype)
    # All-hot cases exercise zero-length messages and empty expert batches.
    cases = [
        routes(a.seed, -1, a.tokens, a.experts, a.topk, "stationary"),
        (
            [[0] * a.topk for _ in range(a.tokens)],
            [[1 / a.topk] * a.topk for _ in range(a.tokens)],
        ),
    ]
    history = calibration(a, ranks, "stationary")
    layouts = [
        base,
        rebalance(history, ranks, a.extra, step_aware=False),
        rebalance(history, ranks, a.extra),
        rebalance(calibration(a, ranks, "uniform"), ranks, a.extra),
    ]
    errors = []
    for layout in layouts + [base]:
        model.migrate(layout)
        for ids, weights in cases:
            actual, _, slots, logical = model.forward(x, ids, weights)
            expected = reference(x, ids, weights, a.experts, a.intermediate)
            tolerance = 0.025 if device.type == "cuda" else 1e-10
            torch.testing.assert_close(actual, expected, atol=tolerance, rtol=tolerance)
            if sum(logical) != a.tokens * ranks * a.topk:
                raise AssertionError("Lost or duplicated token-expert assignments")
            local = torch.tensor(sum(slots), device=device, dtype=torch.int64)
            dist.all_reduce(local)
            if local.item() != sum(logical):
                raise AssertionError("Physical and logical dispatch counts disagree")
            errors.append((actual - expected).abs().max().item())
    maximum = torch.tensor(max(errors), device=device, dtype=torch.float64)
    dist.all_reduce(maximum, op=dist.ReduceOp.MAX)
    if rank == 0:
        a.output.mkdir(parents=True, exist_ok=True)
        (a.output / "check.json").write_text(
            json.dumps(
                dict(
                    passed=True,
                    forwards_per_rank=len(errors),
                    ranks=ranks,
                    dtype=str(dtype),
                    max_abs_error=maximum.item(),
                    atol=tolerance,
                    rtol=tolerance,
                    tokens_per_rank=a.tokens,
                    hidden=a.hidden,
                    intermediate=a.intermediate,
                    extra=a.extra,
                ),
                indent=2,
            )
            + "\n"
        )
        print(
            f"CHECK PASSED: {len(errors)} forwards/rank, {ranks} ranks, "
            f"dtype={dtype}, max_abs_error={maximum.item():.6g}, extra={a.extra}"
        )


def bench_run(a, torch, dist, device):
    from .layer import MoE

    rank, ranks = dist.get_rank(), dist.get_world_size()
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    scenarios = (
        ["stationary", "drift", "uniform", "single-hot"]
        if a.scenario == "all"
        else [a.scenario]
    )
    policies = POLICIES if a.policy == "all" else [a.policy]
    generator = torch.Generator().manual_seed(a.seed + rank)
    # Data preparation is excluded; dispatch and all observed-count work are timed.
    inputs = [
        torch.randn((a.tokens, a.hidden), generator=generator).to(device, dtype)
        for _ in range(4)
    ]
    all_rows = []
    for scenario in scenarios:
        batches = [step_routes(a, ranks, scenario, s) for s in range(a.steps)]
        for repeat in range(a.repeats):
            # Rotate order: every policy takes the first/middle/last position.
            order = (
                policies[repeat % len(policies) :] + policies[: repeat % len(policies)]
            )
            for policy in order:
                history = deque(calibration(a, ranks, scenario), maxlen=a.window)
                layout = initial_layout(a, ranks, policy, history)
                model = MoE(layout, a.hidden, a.intermediate, device, dtype)
                warm_ids, warm_weights = batches[0]
                sl = slice(rank * a.tokens, (rank + 1) * a.tokens)
                for _ in range(5):
                    model.forward(inputs[0], warm_ids[sl], warm_weights[sl])
                model.sync()
                torch.cuda.reset_peak_memory_stats(
                    device
                ) if device.type == "cuda" else None
                local_rows = []
                for step, (ids, weights) in enumerate(batches):
                    dist.barrier()
                    model.sync()
                    start = time.perf_counter()
                    policy_start = time.perf_counter()
                    new = update_layout(a, ranks, policy, history, layout, step)
                    policy_ms = (time.perf_counter() - policy_start) * 1000
                    changed = new != layout
                    migration_ms, migration_bytes = (
                        model.migrate(new) if changed else (0.0, 0)
                    )
                    layout = new
                    _, expert_ms, slots, logical = model.forward(
                        inputs[step % len(inputs)], ids[sl], weights[sl]
                    )
                    history.append(logical)
                    model.sync()
                    step_ms = (time.perf_counter() - start) * 1000
                    local_rows.append(
                        dict(
                            scenario=scenario,
                            policy=policy,
                            repeat=repeat,
                            step=step,
                            phase="B"
                            if scenario == "drift" and step >= a.steps // 2
                            else "A",
                            rank=rank,
                            tokens=sum(slots),
                            expert_ms=expert_ms,
                            step_ms=step_ms,
                            policy_ms=policy_ms,
                            migration_ms=migration_ms,
                            migration_bytes=migration_bytes,
                            changed=changed,
                            layout=json.dumps(layout),
                            logical_counts=json.dumps(logical),
                            slot_counts=json.dumps(slots),
                            peak_allocated_bytes=torch.cuda.max_memory_allocated(device)
                            if device.type == "cuda"
                            else 0,
                        )
                    )
                gathered = [None] * ranks if rank == 0 else None
                dist.gather_object(local_rows, gathered, dst=0)
                if rank == 0:
                    rows = [row for part in gathered for row in part]
                    all_rows.extend(rows)
                    duration = (
                        sum(
                            max(r["step_ms"] for r in rows if r["step"] == s)
                            for s in range(a.steps)
                        )
                        / 1000
                    )
                    throughput = a.tokens * ranks * a.steps / duration
                    print(
                        f"{scenario:12} repeat={repeat} {policy:7} "
                        f"{throughput:,.0f} tokens/s (MoE layer)",
                        flush=True,
                    )
                del model
    if rank == 0:
        a.output.mkdir(parents=True, exist_ok=True)
        with (a.output / "steps.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(all_rows[0]))
            writer.writeheader()
            writer.writerows(all_rows)
        try:
            commit = subprocess.check_output(
                ["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL
            ).strip()
        except subprocess.CalledProcessError:
            commit = "uncommitted"
        env = dict(
            args={k: str(v) if isinstance(v, Path) else v for k, v in vars(a).items()},
            ranks=ranks,
            torch=torch.__version__,
            cuda=torch.version.cuda,
            python=platform.python_version(),
            device=str(device),
            dtype=str(dtype),
            commit=commit,
            gpu_names=[
                torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())
            ]
            if device.type == "cuda"
            else [],
            measurement="Synchronous instrumented MoE layer; no attention/server; "
            "per-step barriers, preparation and CSV I/O excluded; "
            "dispatch/combine, statistics, policy and migration included.",
        )
        (a.output / "environment.json").write_text(json.dumps(env, indent=2) + "\n")


def main():
    a = parse_args()
    if a.mode == "count":
        count_run(a)
        return
    import torch
    import torch.distributed as dist

    torch.set_num_threads(1)
    device = (
        torch.device(a.device, int(os.environ.get("LOCAL_RANK", 0)))
        if a.device == "cuda"
        else torch.device("cpu")
    )
    if device.type == "cuda":
        torch.cuda.set_device(device)
    dist.init_process_group("nccl" if device.type == "cuda" else "gloo")
    try:
        linear(a.experts, dist.get_world_size(), a.extra)
        with torch.inference_mode():
            if a.mode == "check":
                check_run(a, torch, dist, device)
            else:
                bench_run(a, torch, dist, device)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
